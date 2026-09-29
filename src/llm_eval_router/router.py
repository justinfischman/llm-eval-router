"""Model-selection strategies.

Three strategies are supported out of the box:

- ``intent``  — semantic similarity between the prompt and each route's
  example utterances, using the `semantic-router` package plus a
  HuggingFace encoder. Best when you want "send this to whichever model
  handles this *kind* of request" and want it robust to rephrasing.
- ``keyword`` — plain substring/keyword matching against each route's
  utterance list. No embedding model to load, near-instant, and fully
  deterministic — good when you just want "if the prompt mentions 'sql',
  use model X".
- ``scored``  — choose the highest-scoring available configured model using
  generic runtime state (successes/failures/cooldowns/latency) plus config
  metadata.
- ``hybrid``  — find overlapping configured routes first, then use scored
  routing within those candidates. If nothing overlaps, score only generic
  models rather than specialty route targets.
- ``manual``  — routing is disabled entirely; every prompt goes to
  ``config.default_model``. The default while you're still setting things
  up, or if you don't want dynamic routing at all.

In every case, if nothing matches (or the strategy is ``manual``), the
request falls back to ``config.default_model``.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

from llm_eval_router.config import Config, ModelConfig, Purpose, RoutingStrategy
from llm_eval_router.logging_config import structured_event
from llm_eval_router.model_state import ModelStateStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouteMatch:
    name: str
    model: str
    score: float


def select_model(
    prompt: str,
    config: Config,
    prompt_tokens: int | None = None,
) -> str:
    """Return the name of the ModelConfig that should handle `prompt`.

    Also logs, at INFO, whether a configured route actually matched, scored
    routing selected a model, or the request fell through to `default_model`.
    """
    strategy = config.routing_strategy
    route_name: Optional[str] = None

    if strategy == RoutingStrategy.MANUAL:
        model_name = _usable_or_best(config.default_model, config, prompt_tokens)
    elif strategy == RoutingStrategy.KEYWORD:
        route_name, matched_model = _keyword_route(prompt, config)
        model_name = _usable_or_best(matched_model or config.default_model, config, prompt_tokens)
    elif strategy == RoutingStrategy.INTENT:
        route_name, matched_model = _intent_route(prompt, config)
        model_name = _usable_or_best(matched_model or config.default_model, config, prompt_tokens)
    elif strategy == RoutingStrategy.HYBRID:
        matches = _route_matches(prompt, config)
        structured_event(
            logger,
            "routing.route_matches",
            strategy=strategy.value,
            matches=[match.__dict__ for match in matches],
        )
        model_name = _hybrid_model(config, matches, prompt_tokens)
        route_name = ", ".join(match.name for match in matches) or None
    elif strategy == RoutingStrategy.SCORED:
        model_name = _best_model(config, prompt_tokens=prompt_tokens)
    else:  # pragma: no cover - guarded by the enum
        raise ValueError(f"Unknown routing strategy: {strategy}")

    if not model_name:
        raise RuntimeError(
            "No route matched and no available model is configured. "
            "Run `llm-eval-router models add` or configure default_model/routes."
        )

    if strategy == RoutingStrategy.SCORED:
        logger.info("Routing: scored strategy selected best available model '%s'.", model_name)
    elif strategy == RoutingStrategy.HYBRID:
        if route_name is not None:
            logger.info("Routing: hybrid matched route(s) '%s' -> scored model '%s'.", route_name, model_name)
        else:
            logger.info("Routing: hybrid found no route overlap -> scored generic model '%s'.", model_name)
    elif strategy != RoutingStrategy.MANUAL:
        if route_name is not None:
            logger.info("Routing: matched route '%s' -> model '%s'.", route_name, model_name)
        else:
            logger.info(
                "Routing: no route matched (strategy=%s) -> falling through to default_model '%s'.",
                strategy.value,
                model_name,
            )

    structured_event(
        logger,
        "routing.selected",
        strategy=strategy.value,
        selected_model=model_name,
        route_name=route_name,
        prompt_tokens=prompt_tokens,
    )
    return model_name


def _usable_or_best(
    candidate: Optional[str],
    config: Config,
    prompt_tokens: int | None = None,
) -> Optional[str]:
    if not config.smart_routing.enabled:
        return candidate
    if candidate is not None and candidate != "auto":
        model = config.get_model(candidate)
        if _model_is_eligible(model, config, prompt_tokens):
            return candidate
    return _best_model(config, prompt_tokens=prompt_tokens)


def _best_model(
    config: Config,
    candidate_names: set[str] | None = None,
    prompt_tokens: int | None = None,
) -> Optional[str]:
    models = [
        model
        for model in config.models
        if (candidate_names is None or model.name in candidate_names)
        and _model_is_eligible(model, config, prompt_tokens)
    ]
    if not models:
        structured_event(logger, "routing.model_scores", candidates=[], selected_model=None)
        return None
    store = ModelStateStore(config)
    scored = [(store.score(model), model.name) for model in models]
    ranked = sorted(scored, reverse=True)
    selected = ranked[0][1] if ranked and ranked[0][0] != float("-inf") else None
    structured_event(
        logger,
        "routing.model_scores",
        candidates=[{"model": name, "score": score} for score, name in ranked],
        selected_model=selected,
    )
    if selected is not None:
        return selected
    return None


def _hybrid_model(
    config: Config,
    matches: list[RouteMatch],
    prompt_tokens: int | None = None,
) -> Optional[str]:
    if matches:
        chosen = _best_route_match(config, matches, prompt_tokens)
        if chosen is not None:
            return chosen

    generic_names = _generic_candidate_names(config)
    chosen = _best_model(config, generic_names, prompt_tokens)
    if chosen is not None:
        return chosen

    if config.default_model and config.default_model != "auto":
        return _usable_or_best(config.default_model, config, prompt_tokens)
    return _best_model(config, prompt_tokens=prompt_tokens)


def _best_route_match(
    config: Config,
    matches: list[RouteMatch],
    prompt_tokens: int | None = None,
) -> Optional[str]:
    store = ModelStateStore(config)
    scored: list[tuple[float, str]] = []
    for match in matches:
        model = config.get_model(match.model)
        if model is None or not _model_is_eligible(model, config, prompt_tokens):
            continue
        model_score = store.score(model)
        if model_score == float("-inf"):
            continue
        scored.append((match.score * 2.0 + model_score, match.model))
    if not scored:
        structured_event(logger, "routing.route_scores", candidates=[], selected_model=None)
        return None
    ranked = sorted(scored, reverse=True)
    selected = ranked[0][1]
    structured_event(
        logger,
        "routing.route_scores",
        candidates=[{"model": model, "score": score} for score, model in ranked],
        selected_model=selected,
    )
    return selected


def _model_is_eligible(
    model: ModelConfig | None,
    config: Config,
    prompt_tokens: int | None,
) -> bool:
    if model is None or not model.enabled:
        return False
    if prompt_tokens is not None and model.context_window is not None and prompt_tokens > model.context_window:
        return False
    if config.smart_routing.enabled and not ModelStateStore(config).available(model.name):
        return False
    return True


def _generic_candidate_names(config: Config) -> set[str]:
    purpose_general = {model.name for model in config.models if model.purpose == Purpose.GENERAL}
    if purpose_general:
        return purpose_general

    names: set[str] = set()
    if config.default_model and config.default_model != "auto":
        names.add(config.default_model)

    routed_models = {route.model for route in config.routes}
    names.update(model.name for model in config.models if model.name not in routed_models)
    return names


def _keyword_route(prompt: str, config: Config) -> Tuple[Optional[str], Optional[str]]:
    """Returns (route_name, model_name), both None if nothing matched."""
    lowered = prompt.lower()
    for route in config.routes:
        for keyword in route.utterances:
            if keyword.lower() in lowered:
                return route.name, route.model
    return None, None


def _route_matches(prompt: str, config: Config) -> list[RouteMatch]:
    matches: dict[str, RouteMatch] = {}
    for route in config.routes:
        score = max((_utterance_score(prompt, utterance) for utterance in route.utterances), default=0.0)
        if score <= 0.0:
            continue
        current = matches.get(route.model)
        if current is None or score > current.score:
            matches[route.model] = RouteMatch(name=route.name, model=route.model, score=score)
    return sorted(matches.values(), key=lambda match: match.score, reverse=True)


def _utterance_score(prompt: str, utterance: str) -> float:
    prompt_lower = prompt.lower()
    utterance_lower = utterance.lower()
    if utterance_lower and utterance_lower in prompt_lower:
        return 1.0

    prompt_tokens = _meaningful_tokens(prompt_lower)
    utterance_tokens = _meaningful_tokens(utterance_lower)
    if not prompt_tokens or not utterance_tokens:
        return 0.0

    overlap = prompt_tokens & utterance_tokens
    if not overlap:
        return 0.0
    coverage = len(overlap) / len(utterance_tokens)
    return coverage if coverage >= 0.5 else 0.0


def _meaningful_tokens(value: str) -> set[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "can",
        "for",
        "how",
        "i",
        "is",
        "it",
        "me",
        "of",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "with",
        "you",
    }
    return {token for token in re.findall(r"[a-z0-9]+", value) if token not in stopwords and len(token) > 1}


def _intent_route(prompt: str, config: Config) -> Tuple[Optional[str], Optional[str]]:
    """Returns (route_name, model_name), both None if nothing matched."""
    router = _build_semantic_router(config)
    if router is None:
        return None, None
    result = router(prompt)
    if result is None or result.name is None:
        return None, None
    route = next((r for r in config.routes if r.name == result.name), None)
    return (result.name, route.model) if route else (None, None)


# Building the encoder + router loads/downloads an embedding model, so we
# cache one instance per (encoder, routes) combination for the life of the
# process rather than rebuilding it on every single prompt.
@lru_cache(maxsize=4)
def _cached_semantic_router(encoder_name: str, routes_key: tuple):
    from semantic_router import Route, SemanticRouter
    from semantic_router.encoders import HuggingFaceEncoder

    routes = [Route(name=name, utterances=list(utterances)) for name, utterances in routes_key]
    encoder = HuggingFaceEncoder(name=encoder_name)
    router = SemanticRouter(encoder=encoder)
    router.add(routes)
    return router


def _build_semantic_router(config: Config):
    if not config.routes:
        return None
    routes_key = tuple((r.name, tuple(r.utterances)) for r in config.routes)
    return _cached_semantic_router(config.encoder, routes_key)
