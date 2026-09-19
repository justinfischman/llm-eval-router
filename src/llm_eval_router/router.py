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
- ``manual``  — routing is disabled entirely; every prompt goes to
  ``config.default_model``. The default while you're still setting things
  up, or if you don't want dynamic routing at all.

In every case, if nothing matches (or the strategy is ``manual``), the
request falls back to ``config.default_model``.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional, Tuple

from llm_eval_router.config import Config, RoutingStrategy

logger = logging.getLogger(__name__)


def select_model(prompt: str, config: Config) -> str:
    """Return the name of the ModelConfig that should handle `prompt`.

    Also logs, at INFO, whether a configured route actually matched or the
    request fell through to `default_model` — previously invisible, so a
    string of requests all silently landing on default_model (e.g. because
    none of them resembled any route's example utterances) looked identical
    in the logs to routing working as intended.
    """
    strategy = config.routing_strategy
    route_name: Optional[str] = None

    if strategy == RoutingStrategy.MANUAL:
        model_name = config.default_model
    elif strategy == RoutingStrategy.KEYWORD:
        route_name, matched_model = _keyword_route(prompt, config)
        model_name = matched_model or config.default_model
    elif strategy == RoutingStrategy.INTENT:
        route_name, matched_model = _intent_route(prompt, config)
        model_name = matched_model or config.default_model
    else:  # pragma: no cover - guarded by the enum
        raise ValueError(f"Unknown routing strategy: {strategy}")

    if not model_name:
        raise RuntimeError(
            "No route matched and no default_model is configured. "
            "Run `llm-eval-router routes add` or `llm-eval-router config set-default <model>`."
        )

    if strategy != RoutingStrategy.MANUAL:
        if route_name is not None:
            logger.info("Routing: matched route '%s' -> model '%s'.", route_name, model_name)
        else:
            logger.info(
                "Routing: no route matched (strategy=%s) -> falling through to default_model '%s'.",
                strategy.value,
                model_name,
            )

    return model_name


def _keyword_route(prompt: str, config: Config) -> Tuple[Optional[str], Optional[str]]:
    """Returns (route_name, model_name), both None if nothing matched."""
    lowered = prompt.lower()
    for route in config.routes:
        for keyword in route.utterances:
            if keyword.lower() in lowered:
                return route.name, route.model
    return None, None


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
