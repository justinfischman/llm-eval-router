"""Thin async wrapper around litellm with fallback-on-error support.

When a model configured in ``fallbacks`` returns one of its
``trigger_on_status`` codes (429/500/503 by default — i.e. rate limits and
transient server errors), the next model in its fallback chain is tried
instead, so a single overloaded provider doesn't waste the request.
"""
from __future__ import annotations

from typing import Any, AsyncIterator, List, Optional, Tuple

import litellm
from litellm.exceptions import RateLimitError

from llm_eval_router.config import Config, FallbackConfig, ModelConfig
from llm_eval_router.security import resolve_api_key


class NoModelsAvailableError(RuntimeError):
    """Raised when the primary model and every fallback model failed."""


def _candidate_chain(model_name: str, config: Config) -> List[str]:
    """Primary model name, followed by its configured fallback chain (if any)."""
    fallback = config.get_fallback(model_name)
    chain = [model_name]
    if fallback:
        chain.extend(m for m in fallback.fallback_models if m not in chain)
    return chain


def _should_fallback(exc: Exception, fallback: Optional[FallbackConfig]) -> bool:
    triggers = fallback.trigger_on_status if fallback else [429, 500, 503]
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status in triggers
    # litellm raises a dedicated RateLimitError even when status_code isn't set
    return isinstance(exc, RateLimitError) and 429 in triggers


async def complete(
    prompt_messages: list, model_name: str, config: Config, **extra_kwargs: Any
) -> Tuple[Any, str]:
    """Run a chat completion, walking the fallback chain on retryable errors.

    ``extra_kwargs`` (tools, tool_choice, temperature, max_tokens, etc.) are
    forwarded to litellm as-is for every candidate in the chain.

    Returns ``(litellm ModelResponse, name of the model that actually served it)``.
    Raises NoModelsAvailableError if every model in the chain failed, or
    re-raises immediately on a non-retryable error.
    """
    fallback = config.get_fallback(model_name)
    chain = _candidate_chain(model_name, config)
    last_error: Optional[Exception] = None

    for candidate_name in chain:
        model = config.get_model(candidate_name)
        if model is None:
            continue
        try:
            response = await _call_one(model, prompt_messages, **extra_kwargs)
            return response, candidate_name
        except Exception as exc:  # noqa: BLE001 - inspected via _should_fallback below
            last_error = exc
            if not _should_fallback(exc, fallback):
                raise
            continue

    raise NoModelsAvailableError(
        f"All models in the fallback chain for '{model_name}' failed. Last error: {last_error}"
    )


async def _call_one(model: ModelConfig, messages: list, **extra_kwargs: Any):
    return await litellm.acompletion(
        model=model.litellm_id(),
        messages=messages,
        api_key=resolve_api_key(model),
        api_base=model.api_base,
        **extra_kwargs,
    )


async def stream(
    prompt_messages: list, model_name: str, config: Config, **extra_kwargs: Any
) -> Tuple[AsyncIterator, str]:
    """Streaming variant. Falls back only if starting the stream itself raises
    (once tokens are flowing, we commit to that model for the response).
    ``extra_kwargs`` are forwarded to litellm exactly as in ``complete``."""
    fallback = config.get_fallback(model_name)
    chain = _candidate_chain(model_name, config)
    last_error: Optional[Exception] = None

    for candidate_name in chain:
        model = config.get_model(candidate_name)
        if model is None:
            continue
        try:
            response = await litellm.acompletion(
                model=model.litellm_id(),
                messages=prompt_messages,
                api_key=resolve_api_key(model),
                api_base=model.api_base,
                stream=True,
                **extra_kwargs,
            )
            return response, candidate_name
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if not _should_fallback(exc, fallback):
                raise
            continue

    raise NoModelsAvailableError(
        f"All models in the fallback chain for '{model_name}' failed to start a stream. Last error: {last_error}"
    )
