"""Thin async wrapper around litellm with fallback-on-error support.

When a model configured in ``fallbacks`` returns one of its
``trigger_on_status`` codes (429/500/503 by default — i.e. rate limits and
transient server errors), the next model in its fallback chain is tried
instead, so a single overloaded provider doesn't waste the request.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, AsyncIterator, List, Optional, Tuple

import litellm
from litellm.exceptions import RateLimitError

from llm_eval_router.config import Config, FallbackConfig, ModelConfig
from llm_eval_router.logging_config import structured_event
from llm_eval_router.model_state import ModelStateStore
from llm_eval_router.security import resolve_api_key

logger = logging.getLogger(__name__)

# litellm prints a "Give Feedback / Get Help" + "LiteLLM.Info" banner
# straight to stdout/stderr on a mapped exception, bypassing the logging
# module entirely - so it shows up in a terminal but never in router.log,
# and it prints even when the error is fully recoverable (e.g. a 429 this
# module is about to transparently fall back past). That combination reads
# as "litellm says there's an error but the logs show nothing wrong", which
# is confusing precisely because nothing IS wrong once the fallback below
# runs. Suppressed here; genuine unrecoverable failures still surface
# normally, since this module already logs its own retryable/non-retryable
# decision (see _should_fallback and the "falling back to" log line below).
litellm.suppress_debug_info = True


class NoModelsAvailableError(RuntimeError):
    """Raised when the primary model and every fallback model failed."""


def _candidate_chain(model_name: str, config: Config) -> List[str]:
    """Primary model name, followed by its configured fallback chain (if any)."""
    fallback = config.get_fallback(model_name)
    chain = [model_name]
    if fallback:
        chain.extend(m for m in fallback.fallback_models if m not in chain)
    return chain


# Some providers' errors arrive as a class whose `status_code` is fixed by
# the exception TYPE rather than what actually happened - litellm's own
# `BadRequestError` reports 400 unconditionally, even when it's wrapping a
# Gemini quota-exhausted response that was actually a 429
# (RESOURCE_EXHAUSTED). Relying on `status_code` alone silently drops those
# out of the fallback chain forever, since 400 never matches a
# trigger_on_status list built around 429/500/503. As a second check (only
# consulted when the class-level status_code didn't already match), the
# exception's own message is scanned for markers of the *real* status it
# describes - conservative in that it only fires for a status genuinely
# configured as a trigger, and only augments the check, never widens what
# counts as retryable beyond what the config already asked for.
_STATUS_MARKERS = {
    429: re.compile(r"\b429\b|RESOURCE_EXHAUSTED|rate.?limit", re.IGNORECASE),
    500: re.compile(r"\b500\b|INTERNAL", re.IGNORECASE),
    503: re.compile(r"\b503\b|UNAVAILABLE", re.IGNORECASE),
}


def _status_from_message(exc: Exception, triggers: List[int]) -> Optional[int]:
    """Best-effort real status embedded in an exception's message, checked
    only against codes the caller already configured as triggers."""
    text = str(exc)
    for code in triggers:
        pattern = _STATUS_MARKERS.get(code)
        if pattern is not None and pattern.search(text):
            return code
    return None


def _should_fallback(exc: Exception, fallback: Optional[FallbackConfig]) -> bool:
    triggers = fallback.trigger_on_status if fallback else [429, 500, 503]
    status = getattr(exc, "status_code", None)
    if status is not None and status in triggers:
        return True
    # litellm raises a dedicated RateLimitError even when status_code isn't set
    if isinstance(exc, RateLimitError) and 429 in triggers:
        return True
    # Fall through to message-sniffing only when the class-level status
    # didn't already resolve this - see _STATUS_MARKERS docstring above.
    return _status_from_message(exc, triggers) is not None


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
    state = ModelStateStore(config)

    for candidate_name in chain:
        model = config.get_model(candidate_name)
        if model is None:
            structured_event(logger, "llm.candidate_skipped", candidate=candidate_name, reason="missing_config")
            continue
        if not model.enabled:
            structured_event(logger, "llm.candidate_skipped", candidate=candidate_name, reason="disabled")
            logger.info("Skipping disabled model '%s'.", candidate_name)
            continue
        if config.smart_routing.enabled and not state.available(candidate_name):
            structured_event(logger, "llm.candidate_skipped", candidate=candidate_name, reason="cooldown")
            logger.info("Skipping '%s' because it is cooling down.", candidate_name)
            continue
        try:
            started = time.monotonic()
            structured_event(
                logger,
                "llm.attempt_start",
                requested_model=model_name,
                candidate=candidate_name,
                litellm_model=model.litellm_id(),
                stream=False,
                message_count=len(prompt_messages),
                extra_keys=sorted(extra_kwargs),
            )
            response = await _call_one(model, prompt_messages, **extra_kwargs)
            usage = getattr(response, "usage", None)
            latency_ms = (time.monotonic() - started) * 1000
            state.record_success(
                candidate_name,
                latency_ms,
                getattr(usage, "total_tokens", 0) or 0,
                getattr(usage, "prompt_tokens", 0) or 0,
                getattr(usage, "completion_tokens", 0) or 0,
            )
            structured_event(
                logger,
                "llm.attempt_success",
                requested_model=model_name,
                candidate=candidate_name,
                stream=False,
                latency_ms=latency_ms,
                usage={
                    "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(usage, "total_tokens", 0) or 0,
                },
            )
            return response, candidate_name
        except Exception as exc:  # noqa: BLE001 - inspected via _should_fallback below
            last_error = exc
            if config.smart_routing.enabled:
                state.record_failure(candidate_name, exc)
            should_fallback = _should_fallback(exc, fallback)
            next_candidate = chain[chain.index(candidate_name) + 1] if candidate_name != chain[-1] else None
            structured_event(
                logger,
                "llm.attempt_failure",
                level=logging.WARNING,
                requested_model=model_name,
                candidate=candidate_name,
                stream=False,
                error_type=type(exc).__name__,
                error=str(exc),
                status_code=getattr(exc, "status_code", None),
                fallback=should_fallback,
                next_candidate=next_candidate if should_fallback else None,
            )
            if not should_fallback:
                raise
            if next_candidate:
                logger.warning("'%s' failed (%s); falling back to '%s'.", candidate_name, exc, next_candidate)
            continue

    raise NoModelsAvailableError(
        f"All models in the fallback chain for '{model_name}' failed. Last error: {last_error}"
    )


async def _call_one(model: ModelConfig, messages: list, **extra_kwargs: Any):
    merged = {**model.extra_params, **extra_kwargs}
    return await litellm.acompletion(
        model=model.litellm_id(),
        messages=messages,
        api_key=resolve_api_key(model),
        api_base=model.api_base,
        **merged,
    )


async def _prepend(first_item: Any, rest: AsyncIterator) -> AsyncIterator:
    """Re-attach an already-pulled first item to the front of an iterator."""
    yield first_item
    async for item in rest:
        yield item


async def stream(
    prompt_messages: list, model_name: str, config: Config, **extra_kwargs: Any
) -> Tuple[AsyncIterator, str]:
    """Streaming variant. Falls back quickly: for each candidate, we open the
    stream *and* pull its first chunk before committing to it, because most
    providers (via litellm) surface a 429/500/503 either when the connection
    is opened or on that first chunk rather than partway through the body.
    Catching it there means we can still silently retry the next model in
    the chain with nothing sent to the caller yet. Only once a first chunk
    has been pulled successfully do we commit to that model for the rest of
    the response — a failure after that point is a genuine mid-stream error,
    which the caller (server.py) is responsible for handling gracefully
    since some content may already be on the wire.
    ``extra_kwargs`` are forwarded to litellm exactly as in ``complete``."""
    fallback = config.get_fallback(model_name)
    chain = _candidate_chain(model_name, config)
    last_error: Optional[Exception] = None
    state = ModelStateStore(config)

    for candidate_name in chain:
        model = config.get_model(candidate_name)
        if model is None:
            structured_event(logger, "llm.candidate_skipped", candidate=candidate_name, reason="missing_config", stream=True)
            continue
        if not model.enabled:
            structured_event(logger, "llm.candidate_skipped", candidate=candidate_name, reason="disabled", stream=True)
            logger.info("Skipping disabled model '%s'.", candidate_name)
            continue
        if config.smart_routing.enabled and not state.available(candidate_name):
            structured_event(logger, "llm.candidate_skipped", candidate=candidate_name, reason="cooldown", stream=True)
            logger.info("Skipping '%s' because it is cooling down.", candidate_name)
            continue
        try:
            started = time.monotonic()
            merged = {**model.extra_params, **extra_kwargs}
            structured_event(
                logger,
                "llm.attempt_start",
                requested_model=model_name,
                candidate=candidate_name,
                litellm_model=model.litellm_id(),
                stream=True,
                message_count=len(prompt_messages),
                extra_keys=sorted(merged),
            )
            response = await litellm.acompletion(
                model=model.litellm_id(),
                messages=prompt_messages,
                api_key=resolve_api_key(model),
                api_base=model.api_base,
                stream=True,
                **merged,
            )
            first_chunk = await response.__anext__()
        except StopAsyncIteration:
            # Connected but produced an empty stream - not usable, try the next.
            last_error = RuntimeError(f"'{candidate_name}' returned an empty stream.")
            structured_event(
                logger,
                "llm.attempt_failure",
                level=logging.WARNING,
                requested_model=model_name,
                candidate=candidate_name,
                stream=True,
                error_type=type(last_error).__name__,
                error=str(last_error),
                fallback=True,
                next_candidate=chain[chain.index(candidate_name) + 1] if candidate_name != chain[-1] else None,
            )
            continue
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if config.smart_routing.enabled:
                state.record_failure(candidate_name, exc)
            should_fallback = _should_fallback(exc, fallback)
            next_candidate = chain[chain.index(candidate_name) + 1] if candidate_name != chain[-1] else None
            structured_event(
                logger,
                "llm.attempt_failure",
                level=logging.WARNING,
                requested_model=model_name,
                candidate=candidate_name,
                stream=True,
                error_type=type(exc).__name__,
                error=str(exc),
                status_code=getattr(exc, "status_code", None),
                fallback=should_fallback,
                next_candidate=next_candidate if should_fallback else None,
            )
            if not should_fallback:
                raise
            if next_candidate:
                logger.warning(
                    "'%s' failed to start a stream (%s); falling back to '%s'.",
                    candidate_name,
                    exc,
                    next_candidate,
                )
            continue
        latency_ms = (time.monotonic() - started) * 1000
        state.record_success(candidate_name, latency_ms, 0)
        structured_event(
            logger,
            "llm.attempt_success",
            requested_model=model_name,
            candidate=candidate_name,
            stream=True,
            latency_ms=latency_ms,
        )
        return _prepend(first_chunk, response), candidate_name

    raise NoModelsAvailableError(
        f"All models in the fallback chain for '{model_name}' failed to start a stream. Last error: {last_error}"
    )
