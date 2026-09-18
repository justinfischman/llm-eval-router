"""A request/call id that every log line inside one request's lifecycle can
carry, without threading an explicit parameter through every function.

Implemented as a ``contextvars.ContextVar`` so it's correct under FastAPI's
async concurrency (each request gets its own copy, unlike a plain module
global) and under the tool loop's ``asyncio.gather`` (each concurrent tool
call sets its own value for the duration of that one call, then restores
the caller's).
"""
from __future__ import annotations

import contextvars
import logging
import uuid
from contextlib import contextmanager
from typing import Iterator, Optional

_current_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "llm_eval_router_request_id", default="-"
)


def new_id(prefix: str = "req") -> str:
    """A short, greppable id — not a full uuid4, just enough to correlate
    lines in one run without the log becoming unreadable."""
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def current_id() -> str:
    return _current_id.get()


@contextmanager
def bind(request_id: Optional[str] = None) -> Iterator[str]:
    """Set the current request id for the duration of the ``with`` block,
    restoring whatever was set before (if anything) on exit.

    Nesting is intentional: a tool call executed inside a chat-completion
    request binds its own id (``tool-...``) while inside the request's own
    binding, so its log lines are traceable to the specific call but the
    request id doesn't leak between concurrent requests either.
    """
    rid = request_id or new_id()
    token = _current_id.set(rid)
    try:
        yield rid
    finally:
        _current_id.reset(token)


class RequestIdFilter(logging.Filter):
    """Injects the current request id into every LogRecord as
    ``record.request_id``, so a bare formatter string can reference it."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = current_id()
        return True
