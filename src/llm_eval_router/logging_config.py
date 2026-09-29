"""One place that decides where log records go and how much detail to keep.

Nothing in this project calls ``logging.basicConfig`` (deliberately — that
would fight with a host application embedding this package), which means
every ``logger.info``/``.warning``/``.error`` call elsewhere is inert until
something here actually attaches handlers. ``configure_logging`` is that
something, and it is meant to be called exactly once per process: from the
CLI entrypoint before any command runs, and from ``run_server`` before
uvicorn starts.

Two handlers are attached:

- A console handler (human-readable, request-id included) at the
  requested level.
- A rotating file handler at ``~/.llm-eval-router/router.log``, always at
  DEBUG regardless of the console level. This is the part that matters
  when the *terminal* is the unreliable witness (a wedged shell, a
  tool that clears the screen, a client whose output-capture drops
  frames) — the file keeps a durable copy no client fumble can lose.

Call sites in this codebase construct their own ``logger =
logging.getLogger(__name__)`` at import time, before ``configure_logging``
has necessarily run. That's fine: attaching handlers to the *root* logger
after the fact still applies to every already-created child logger, because
child loggers propagate up to root unless something explicitly stops them.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
from pathlib import Path
from typing import Optional

from llm_eval_router.config import CONFIG_DIR
from llm_eval_router.request_context import RequestIdFilter

DEFAULT_LOG_FILE = CONFIG_DIR / "router.log"
DEFAULT_EVENT_LOG_FILE = CONFIG_DIR / "router-events.jsonl"

_CONSOLE_FORMAT = "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s"
_FILE_FORMAT = "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s"

# Guards against double-attaching handlers if configure_logging is called
# more than once in the same process (tests, or create_app() being invoked
# repeatedly — see the comment on litellm.callbacks in server.py for why
# that already has to be idempotent).
_configured = False


class JsonLinesFormatter(logging.Formatter):
    """Machine-readable one-record-per-line formatter for every log event."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        event = getattr(record, "event_name", None)
        if isinstance(event, str):
            entry["event"] = event
        fields = getattr(record, "event_fields", None)
        if isinstance(fields, dict):
            entry["data"] = fields
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, sort_keys=True, default=str)


def structured_event(
    logger: logging.Logger,
    event: str,
    level: int = logging.INFO,
    **fields: object,
) -> None:
    """Emit a parseable event record while still flowing through logging."""
    logger.log(level, event, extra={"event_name": event, "event_fields": fields})


def _resolve_level(level: Optional[str]) -> int:
    """Explicit argument > env var > default INFO.

    The env var exists so a one-off debugging session doesn't require
    editing config.yaml: ``LLM_EVAL_ROUTER_LOG_LEVEL=DEBUG llm-eval-router serve``.
    """
    raw = level or os.environ.get("LLM_EVAL_ROUTER_LOG_LEVEL") or "INFO"
    resolved = logging.getLevelName(raw.upper())
    # getLevelName returns a str like "Level 37" for something bogus instead
    # of raising - catch that here so a typo'd level fails loudly rather
    # than silently landing on WARNING (logging's own fallback).
    if isinstance(resolved, str):
        raise ValueError(f"Unknown log level '{raw}'. Use DEBUG, INFO, WARNING, ERROR or CRITICAL.")
    return resolved


def configure_logging(
    level: Optional[str] = None,
    log_file: Optional[Path] = None,
    event_log_file: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Attach console + rotating-file handlers to the root logger.

    Idempotent: a second call is a no-op unless ``force=True`` (tests that
    want a clean slate, or a CLI re-reading config mid-process). Returns the
    resolved log file path so callers can tell the user where to look.
    """
    global _configured
    if _configured and not force:
        return log_file or DEFAULT_LOG_FILE

    resolved_level = _resolve_level(level)
    resolved_file = log_file or DEFAULT_LOG_FILE
    resolved_event_file = event_log_file or DEFAULT_EVENT_LOG_FILE
    resolved_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_event_file.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)

    root.setLevel(logging.DEBUG)  # handlers below do their own filtering

    request_filter = RequestIdFilter()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    console_handler.addFilter(request_filter)
    root.addHandler(console_handler)

    file_handler = logging.handlers.RotatingFileHandler(
        resolved_file, maxBytes=10 * 1024 * 1024, backupCount=5
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
    file_handler.addFilter(request_filter)
    root.addHandler(file_handler)

    event_handler = logging.handlers.RotatingFileHandler(
        resolved_event_file, maxBytes=10 * 1024 * 1024, backupCount=5
    )
    event_handler.setLevel(logging.DEBUG)
    event_handler.setFormatter(JsonLinesFormatter())
    event_handler.addFilter(request_filter)
    root.addHandler(event_handler)

    # Noisy third-party loggers at DEBUG would otherwise flood the file
    # handler (which is always DEBUG) even when the console stays at INFO.
    for noisy in ("httpx", "httpx2", "httpcore", "litellm", "LiteLLM", "asyncio", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True
    return resolved_file
