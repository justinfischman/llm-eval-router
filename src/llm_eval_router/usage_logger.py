"""litellm callback that appends one JSON line per completed request to a
local usage log, so token spend can be reviewed or aggregated later without
a database.

Registered once via ``litellm.callbacks = [TokenUsageLogger()]`` at app
startup (see ``server.create_app``). Deliberately minimal per
``RATE_LIMIT_PLAN.md`` #3 ("log it to a dedicated file" rather than
standing up SQLite): each line is ``{ts, model, prompt_tokens,
completion_tokens, total_tokens}``, append-only, so a later "estimate
remaining quota" pass can just read the file back.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from litellm.integrations.custom_logger import CustomLogger

from llm_eval_router.config import CONFIG_DIR
from llm_eval_router.request_context import current_id

logger = logging.getLogger(__name__)

USAGE_LOG_FILE = CONFIG_DIR / "usage.jsonl"


def _usage_value(usage: object, key: str) -> int:
    if isinstance(usage, dict):
        value = usage.get(key, 0)
    else:
        value = getattr(usage, key, 0)
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return max(0, int(value))
    return 0


def _usage_fields(usage: object) -> dict[str, int]:
    return {
        "prompt_tokens": _usage_value(usage, "prompt_tokens"),
        "completion_tokens": _usage_value(usage, "completion_tokens"),
        "total_tokens": _usage_value(usage, "total_tokens"),
    }


class TokenUsageLogger(CustomLogger):
    """Appends a JSON line to ``log_file`` after every successful litellm call.

    A failure to write is logged and swallowed - usage tracking must never
    take down a request that otherwise succeeded.
    """

    def __init__(self, log_file: Optional[Path] = None) -> None:
        self.log_file = log_file or USAGE_LOG_FILE

    def _record(self, kwargs: dict[str, object], response_obj: object) -> None:
        usage = getattr(response_obj, "usage", None)
        if usage is None and isinstance(response_obj, dict):
            usage = response_obj.get("usage")

        self.record_usage(
            model=kwargs.get("model"),
            usage=usage,
        )

    def record_usage(
        self,
        *,
        model: object,
        usage: object,
        metadata: dict[str, object] | None = None,
    ) -> None:
        entry = {
            "ts": time.time(),
            "request_id": current_id(),
            # The exact litellm model string used for the call (e.g.
            # 'ollama_chat/llama3'), not our friendly ModelConfig.name.
            "model": model,
            **_usage_fields(usage),
        }
        if metadata:
            entry.update(metadata)

        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_file, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as exc:
            logger.warning("Failed to write token usage log entry: %s", exc)

    async def async_log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        self._record(kwargs, response_obj)

    def log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        self._record(kwargs, response_obj)
