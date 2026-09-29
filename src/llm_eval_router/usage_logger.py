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
from typing import Any, Optional

from litellm.integrations.custom_logger import CustomLogger

from llm_eval_router.config import CONFIG_DIR
from llm_eval_router.request_context import current_id

logger = logging.getLogger(__name__)

USAGE_LOG_FILE = CONFIG_DIR / "usage.jsonl"


def _usage_fields(usage: Any) -> dict:
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "total_tokens": getattr(usage, "total_tokens", 0) or 0,
    }


class TokenUsageLogger(CustomLogger):
    """Appends a JSON line to ``log_file`` after every successful litellm call.

    A failure to write is logged and swallowed - usage tracking must never
    take down a request that otherwise succeeded.
    """

    def __init__(self, log_file: Optional[Path] = None) -> None:
        self.log_file = log_file or USAGE_LOG_FILE

    def _record(self, kwargs: dict, response_obj: Any) -> None:
        usage = getattr(response_obj, "usage", None)
        if usage is None and isinstance(response_obj, dict):
            usage = response_obj.get("usage")

        entry = {
            "ts": time.time(),
            "request_id": current_id(),
            # The exact litellm model string used for the call (e.g.
            # 'ollama_chat/llama3'), not our friendly ModelConfig.name.
            "model": kwargs.get("model"),
            **_usage_fields(usage),
        }

        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_file, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as exc:
            logger.warning("Failed to write token usage log entry: %s", exc)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs, response_obj)

    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs, response_obj)
