"""Generic prompt budgeting before provider calls."""
from __future__ import annotations

import json
from dataclasses import dataclass

from llm_eval_router.config import Config


@dataclass(frozen=True)
class BudgetedMessages:
    messages: list[dict[str, object]]
    estimated_tokens: int
    truncated: bool


class ContextBudgetExceededError(ValueError):
    """Raised when config asks to reject prompts over budget."""


def estimate_tokens(messages: list[dict[str, object]]) -> int:
    """Provider-neutral estimate good enough for generic guardrails."""
    chars = len(json.dumps(messages, default=str))
    return max(1, chars // 4)


def budget_messages(messages: list[dict[str, object]], config: Config) -> BudgetedMessages:
    limit = config.context.max_prompt_tokens
    estimated = estimate_tokens(messages)
    if limit is None or estimated <= limit:
        return BudgetedMessages(messages=messages, estimated_tokens=estimated, truncated=False)
    if config.context.overflow_strategy == "reject":
        raise ContextBudgetExceededError(
            f"Estimated prompt size {estimated} tokens exceeds configured limit {limit}."
        )
    return _truncate_messages(messages, config, limit)


def _truncate_messages(
    messages: list[dict[str, object]], config: Config, limit: int
) -> BudgetedMessages:
    system_messages = [
        message
        for message in messages
        if config.context.preserve_system and message.get("role") == "system"
    ]
    recent = messages[-config.context.preserve_recent_messages :]
    kept: list[dict[str, object]] = []
    seen: set[int] = set()
    for message in system_messages + recent:
        marker = id(message)
        if marker not in seen:
            kept.append(message)
            seen.add(marker)

    while estimate_tokens(kept) > limit and kept:
        candidate = dict(kept[0])
        content = str(candidate.get("content", ""))
        if len(content) <= 200:
            kept.pop(0)
            continue
        candidate["content"] = content[-max(200, len(content) // 2) :]
        kept[0] = candidate

    return BudgetedMessages(
        messages=kept,
        estimated_tokens=estimate_tokens(kept),
        truncated=True,
    )
