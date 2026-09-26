import pytest

from llm_eval_router.config import Config, ContextConfig
from llm_eval_router.context_budget import ContextBudgetExceededError, budget_messages


def test_context_budget_noops_without_limit():
    messages = [{"role": "user", "content": "hello"}]

    result = budget_messages(messages, Config())

    assert result.messages == messages
    assert result.truncated is False


def test_context_budget_rejects_when_configured():
    cfg = Config(context=ContextConfig(max_prompt_tokens=1, overflow_strategy="reject"))

    with pytest.raises(ContextBudgetExceededError):
        budget_messages([{"role": "user", "content": "x" * 100}], cfg)


def test_context_budget_truncates_recent_messages():
    cfg = Config(context=ContextConfig(max_prompt_tokens=20, preserve_recent_messages=1))
    messages = [
        {"role": "user", "content": "old" * 100},
        {"role": "user", "content": "new"},
    ]

    result = budget_messages(messages, cfg)

    assert result.truncated is True
    assert result.messages[-1]["content"] == "new"
