"""Smoke tests for the deterministic routing strategies.

`intent` routing is deliberately not covered here — it requires downloading
an embedding model, which isn't appropriate for a fast unit-test suite.
`keyword` and `manual` are pure logic and covered directly.
"""
import pytest

from llm_eval_router.config import Config, ModelConfig, RouteConfig, RoutingStrategy, SmartRoutingConfig, Tier
from llm_eval_router.model_state import ModelStateStore
from llm_eval_router.router import select_model


def _base_config(strategy: RoutingStrategy) -> Config:
    return Config(
        routing_strategy=strategy,
        default_model="general",
        models=[
            ModelConfig(name="general", provider="openai"),
            ModelConfig(name="coder", provider="openai"),
        ],
        routes=[
            RouteConfig(name="code", utterances=["python", "sql", "stack trace"], model="coder"),
        ],
    )


def test_manual_strategy_always_uses_default():
    cfg = _base_config(RoutingStrategy.MANUAL)
    assert select_model("write me some python", cfg) == "general"


def test_keyword_strategy_matches_configured_keyword():
    cfg = _base_config(RoutingStrategy.KEYWORD)
    assert select_model("can you fix this python traceback?", cfg) == "coder"


def test_keyword_strategy_falls_back_to_default_on_no_match():
    cfg = _base_config(RoutingStrategy.KEYWORD)
    assert select_model("write a haiku about the ocean", cfg) == "general"


def test_raises_when_nothing_matches_and_no_default():
    cfg = _base_config(RoutingStrategy.KEYWORD)
    cfg.default_model = None
    cfg.smart_routing.enabled = False
    with pytest.raises(RuntimeError):
        select_model("write a haiku about the ocean", cfg)


def test_default_model_can_be_auto_and_scores_configured_models(tmp_path):
    cfg = Config(
        routing_strategy=RoutingStrategy.MANUAL,
        default_model="auto",
        models=[
            ModelConfig(name="standard", provider="openai"),
            ModelConfig(name="free", provider="openai", tier=Tier.FREE),
        ],
        smart_routing=SmartRoutingConfig(state_file=str(tmp_path / "state.json")),
    )

    assert select_model("anything", cfg) == "free"


def test_scored_routing_skips_cooled_down_model(tmp_path):
    cfg = Config(
        routing_strategy=RoutingStrategy.SCORED,
        models=[
            ModelConfig(name="free", provider="openai", tier=Tier.FREE),
            ModelConfig(name="standard", provider="openai"),
        ],
        smart_routing=SmartRoutingConfig(state_file=str(tmp_path / "state.json")),
    )
    ModelStateStore(cfg).record_failure("free", RuntimeError("429 retry in 60s"))

    assert select_model("anything", cfg) == "standard"
