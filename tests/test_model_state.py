from llm_eval_router.config import Config, ModelConfig, SmartRoutingConfig, Tier
from llm_eval_router.model_state import ModelStateStore


def _config(tmp_path):
    return Config(
        models=[
            ModelConfig(name="standard", provider="openai"),
            ModelConfig(name="free", provider="openai", tier=Tier.FREE),
        ],
        smart_routing=SmartRoutingConfig(state_file=str(tmp_path / "state.json")),
    )


def test_model_state_records_success_and_reset(tmp_path):
    cfg = _config(tmp_path)
    store = ModelStateStore(cfg)

    store.record_success("standard", latency_ms=25.0, total_tokens=7, prompt_tokens=3, completion_tokens=4)

    state = store.get("standard")
    assert state.successes == 1
    assert state.total_tokens == 7
    assert state.average_latency_ms == 25.0

    store.reset("standard")
    assert store.get("standard").successes == 0


def test_model_state_records_usage_without_counting_another_success(tmp_path):
    cfg = _config(tmp_path)
    store = ModelStateStore(cfg)

    store.record_success("standard", latency_ms=25.0, total_tokens=0)
    store.record_usage("standard", total_tokens=7, prompt_tokens=3, completion_tokens=4)

    state = store.get("standard")
    assert state.successes == 1
    assert state.total_tokens == 7


def test_model_state_records_retry_after_cooldown(tmp_path):
    cfg = _config(tmp_path)
    store = ModelStateStore(cfg)

    store.record_failure("free", RuntimeError("429 retry in 60s"))

    assert store.get("free").failures == 1
    assert store.available("free") is False
    assert store.score(cfg.get_model("free")) == float("-inf")


def test_model_state_scores_free_bonus(tmp_path):
    cfg = _config(tmp_path)
    store = ModelStateStore(cfg)

    assert store.score(cfg.get_model("free")) > store.score(cfg.get_model("standard"))
