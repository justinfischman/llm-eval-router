#!/usr/bin/env bash
set -euo pipefail

cd "${1:-$(pwd)}"

echo "== Full test suite =="
uv run --with pytest pytest

echo "== Compile check =="
uv run python -m compileall src tests

echo "== Acceptance smoke: smart routing, cooldown, cache, context, server endpoints =="
uv run python - <<'PY'
import tempfile
from types import SimpleNamespace
from fastapi.testclient import TestClient

from llm_eval_router import llm_client
from llm_eval_router.config import (
    CacheConfig,
    Config,
    ContextConfig,
    ModelConfig,
    RoutingStrategy,
    SmartRoutingConfig,
    Tier,
)
from llm_eval_router.model_state import ModelStateStore
from llm_eval_router.response_cache import ResponseCache, cache_key
from llm_eval_router.router import select_model
from llm_eval_router.server import create_app


def reply(content: str):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=None)
    return SimpleNamespace(
        id="chatcmpl-acceptance",
        created=1700000000,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


with tempfile.TemporaryDirectory() as tmp:
    state_file = f"{tmp}/state.json"
    cache_file = f"{tmp}/cache.sqlite3"

    cfg = Config(
        routing_strategy=RoutingStrategy.SCORED,
        default_model="auto",
        models=[
            ModelConfig(name="standard", provider="openai"),
            ModelConfig(name="free", provider="openai", tier=Tier.FREE),
        ],
        smart_routing=SmartRoutingConfig(state_file=state_file),
    )

    assert select_model("hello", cfg) == "free"
    ModelStateStore(cfg).record_failure("free", RuntimeError("429 retry in 60s"))
    assert select_model("hello", cfg) == "standard"
    print("smart routing + cooldown: ok")

    cache_cfg = Config(cache=CacheConfig(enabled=True, path=cache_file, ttl_seconds=60))
    cache = ResponseCache(cache_cfg)
    key = cache_key([{"role": "user", "content": "hi"}], "m", {})
    cache.set(key, {"id": "cached"})
    assert cache.get(key) == {"id": "cached"}
    assert cache.stats()["entries"] == 1
    assert cache.clear() == 1
    print("response cache storage: ok")

    calls = {"n": 0}

    async def fake_complete(messages, model_name, config, **kwargs):
        calls["n"] += 1
        return reply(f"call-{calls['n']}"), model_name

    llm_client.complete = fake_complete

    server_cfg = Config(
        models=[ModelConfig(name="m", provider="openai")],
        default_model="m",
        cache=CacheConfig(enabled=True, path=cache_file, ttl_seconds=60),
    )

    with TestClient(create_app(server_cfg)) as client:
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)
        assert first.status_code == 200
        assert second.status_code == 200
        assert first.json()["choices"][0]["message"]["content"] == "call-1"
        assert second.json()["choices"][0]["message"]["content"] == "call-1"
        assert calls["n"] == 1

        assert client.get("/v1/cache/stats").status_code == 200
        assert client.get("/v1/router/state").status_code == 200

    print("server cache + control endpoints: ok")

    reject_cfg = Config(
        models=[ModelConfig(name="m", provider="openai")],
        default_model="m",
        context=ContextConfig(max_prompt_tokens=1, overflow_strategy="reject"),
    )

    with TestClient(create_app(reject_cfg)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x" * 100}]},
        )
        assert response.status_code == 400

    print("context budget rejection: ok")

print("ACCEPTANCE OK")
PY

echo "== Done =="