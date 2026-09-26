from types import SimpleNamespace

from fastapi.testclient import TestClient

from llm_eval_router import llm_client
from llm_eval_router.config import CacheConfig, Config, ContextConfig, ModelConfig
from llm_eval_router.server import create_app


def _reply(content="hi"):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=None)
    return SimpleNamespace(
        id="chatcmpl-test",
        created=1700000000,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def _config(tmp_path):
    return Config(
        models=[ModelConfig(name="m", provider="openai")],
        default_model="m",
        cache=CacheConfig(enabled=True, path=str(tmp_path / "cache.sqlite3"), ttl_seconds=60),
    )


def test_plain_completion_uses_cache(monkeypatch, tmp_path):
    calls = 0

    async def fake_complete(messages, model_name, config, **kwargs):
        nonlocal calls
        calls += 1
        return _reply(f"call-{calls}"), model_name

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    with TestClient(create_app(_config(tmp_path))) as client:
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["choices"][0]["message"]["content"] == "call-1"
    assert second.json()["choices"][0]["message"]["content"] == "call-1"
    assert calls == 1


def test_request_tools_bypass_cache(monkeypatch, tmp_path):
    calls = 0

    async def fake_complete(messages, model_name, config, **kwargs):
        nonlocal calls
        calls += 1
        return _reply(f"call-{calls}"), model_name

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    tool = {"type": "function", "function": {"name": "x", "description": "x", "parameters": {}}}
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [tool]}
    with TestClient(create_app(_config(tmp_path))) as client:
        assert client.post("/v1/chat/completions", json=payload).status_code == 200
        assert client.post("/v1/chat/completions", json=payload).status_code == 200

    assert calls == 2


def test_context_budget_rejects_before_completion(monkeypatch, tmp_path):
    async def fake_complete(messages, model_name, config, **kwargs):
        raise AssertionError("completion should not run")

    monkeypatch.setattr(llm_client, "complete", fake_complete)
    cfg = _config(tmp_path)
    cfg.context = ContextConfig(max_prompt_tokens=1, overflow_strategy="reject")

    with TestClient(create_app(cfg)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x" * 100}]},
        )

    assert response.status_code == 400
