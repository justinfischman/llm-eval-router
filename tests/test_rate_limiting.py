"""Rate limiting, fast fallback, mid-stream error handling, and token usage
logging - the four pieces of RATE_LIMIT_PLAN.md.

Follows the existing suite's conventions: TestClient for HTTP-level checks,
`asyncio.run()` directly (no pytest-asyncio dependency) for exercising
`llm_client`/`usage_logger` coroutines on their own.
"""
import asyncio
import json
from types import SimpleNamespace

import litellm
import pytest
from fastapi.testclient import TestClient

from llm_eval_router import llm_client
from llm_eval_router.config import (
    Config,
    FallbackConfig,
    ModelConfig,
    ServerConfig,
    SmartRoutingConfig,
)
from llm_eval_router.server import create_app
from llm_eval_router.usage_logger import TokenUsageLogger


def _config(**server_kwargs) -> Config:
    return Config(
        models=[ModelConfig(name="m", provider="openai")],
        default_model="m",
        server=ServerConfig(**server_kwargs) if server_kwargs else ServerConfig(),
    )


def _reply(content="hi"):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=None)
    return SimpleNamespace(
        id="chatcmpl-test",
        created=1700000000,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def _completion(client: TestClient, **body):
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    payload.update(body)
    return client.post("/v1/chat/completions", json=payload)


# -- create_app() wiring ---------------------------------------------------
def test_create_app_does_not_raise_and_wires_limiter():
    """Regression test: limiter setup used to live after `return app`, so
    the @limiter.limit decorator referenced an unbound local and every
    create_app() call raised UnboundLocalError."""
    app = create_app(_config())
    assert app.state.limiter is not None
    assert app.state.model_rate_limiter is not None


def test_create_app_replaces_litellm_callbacks_instead_of_appending():
    """create_app() runs once per test/serve invocation - callbacks must not
    accumulate duplicate loggers across repeated calls."""
    create_app(_config())
    create_app(_config())
    assert len(litellm.callbacks) == 1
    assert isinstance(litellm.callbacks[0], TokenUsageLogger)


# -- flat, server-wide rate limit -------------------------------------------
def test_default_rate_limit_returns_429_after_the_configured_cap(monkeypatch):
    async def fake_complete(messages, model_name, config, **kwargs):
        return _reply(), model_name

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    app = create_app(_config(default_rate_limit_per_minute=2))
    with TestClient(app) as client:
        assert _completion(client).status_code == 200
        assert _completion(client).status_code == 200
        third = _completion(client)
        assert third.status_code == 429


# -- per-model override, stricter than the default -------------------------
def test_model_rate_limit_overrides_the_default(monkeypatch):
    async def fake_complete(messages, model_name, config, **kwargs):
        return _reply(), model_name

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    cfg = Config(
        models=[ModelConfig(name="m", provider="openai", rate_limit_per_minute=1)],
        default_model="m",
        server=ServerConfig(default_rate_limit_per_minute=100),
    )
    with TestClient(create_app(cfg)) as client:
        assert _completion(client).status_code == 200
        second = _completion(client)
        assert second.status_code == 429
        assert "m" in second.json()["detail"]


# -- llm_client.stream(): fast fallback on first-chunk failure -------------
def test_stream_falls_back_before_any_content_reaches_the_caller(monkeypatch, tmp_path):
    calls = []

    class _FakeRateLimit(Exception):
        status_code = 429

    async def fake_acompletion(*, model, messages, api_key, api_base, stream, **kwargs):
        calls.append(model)
        if model == "openai/primary":
            raise _FakeRateLimit("rate limited")

        async def gen():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="hello", tool_calls=None), finish_reason=None)]
            )

        return gen()

    monkeypatch.setattr(llm_client.litellm, "acompletion", fake_acompletion)

    cfg = Config(
        models=[
            ModelConfig(name="primary", provider="openai"),
            ModelConfig(name="backup", provider="openai"),
        ],
        default_model="primary",
        fallbacks=[FallbackConfig(model="primary", fallback_models=["backup"])],
        smart_routing=SmartRoutingConfig(state_file=str(tmp_path / "state.json")),
    )

    async def scenario():
        chunks, routed = await llm_client.stream([{"role": "user", "content": "hi"}], "primary", cfg)
        assert routed == "backup"
        collected = [c async for c in chunks]
        assert collected[0].choices[0].delta.content == "hello"

    asyncio.run(scenario())
    assert calls == ["openai/primary", "openai/backup"]


def test_stream_raises_immediately_on_a_non_retryable_error(monkeypatch, tmp_path):
    class _FakeAuthError(Exception):
        status_code = 401

    async def fake_acompletion(**kwargs):
        raise _FakeAuthError("bad key")

    monkeypatch.setattr(llm_client.litellm, "acompletion", fake_acompletion)
    cfg = Config(
        models=[ModelConfig(name="m", provider="openai")],
        default_model="m",
        smart_routing=SmartRoutingConfig(state_file=str(tmp_path / "state.json")),
    )

    async def scenario():
        with pytest.raises(_FakeAuthError):
            await llm_client.stream([{"role": "user", "content": "hi"}], "m", cfg)

    asyncio.run(scenario())


# -- server.py: mid-stream failure ends the SSE stream cleanly -------------
def test_mid_stream_error_ends_the_sse_stream_without_crashing(monkeypatch):
    async def flaky_chunks():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="partial", tool_calls=None), finish_reason=None)]
        )
        raise RuntimeError("provider dropped the connection")

    async def fake_stream(messages, model_name, config, **kwargs):
        return flaky_chunks(), model_name

    monkeypatch.setattr(llm_client, "stream", fake_stream)

    with TestClient(create_app(_config())) as client:
        response = _completion(client, stream=True)
        assert response.status_code == 200
        assert "partial" in response.text
        assert "mid_stream_error" in response.text
        assert "data: [DONE]" in response.text


def test_streaming_response_includes_usage_from_provider_metadata(monkeypatch):
    async def chunks():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="hello", tool_calls=None), finish_reason=None)]
        )
        yield SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )

    async def fake_stream(messages, model_name, config, **kwargs):
        return chunks(), model_name

    monkeypatch.setattr(llm_client, "stream", fake_stream)

    with TestClient(create_app(_config())) as client:
        response = _completion(client, stream=True)

    assert response.status_code == 200
    assert '"usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}' in response.text
    assert "data: [DONE]" in response.text


# -- token usage logging ----------------------------------------------------
def test_token_usage_logger_appends_a_json_line(tmp_path):
    log_file = tmp_path / "usage.jsonl"
    usage_logger = TokenUsageLogger(log_file=log_file)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    response_obj = SimpleNamespace(usage=usage)

    asyncio.run(
        usage_logger.async_log_success_event({"model": "openai/gpt-4"}, response_obj, None, None)
    )

    lines = log_file.read_text().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry == {
        "ts": pytest.approx(entry["ts"]),
        "request_id": "-",
        "model": "openai/gpt-4",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }


def test_token_usage_logger_reads_dict_usage(tmp_path):
    log_file = tmp_path / "usage.jsonl"
    usage_logger = TokenUsageLogger(log_file=log_file)

    usage_logger.record_usage(
        model="openai/gpt-4",
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )

    entry = json.loads(log_file.read_text().strip())
    assert entry["prompt_tokens"] == 10
    assert entry["completion_tokens"] == 5
    assert entry["total_tokens"] == 15


def test_token_usage_logger_never_raises_on_write_failure(tmp_path):
    """A logging failure must not take the request down with it."""
    # Point the log file's parent through a plain file, so `.mkdir()` fails
    # with OSError rather than silently succeeding.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    usage_logger = TokenUsageLogger(log_file=blocker / "usage.jsonl")

    response_obj = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2))
    asyncio.run(usage_logger.async_log_success_event({"model": "m"}, response_obj, None, None))
    # No exception raised is the assertion; nothing further to check.
