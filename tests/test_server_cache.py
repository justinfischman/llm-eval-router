from types import SimpleNamespace
from pathlib import Path
from typing import AsyncIterator

from pytest import MonkeyPatch

from fastapi.testclient import TestClient

from llm_eval_router import llm_client
from llm_eval_router.config import CacheConfig, Config, ContextConfig, ModelConfig
from llm_eval_router.server import create_app


def _reply(content: str = "hi") -> SimpleNamespace:
    message = SimpleNamespace(role="assistant", content=content, tool_calls=None)
    return SimpleNamespace(
        id="chatcmpl-test",
        created=1700000000,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def _reply_without_usage(content: str = "hi") -> SimpleNamespace:
    message = SimpleNamespace(role="assistant", content=content, tool_calls=None)
    return SimpleNamespace(
        id="chatcmpl-test",
        created=1700000000,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=None,
    )


def _tool_call(name: str = "x", arguments: str = "{}") -> SimpleNamespace:
    return SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _stream_chunk(
    content: str | None = None,
    finish_reason: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


class _ScriptedStream:
    def __init__(self, *, tool_calls: list[SimpleNamespace] | None = None):
        self.calls = 0
        self._tool_calls = tool_calls

    async def __call__(
        self,
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[AsyncIterator[SimpleNamespace], str]:
        self.calls += 1

        async def chunks() -> AsyncIterator[SimpleNamespace]:
            if self._tool_calls is not None:
                yield _stream_chunk(tool_calls=self._tool_calls, finish_reason="tool_calls")
                return
            yield _stream_chunk(f"call-{self.calls} ", None)
            yield _stream_chunk("done", "stop")

        return chunks(), model_name


def _config(tmp_path: Path) -> Config:
    return Config(
        models=[ModelConfig(name="m", provider="openai")],
        default_model="m",
        cache=CacheConfig(enabled=True, path=str(tmp_path / "cache.sqlite3"), ttl_seconds=60),
    )


def test_plain_completion_uses_cache(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    calls = 0

    async def fake_complete(
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[SimpleNamespace, str]:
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


def test_plain_completion_estimates_usage_when_provider_omits_it(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    async def fake_complete(
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[SimpleNamespace, str]:
        return _reply_without_usage("estimated answer"), model_name

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    with TestClient(create_app(_config(tmp_path))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )

    body = response.json()
    assert response.status_code == 200
    assert body["usage"]["prompt_tokens"] > 0
    assert body["usage"]["completion_tokens"] > 0
    assert body["usage"]["total_tokens"] == (
        body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )


def test_tool_call_response_is_not_cached(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    calls = 0

    async def fake_complete(
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[SimpleNamespace, str]:
        nonlocal calls
        calls += 1
        message = SimpleNamespace(role="assistant", content=None, tool_calls=[_tool_call()])
        return SimpleNamespace(
            id=f"chatcmpl-test-{calls}",
            created=1700000000,
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        ), model_name

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    tool = {"type": "function", "function": {"name": "x", "description": "x", "parameters": {}}}
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [tool]}
    with TestClient(create_app(_config(tmp_path))) as client:
        assert client.post("/v1/chat/completions", json=payload).status_code == 200
        assert client.post("/v1/chat/completions", json=payload).status_code == 200

    assert calls == 2


def test_tool_result_completion_uses_cache(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    calls = 0

    async def fake_complete(
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[SimpleNamespace, str]:
        nonlocal calls
        calls += 1
        return _reply(f"answer-from-tool-result-{calls}"), model_name

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    tool = {"type": "function", "function": {"name": "x", "description": "x", "parameters": {}}}
    payload = {
        "model": "m",
        "messages": [
            {"role": "user", "content": "run x"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "x", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ],
        "tools": [tool],
    }
    with TestClient(create_app(_config(tmp_path))) as client:
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["choices"][0]["message"]["content"] == "answer-from-tool-result-1"
    assert second.json()["choices"][0]["message"]["content"] == "answer-from-tool-result-1"
    assert calls == 1


def test_streaming_completion_uses_cache(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    stream = _ScriptedStream()
    monkeypatch.setattr(llm_client, "stream", stream)

    payload = {
        "model": "m",
        "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
    }
    with TestClient(create_app(_config(tmp_path))) as client:
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert '"content": "call-1 "' in first.text
    assert '"content": "done"' in first.text
    assert '"usage": {"prompt_tokens":' in first.text
    assert '"content": "call-1 done"' in second.text
    assert '"usage": {' in second.text
    assert '"prompt_tokens":' in second.text
    assert stream.calls == 1


def test_streaming_tool_call_response_is_not_cached(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    stream = _ScriptedStream(tool_calls=[_tool_call()])
    monkeypatch.setattr(llm_client, "stream", stream)

    tool = {"type": "function", "function": {"name": "x", "description": "x", "parameters": {}}}
    payload = {
        "model": "m",
        "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [tool],
    }
    with TestClient(create_app(_config(tmp_path))) as client:
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert '"tool_calls":' in first.text
    assert '"tool_calls":' in second.text
    assert stream.calls == 2


def test_streaming_tool_result_completion_uses_cache(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    stream = _ScriptedStream()
    monkeypatch.setattr(llm_client, "stream", stream)

    tool = {"type": "function", "function": {"name": "x", "description": "x", "parameters": {}}}
    payload = {
        "model": "m",
        "stream": True,
        "messages": [
            {"role": "user", "content": "run x"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "x", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ],
        "tools": [tool],
    }
    with TestClient(create_app(_config(tmp_path))) as client:
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert '"content": "call-1 done"' in first.text
    assert '"content": "call-1 done"' in second.text
    assert stream.calls == 1


def test_context_budget_rejects_before_completion(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    async def fake_complete(
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[SimpleNamespace, str]:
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


def test_completion_accepts_openai_content_parts(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[dict[str, object]]] = []

    async def fake_complete(
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[SimpleNamespace, str]:
        calls.append(messages)
        return _reply("ok"), model_name

    monkeypatch.setattr(llm_client, "complete", fake_complete)
    expected_content = [
        {"type": "text", "text": "please handle this"},
        {"type": "text", "text": "without a validation error"},
    ]
    payload = {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": expected_content,
            }
        ],
    }

    with TestClient(create_app(_config(tmp_path))) as client:
        response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert calls[0][0]["content"] == expected_content


def test_completion_normalizes_developer_role(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[dict[str, object]]] = []

    async def fake_complete(
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[SimpleNamespace, str]:
        calls.append(messages)
        return _reply("ok"), model_name

    monkeypatch.setattr(llm_client, "complete", fake_complete)
    payload = {
        "model": "m",
        "messages": [
            {"role": "developer", "content": "You are terse."},
            {"role": "user", "content": "answer in four words"},
        ],
    }

    with TestClient(create_app(_config(tmp_path))) as client:
        response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert calls[0][0]["role"] == "system"
    assert calls[0][0]["content"] == "You are terse."
