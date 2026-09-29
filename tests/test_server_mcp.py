"""HTTP-level tests for client-owned tool behavior."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import AsyncIterator

from fastapi.testclient import TestClient

from llm_eval_router import llm_client
from llm_eval_router.config import Config, MCPConfig, MCPServerConfig, MCPTransport, ModelConfig, ToolMode
from llm_eval_router.server import _accumulate_tool_call_deltas, create_app

PROBE = str(Path(__file__).parent / "mcp_probe_server.py")


def _mcp_config() -> MCPConfig:
    return MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="probe",
                transport=MCPTransport.STDIO,
                command=sys.executable,
                args=[PROBE],
            )
        ],
    )


def _config(mcp: MCPConfig | None = None) -> Config:
    return Config(
        models=[ModelConfig(name="m", provider="ollama")],
        default_model="m",
        mcp=mcp or MCPConfig(),
    )


def _reply(content: str | None = None, tool_calls: list[SimpleNamespace] | None = None) -> SimpleNamespace:
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        id="chatcmpl-test",
        created=1700000000,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def _tool_call(name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class _ScriptedModel:
    def __init__(self, reply: SimpleNamespace) -> None:
        self._reply = reply
        self.calls: list[dict[str, object]] = []

    async def __call__(
        self,
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[SimpleNamespace, str]:
        self.calls.append({"messages": list(messages), "kwargs": kwargs})
        return self._reply, model_name


def _completion(client: TestClient, **body: object):
    payload: dict[str, object] = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    payload.update(body)
    return client.post("/v1/chat/completions", json=payload)


def test_mcp_config_does_not_start_or_expose_router_side_gateway() -> None:
    app = create_app(_config(_mcp_config()))
    with TestClient(app) as client:
        health = client.get("/health").json()
        tools_status = client.get("/v1/tools").status_code
        mcp_status = client.get("/mcp").status_code

    assert app.state.gateway is None
    assert mcp_status == 404
    assert tools_status == 404
    assert health["mcp"] == {
        "enabled": False,
        "configured_servers": 1,
        "server_side_execution": False,
    }


def test_completion_passes_caller_tools_through_without_executing_them(monkeypatch) -> None:
    model = _ScriptedModel(_reply(tool_calls=[_tool_call("client_tool", '{"x":1}')]))
    monkeypatch.setattr(llm_client, "complete", model)

    caller_tool = {
        "type": "function",
        "function": {"name": "client_tool", "parameters": {}},
    }
    with TestClient(create_app(_config(_mcp_config()))) as client:
        response = _completion(client, tools=[caller_tool])

    assert response.status_code == 200
    assert model.calls[0]["kwargs"]["tools"] == [caller_tool]
    returned = response.json()["choices"][0]["message"]["tool_calls"]
    assert returned[0]["function"]["name"] == "client_tool"


def test_tools_call_endpoint_is_not_available_on_the_router() -> None:
    with TestClient(create_app(_config(_mcp_config()))) as client:
        response = client.post("/v1/tools/call", json={"name": "probe.add"})

    assert response.status_code == 404


def test_prompted_tool_mode_normalizes_json_tool_call(monkeypatch) -> None:
    model = _ScriptedModel(_reply('{"tool_calls":[{"name":"client_tool","arguments":{"x":1}}]}'))
    monkeypatch.setattr(llm_client, "complete", model)
    cfg = Config(
        models=[ModelConfig(name="m", provider="ollama", tool_mode=ToolMode.PROMPTED)],
        default_model="m",
    )
    caller_tool = {
        "type": "function",
        "function": {"name": "client_tool", "parameters": {"type": "object"}},
    }

    with TestClient(create_app(cfg)) as client:
        response = _completion(client, tools=[caller_tool])

    body = response.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    returned = body["choices"][0]["message"]["tool_calls"][0]
    assert returned["function"]["name"] == "client_tool"
    assert returned["function"]["arguments"] == '{"x":1}'
    assert "tools" not in model.calls[0]["kwargs"]
    assert model.calls[0]["messages"][0]["role"] == "system"


def test_disabled_tool_mode_rejects_tool_requests() -> None:
    cfg = Config(
        models=[ModelConfig(name="m", provider="ollama", tool_mode=ToolMode.DISABLED)],
        default_model="m",
    )
    caller_tool = {
        "type": "function",
        "function": {"name": "client_tool", "parameters": {"type": "object"}},
    }

    with TestClient(create_app(cfg)) as client:
        response = _completion(client, tools=[caller_tool])

    assert response.status_code == 400


def test_native_tool_mode_normalizes_fenced_json_tool_call(monkeypatch) -> None:
    model = _ScriptedModel(_reply('```json\n{"name":"client_tool","arguments":{"x":1}}\n```'))
    monkeypatch.setattr(llm_client, "complete", model)
    cfg = Config(
        models=[ModelConfig(name="m", provider="ollama")],
        default_model="m",
    )
    caller_tool = {
        "type": "function",
        "function": {"name": "client_tool", "parameters": {"type": "object"}},
    }

    with TestClient(create_app(cfg)) as client:
        response = _completion(client, tools=[caller_tool])

    body = response.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    message = body["choices"][0]["message"]
    assert message["content"] is None
    assert message["tool_calls"][0]["function"]["name"] == "client_tool"
    assert message["tool_calls"][0]["function"]["arguments"] == '{"x":1}'
    assert model.calls[0]["kwargs"]["tools"] == [caller_tool]
    assert "If native tool-calling is unavailable" in model.calls[0]["messages"][0]["content"]


def test_streaming_native_tool_mode_normalizes_text_tool_call(monkeypatch) -> None:
    async def fake_stream(
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[AsyncIterator[SimpleNamespace], str]:
        async def chunks() -> AsyncIterator[SimpleNamespace]:
            delta = SimpleNamespace(
                content='```json\n{"name":"client_tool","arguments":{"x":1}}\n```',
                tool_calls=None,
            )
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])

        return chunks(), model_name

    monkeypatch.setattr(llm_client, "stream", fake_stream)
    cfg = Config(
        models=[ModelConfig(name="m", provider="ollama")],
        default_model="m",
    )
    caller_tool = {
        "type": "function",
        "function": {"name": "client_tool", "parameters": {"type": "object"}},
    }

    with TestClient(create_app(cfg)) as client:
        response = _completion(client, stream=True, tools=[caller_tool])

    assert response.status_code == 200
    assert '"tool_calls":' in response.text
    assert '"name": "client_tool"' in response.text
    assert '"finish_reason": "tool_calls"' in response.text
    assert '"content": "```json' not in response.text


def test_streaming_prompted_tool_mode_normalizes_json_tool_call(monkeypatch) -> None:
    model = _ScriptedModel(_reply('{"tool_calls":[{"name":"client_tool","arguments":{"x":1}}]}'))
    monkeypatch.setattr(llm_client, "complete", model)
    cfg = Config(
        models=[ModelConfig(name="m", provider="ollama", tool_mode=ToolMode.PROMPTED)],
        default_model="m",
    )
    caller_tool = {
        "type": "function",
        "function": {"name": "client_tool", "parameters": {"type": "object"}},
    }

    with TestClient(create_app(cfg)) as client:
        response = _completion(client, stream=True, tools=[caller_tool])

    assert response.status_code == 200
    assert '"tool_calls":' in response.text
    assert '"finish_reason": "tool_calls"' in response.text


def test_repeated_failed_tool_call_returns_guard_response(monkeypatch) -> None:
    model = _ScriptedModel(_reply("should not call model"))
    monkeypatch.setattr(llm_client, "complete", model)
    messages: list[dict[str, object]] = [{"role": "user", "content": "create AGENTS.md"}]
    for index in range(3):
        call_id = f"call_{index}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "skill", "arguments": '{"id":"opencode/agents"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": (
                        '{"error":{"type":"tool.execution",'
                        '"message":"Unable to load skill opencode/agents"},"content":[]}'
                    ),
                },
            ]
        )

    with TestClient(create_app(_config())) as client:
        response = client.post("/v1/chat/completions", json={"model": "m", "messages": messages})

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["finish_reason"] == "stop"
    assert "failed 3 times" in body["choices"][0]["message"]["content"]
    assert "Unable to load skill opencode/agents" in body["choices"][0]["message"]["content"]
    assert model.calls == []


def test_repeated_failed_tool_call_streams_guard_response(monkeypatch) -> None:
    async def fake_stream(
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[AsyncIterator[SimpleNamespace], str]:
        raise AssertionError("guard should not call stream")

    monkeypatch.setattr(llm_client, "stream", fake_stream)
    messages: list[dict[str, object]] = [{"role": "user", "content": "create AGENTS.md"}]
    for index in range(3):
        call_id = f"call_{index}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "skill", "arguments": '{"id":"opencode/agents"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": (
                        '{"error":{"type":"tool.execution",'
                        '"message":"Unable to load skill opencode/agents"},"content":[]}'
                    ),
                },
            ]
        )

    with TestClient(create_app(_config())) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "stream": True, "messages": messages},
        )

    assert response.status_code == 200
    assert '"content": "Stopping because the tool `skill` failed 3 times' in response.text
    assert '"finish_reason": "stop"' in response.text


def test_accumulate_tool_call_deltas_handles_repeated_whole_arguments() -> None:
    acc: dict[int, dict[str, object]] = {}
    whole = '{"path": "apps/api-core"}'
    delta = SimpleNamespace(
        index=0,
        id="call_1",
        type="function",
        function=SimpleNamespace(name="filesystem__list_directory", arguments=whole),
    )

    _accumulate_tool_call_deltas(acc, [delta])
    _accumulate_tool_call_deltas(acc, [delta])

    assert acc[0]["arguments"] == whole
