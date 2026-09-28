"""Executable probes for the router's intended production contract."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from llm_eval_router import llm_client
from llm_eval_router.config import (
    Config,
    MCPConfig,
    MCPServerConfig,
    MCPTransport,
    ModelConfig,
    Purpose,
    RouteConfig,
    RoutingStrategy,
    SmartRoutingConfig,
)
from llm_eval_router.server import create_app

ROUTING_PROBE = (
    "I have a Python stack trace from a failing SQL migration. Diagnose the "
    "likely root cause and propose a fix."
)
GENERIC_PROBE = "Write a calm two-sentence product update for a weekly status note."
CLIENT_TOOL_PROBE = "Use the add tool to compute 1847 + 2936."


def _reply(content: str | None = None, tool_calls: list[SimpleNamespace] | None = None) -> SimpleNamespace:
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        id="chatcmpl-validation-probe",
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
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def __call__(
        self,
        messages: list[dict[str, object]],
        model_name: str,
        config: Config,
        **kwargs: object,
    ) -> tuple[SimpleNamespace, str]:
        self.calls.append({"messages": list(messages), "model": model_name, "kwargs": kwargs})
        if "tools" in kwargs:
            return _reply(tool_calls=[_tool_call("client_add", '{"a":1847,"b":2936}')]), model_name
        return _reply(f"served by {model_name}"), model_name


def test_validation_probes_route_and_leave_tools_to_the_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model = _ScriptedModel()
    monkeypatch.setattr(llm_client, "complete", model)
    cfg = Config(
        routing_strategy=RoutingStrategy.HYBRID,
        default_model="auto",
        models=[
            ModelConfig(name="general", provider="ollama", purpose=Purpose.GENERAL),
            ModelConfig(name="debugger", provider="ollama", tier="free"),
        ],
        routes=[
            RouteConfig(
                name="debug",
                utterances=["python", "sql", "stack trace", "migration"],
                model="debugger",
            )
        ],
        smart_routing=SmartRoutingConfig(state_file=str(tmp_path / "state.json")),
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="probe",
                    transport=MCPTransport.STDIO,
                    command=sys.executable,
                    args=[str(Path(__file__).parent / "mcp_probe_server.py")],
                )
            ],
        ),
    )
    caller_tool = {
        "type": "function",
        "function": {"name": "client_add", "parameters": {"type": "object"}},
    }

    with TestClient(create_app(cfg)) as client:
        debug_response = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": ROUTING_PROBE}]},
        )
        generic_response = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": GENERIC_PROBE}]},
        )
        tool_response = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": CLIENT_TOOL_PROBE}],
                "tools": [caller_tool],
            },
        )
        health = client.get("/health").json()

    assert debug_response.status_code == 200
    assert debug_response.json()["routed_model"] == "debugger"
    assert generic_response.status_code == 200
    assert generic_response.json()["routed_model"] == "general"

    body = tool_response.json()
    returned = body["choices"][0]["message"]["tool_calls"]
    assert returned[0]["function"]["name"] == "client_add"
    assert returned[0]["function"]["arguments"] == '{"a":1847,"b":2936}'
    assert model.calls[-1]["kwargs"]["tools"] == [caller_tool]

    assert health["mcp"] == {
        "enabled": False,
        "configured_servers": 1,
        "server_side_execution": False,
    }
