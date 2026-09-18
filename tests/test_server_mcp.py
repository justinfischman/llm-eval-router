"""HTTP-level tests for the MCP gateway wired into the FastAPI app.

Two things matter most here:

1. With MCP off, the app must behave exactly as it did before the gateway
   existed — no gateway, no /mcp route, no tools injected into completions.
2. With MCP on, the aggregated tools are executed server-side for
   /v1/chat/completions and re-published at /mcp.

TestClient is used as a context manager throughout, because that is what
triggers FastAPI's lifespan (and therefore the gateway's connect/shutdown).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from llm_eval_router import llm_client
from llm_eval_router.config import (
    Config,
    MCPConfig,
    MCPServerConfig,
    MCPTransport,
    ModelConfig,
)
from llm_eval_router.server import create_app

PROBE = str(Path(__file__).parent / "mcp_probe_server.py")


def _mcp_config(**kwargs) -> MCPConfig:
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
        **kwargs,
    )


def _config(mcp: MCPConfig | None = None, **model_kwargs) -> Config:
    return Config(
        models=[ModelConfig(name="m", provider="ollama", **model_kwargs)],
        default_model="m",
        mcp=mcp or MCPConfig(),
    )


def _reply(content=None, tool_calls=None):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        id="chatcmpl-test",
        created=1700000000,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def _tool_call(name: str, arguments: str, call_id: str = "call_1"):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class _ScriptedModel:
    def __init__(self, *replies):
        self._replies = list(replies)
        self.calls = []

    async def __call__(self, messages, model_name, config, **kwargs):
        self.calls.append({"messages": list(messages), "kwargs": kwargs})
        reply = self._replies.pop(0) if self._replies else _reply("done")
        return reply, model_name


def _completion(client: TestClient, **body):
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    payload.update(body)
    return client.post("/v1/chat/completions", json=payload)


# -- MCP disabled: the pre-existing behaviour must be untouched -----------
def test_mcp_disabled_leaves_no_gateway():
    app = create_app(_config())
    with TestClient(app) as client:
        assert app.state.gateway is None
        assert client.get("/health").json()["mcp"] == {"enabled": False}


def test_mcp_disabled_has_no_mcp_route():
    with TestClient(create_app(_config())) as client:
        assert client.get("/mcp").status_code == 404


def test_mcp_disabled_does_not_inject_tools(monkeypatch):
    """The passthrough path must not gain a `tools` kwarg it never had."""
    model = _ScriptedModel(_reply("plain answer"))
    monkeypatch.setattr(llm_client, "complete", model)

    with TestClient(create_app(_config())) as client:
        response = _completion(client)

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "plain answer"
    assert "tools" not in model.calls[0]["kwargs"]


def test_mcp_disabled_still_passes_caller_tools_through(monkeypatch):
    """Classic tool-calling passthrough: the caller's tools reach the model and
    the model's tool_calls come straight back out."""
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("client_tool", '{"x": 1}')])
    )
    monkeypatch.setattr(llm_client, "complete", model)

    caller_tool = {
        "type": "function",
        "function": {"name": "client_tool", "parameters": {}},
    }
    with TestClient(create_app(_config())) as client:
        response = _completion(client, tools=[caller_tool])

    assert model.calls[0]["kwargs"]["tools"] == [caller_tool]
    returned = response.json()["choices"][0]["message"]["tool_calls"]
    assert returned[0]["function"]["name"] == "client_tool"


def test_tools_endpoint_reports_disabled():
    with TestClient(create_app(_config())) as client:
        body = client.get("/v1/tools").json()
    assert body == {"object": "list", "data": [], "mcp_enabled": False}


def test_tools_call_endpoint_404s_when_disabled():
    with TestClient(create_app(_config())) as client:
        response = client.post("/v1/tools/call", json={"name": "probe.add"})
    assert response.status_code == 404


# -- MCP enabled: startup and introspection -------------------------------
def test_gateway_connects_during_lifespan():
    with TestClient(create_app(_config(_mcp_config()))) as client:
        health = client.get("/health").json()["mcp"]

    assert health["enabled"] is True
    assert health["servers_connected"] == 1
    assert health["tools"] == 4


def test_tools_endpoint_lists_aggregated_tools():
    with TestClient(create_app(_config(_mcp_config()))) as client:
        body = client.get("/v1/tools").json()

    assert body["mcp_enabled"] is True
    by_name = {t["name"]: t for t in body["data"]}
    assert set(by_name) == {"probe.add", "probe.boom", "probe.bulk", "probe.shout"}

    add = by_name["probe.add"]
    assert add["wire_name"] == "probe__add"
    assert add["server"] == "probe"
    assert "a" in add["input_schema"]["properties"]
    assert add["permitted"] is True


def test_tools_endpoint_marks_denied_tools_for_a_model():
    from llm_eval_router.config import ToolPolicyConfig

    cfg = Config(
        models=[ModelConfig(name="m", provider="ollama")],
        default_model="m",
        mcp=_mcp_config(
            tool_policies=[ToolPolicyConfig(model="m", allow=["probe.add"])]
        ),
    )
    with TestClient(create_app(cfg)) as client:
        body = client.get("/v1/tools", params={"model": "m"}).json()

    permitted = {t["name"]: t["permitted"] for t in body["data"]}
    assert permitted["probe.add"] is True
    assert permitted["probe.shout"] is False


# -- MCP enabled: direct tool invocation ----------------------------------
def test_tools_call_executes_a_tool():
    with TestClient(create_app(_config(_mcp_config()))) as client:
        body = client.post(
            "/v1/tools/call",
            json={"name": "probe.add", "arguments": {"a": 20, "b": 22}},
        ).json()

    assert body["is_error"] is False
    assert "42" in body["content"]
    assert body["name"] == "probe.add"


def test_tools_call_accepts_a_wire_name():
    with TestClient(create_app(_config(_mcp_config()))) as client:
        body = client.post(
            "/v1/tools/call",
            json={"name": "probe__shout", "arguments": {"text": "quiet"}},
        ).json()

    assert "QUIET" in body["content"]


def test_tools_call_reports_unknown_tool_in_band():
    with TestClient(create_app(_config(_mcp_config()))) as client:
        body = client.post("/v1/tools/call", json={"name": "nope.nope"}).json()

    assert body["is_error"] is True
    assert "Unknown tool" in body["content"]


def test_tools_call_enforces_the_model_policy():
    """This endpoint must not be a way around a model's restrictions."""
    from llm_eval_router.config import ToolPolicyConfig

    cfg = Config(
        models=[ModelConfig(name="m", provider="ollama")],
        default_model="m",
        mcp=_mcp_config(
            tool_policies=[
                ToolPolicyConfig(model="m", allow=["*"], deny=["probe.shout"])
            ]
        ),
    )
    with TestClient(create_app(cfg)) as client:
        denied = client.post(
            "/v1/tools/call",
            json={"name": "probe.shout", "arguments": {"text": "x"}, "model": "m"},
        )
        # Without a model, no policy applies.
        allowed = client.post(
            "/v1/tools/call",
            json={"name": "probe.shout", "arguments": {"text": "x"}},
        )

    assert denied.status_code == 403
    assert "not permitted" in denied.json()["detail"]
    assert allowed.status_code == 200


# -- MCP enabled: server-side tool execution in completions ---------------
def test_completion_executes_tools_server_side(monkeypatch):
    """The whole point of the inbound gateway: a plain OpenAI client sends one
    request and gets one finished answer, with the tool run in between."""
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__add", '{"a": 20, "b": 22}')]),
        _reply("The sum is 42."),
    )
    monkeypatch.setattr(llm_client, "complete", model)

    with TestClient(create_app(_config(_mcp_config()))) as client:
        response = _completion(client)

    assert response.status_code == 200
    body = response.json()
    # The caller sees only the final answer, never the intermediate tool call.
    assert body["choices"][0]["message"]["content"] == "The sum is 42."
    assert body["choices"][0]["message"].get("tool_calls") is None
    assert len(model.calls) == 2

    tool_messages = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"]
    assert "42" in tool_messages[0]["content"]


def test_completion_offers_mcp_tools_to_the_model(monkeypatch):
    model = _ScriptedModel(_reply("no tools needed"))
    monkeypatch.setattr(llm_client, "complete", model)

    with TestClient(create_app(_config(_mcp_config()))) as client:
        _completion(client)

    offered = {t["function"]["name"] for t in model.calls[0]["kwargs"]["tools"]}
    assert "probe__add" in offered


def test_completion_merges_caller_tools_with_mcp_tools(monkeypatch):
    """Caller tools must be advertised too, and not duplicated."""
    model = _ScriptedModel(_reply("hi"))
    monkeypatch.setattr(llm_client, "complete", model)

    caller_tool = {
        "type": "function",
        "function": {"name": "client_tool", "parameters": {}},
    }
    with TestClient(create_app(_config(_mcp_config()))) as client:
        _completion(client, tools=[caller_tool])

    names = [t["function"]["name"] for t in model.calls[0]["kwargs"]["tools"]]
    assert "client_tool" in names
    assert "probe__add" in names
    assert len(names) == len(set(names))


def test_completion_returns_caller_tool_calls_for_the_client_to_run(monkeypatch):
    model = _ScriptedModel(_reply(tool_calls=[_tool_call("client_tool", "{}")]))
    monkeypatch.setattr(llm_client, "complete", model)

    caller_tool = {
        "type": "function",
        "function": {"name": "client_tool", "parameters": {}},
    }
    with TestClient(create_app(_config(_mcp_config()))) as client:
        response = _completion(client, tools=[caller_tool])

    returned = response.json()["choices"][0]["message"]["tool_calls"]
    assert returned[0]["function"]["name"] == "client_tool"


def test_completion_skips_the_loop_for_a_model_without_tool_support(monkeypatch):
    """`supports_tools: false` must mean no schemas are ever sent."""
    model = _ScriptedModel(_reply("plain"))
    monkeypatch.setattr(llm_client, "complete", model)

    cfg = _config(_mcp_config(), supports_tools=False)
    with TestClient(create_app(cfg)) as client:
        response = _completion(client)

    assert response.status_code == 200
    assert "tools" not in model.calls[0]["kwargs"]


def test_streaming_bypasses_the_tool_loop(monkeypatch):
    """A stream can't be paused to run a tool, so it takes the plain path."""

    async def fake_stream(messages, model_name, config, **kwargs):
        async def chunks():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="hello", tool_calls=None),
                        finish_reason=None,
                    )
                ]
            )

        return chunks(), model_name

    monkeypatch.setattr(llm_client, "stream", fake_stream)

    with TestClient(create_app(_config(_mcp_config()))) as client:
        response = _completion(client, stream=True)

    assert response.status_code == 200
    assert "hello" in response.text
    assert "[DONE]" in response.text


# -- MCP enabled: the outbound /mcp endpoint ------------------------------
def test_mcp_endpoint_is_absent_when_expose_is_off():
    cfg = _config(_mcp_config(expose_endpoint=False))
    with TestClient(create_app(cfg)) as client:
        assert client.get("/mcp").status_code == 404


def test_mcp_endpoint_round_trip():
    """A real MCP client lists and calls tools through /mcp, proving the
    aggregate re-exposure works end to end over ASGI."""
    import asyncio

    # The MCP SDK ships its own httpx fork and only accepts a client of that
    # type, so the in-process ASGI transport has to come from there too.
    import httpx2
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    app = create_app(_config(_mcp_config()))

    async def body():
        # The lifespan is entered by hand rather than via TestClient, because
        # the gateway's upstream sessions live on whichever loop started them:
        # a TestClient lifespan would pin them to its own worker-thread loop
        # and every call from here would cross loops and stall.
        async with app.router.lifespan_context(app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                base_url="http://testserver",
            ) as http_client:
                async with streamable_http_client(
                    url="http://testserver/mcp", http_client=http_client
                ) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        result = await session.call_tool(
                            "probe__add", {"a": 7, "b": 8}
                        )
                        return listed, result

    listed, result = asyncio.run(body())

    names = {t.name for t in listed.tools}
    assert "probe__add" in names
    # Schemas are passed through from upstream, not re-derived.
    add = next(t for t in listed.tools if t.name == "probe__add")
    assert "a" in add.input_schema["properties"]
    assert add.description.startswith("[probe]")

    assert result.is_error is False
    assert "15" in result.content[0].text


def test_mcp_endpoint_respects_expose_policy():
    """The /mcp surface can be narrower than what the router itself may call."""
    import asyncio

    import httpx2
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.server.streamable_http_manager import (
        StreamableHTTPASGIApp,
        StreamableHTTPSessionManager,
    )

    from llm_eval_router.mcp_gateway.expose import build_aggregate_server
    from llm_eval_router.mcp_gateway.policy import ToolPolicy

    app = create_app(_config(_mcp_config(expose_endpoint=False)))
    gateway = app.state.gateway

    # Re-mount /mcp with an explicit narrow policy.
    narrow = ToolPolicy("expose", ["probe.add"], [], 8)
    manager = StreamableHTTPSessionManager(
        app=build_aggregate_server(gateway, policy=narrow)
    )
    app.mount("/mcp", StreamableHTTPASGIApp(manager))

    async def body():
        # Same single-loop requirement as the round-trip test; the session
        # manager is run here too because the app's own lifespan only runs one
        # when expose_endpoint is on.
        async with app.router.lifespan_context(app), manager.run():
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                base_url="http://testserver",
            ) as http_client:
                async with streamable_http_client(
                    url="http://testserver/mcp", http_client=http_client
                ) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        blocked = await session.call_tool(
                            "probe__shout", {"text": "x"}
                        )
                        return listed, blocked

    listed, blocked = asyncio.run(body())

    assert {t.name for t in listed.tools} == {"probe__add"}
    # A tool that isn't advertised must also be refused if called directly.
    assert blocked.is_error is True
    assert "not exposed" in blocked.content[0].text
