"""HTTP-level tests for the MCP gateway wired into the FastAPI app.

Two things matter most here:

1. With MCP off, the app must behave exactly as it did before the gateway
   existed — no gateway, no /mcp route, no tools injected into completions.
2. With MCP on, the aggregated tools are executed server-side for
   /v1/chat/completions and re-published at /mcp.

TestClient is used as a context manager throughout, because that is what
triggers FastAPI's lifespan (and therefore the gateway's connect/shutdown).
"""
import json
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
    ToolPolicyConfig,
)
from llm_eval_router.server import _accumulate_tool_call_deltas, create_app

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


def _stream_chunk(content=None, tool_call_deltas=None, finish_reason=None):
    """One streamed chunk, shaped like litellm's own (`chunk.choices[0].delta`
    / `.finish_reason`)."""
    delta = SimpleNamespace(content=content, tool_calls=tool_call_deltas)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


def _tool_call_delta(index, call_id=None, name=None, arguments=None):
    """One streamed tool-call fragment. Tests here always send a whole call
    in a single fragment (id + name + full arguments together) since the
    accumulator's job of stitching multi-fragment calls back together is
    exercised directly by its own unit coverage, not through the HTTP layer."""
    function = None
    if name is not None or arguments is not None:
        function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, id=call_id, type="function" if call_id else None, function=function)


class _ScriptedStream:
    """Like `_ScriptedModel`, but for `llm_client.stream`: each turn is a
    list of chunks replayed as an async generator, one turn consumed per
    call - so a scripted tool-call-then-answer exchange maps to two turns,
    exactly like `_ScriptedModel`'s two replies for the non-streaming loop."""

    def __init__(self, *turns):
        self._turns = list(turns)
        self.calls = []

    async def __call__(self, messages, model_name, config, **kwargs):
        self.calls.append({"messages": list(messages), "kwargs": kwargs})
        turn = self._turns.pop(0) if self._turns else [_stream_chunk(content="done", finish_reason="stop")]

        async def chunks():
            for c in turn:
                yield c

        return chunks(), model_name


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
    assert health["tools"] == 6


def test_tools_endpoint_lists_aggregated_tools():
    with TestClient(create_app(_config(_mcp_config()))) as client:
        body = client.get("/v1/tools").json()

    assert body["mcp_enabled"] is True
    by_name = {t["name"]: t for t in body["data"]}
    assert set(by_name) == {
        "probe.add",
        "probe.boom",
        "probe.bulk",
        "probe.create_directory",
        "probe.shout",
        "probe.write_file",
    }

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


# -- _accumulate_tool_call_deltas: reassembling streamed tool calls -------
def test_accumulate_tool_call_deltas_stitches_true_incremental_fragments():
    """The OpenAI-spec case: id/name arrive once, then arguments trickle in
    as partial JSON pieces that only become valid once fully joined."""
    acc: dict = {}
    _accumulate_tool_call_deltas(acc, [_tool_call_delta(0, "call_1", "probe__add", '{"a"')])
    _accumulate_tool_call_deltas(acc, [_tool_call_delta(0, arguments=': 20, ')])
    _accumulate_tool_call_deltas(acc, [_tool_call_delta(0, arguments='"b": 22}')])

    assert acc[0]["arguments"] == '{"a": 20, "b": 22}'
    assert acc[0]["name"] == "probe__add"
    assert acc[0]["id"] == "call_1"


def test_accumulate_tool_call_deltas_handles_a_backend_that_resends_the_whole_call():
    """Regression test: some backends (observed with Ollama via litellm)
    don't send incremental fragments at all - they resend the *complete*
    arguments string on more than one chunk for the same index. Naive
    concatenation used to glue two whole JSON objects together
    (`{"a": 1}{"a": 1}`), which litellm's ollama transform then rejected
    with `json.decoder.JSONDecodeError: Extra data`, surfacing to the
    caller as an opaque APIConnectionError and killing the stream. The
    accumulator must recognize the first resend as already-complete JSON
    and replace rather than append on the next one.
    """
    acc: dict = {}
    whole = '{"path": "apps/api-core"}'
    _accumulate_tool_call_deltas(acc, [_tool_call_delta(0, "call_1", "filesystem__list_directory", whole)])
    _accumulate_tool_call_deltas(acc, [_tool_call_delta(0, arguments=whole)])
    _accumulate_tool_call_deltas(acc, [_tool_call_delta(0, arguments=whole)])

    assert acc[0]["arguments"] == whole
    json.loads(acc[0]["arguments"])  # must still be valid, parseable JSON


def test_accumulate_tool_call_deltas_tracks_multiple_calls_independently():
    acc: dict = {}
    _accumulate_tool_call_deltas(
        acc,
        [
            _tool_call_delta(0, "call_1", "probe__add", '{"a": 1}'),
            _tool_call_delta(1, "call_2", "probe__shout", '{"text": "hi"}'),
        ],
    )

    assert acc[0]["arguments"] == '{"a": 1}'
    assert acc[1]["arguments"] == '{"text": "hi"}'


def test_streaming_offers_mcp_tools_and_keeps_the_plain_finish_when_none_are_called(monkeypatch):
    """No tool_calls at all: content streams straight through and finishes
    normally, same as a plain passthrough stream - the tool-aware path just
    offers the schemas either way, in case the model wants them."""
    stream = _ScriptedStream([_stream_chunk(content="hello", finish_reason="stop")])
    monkeypatch.setattr(llm_client, "stream", stream)

    with TestClient(create_app(_config(_mcp_config()))) as client:
        response = _completion(client, stream=True)

    assert response.status_code == 200
    assert "hello" in response.text
    assert "[DONE]" in response.text
    assert "tools" in stream.calls[0]["kwargs"]


def test_streaming_executes_tools_server_side(monkeypatch):
    """Same guarantee as the non-streaming loop (see
    test_completion_executes_tools_server_side), just delivered as one
    continuous SSE response: the tool call is run server-side, between two
    upstream turns, and never appears on the wire to the client."""
    stream = _ScriptedStream(
        [
            _stream_chunk(
                tool_call_deltas=[_tool_call_delta(0, "call_1", "probe__add", '{"a": 20, "b": 22}')],
                finish_reason="tool_calls",
            )
        ],
        [_stream_chunk(content="The sum is 42.", finish_reason="stop")],
    )
    monkeypatch.setattr(llm_client, "stream", stream)

    with TestClient(create_app(_config(_mcp_config()))) as client:
        response = _completion(client, stream=True)

    assert response.status_code == 200
    assert "The sum is 42." in response.text
    assert "[DONE]" in response.text
    # The intermediate tool call itself never reaches the client.
    assert "probe__add" not in response.text
    assert len(stream.calls) == 2

    tool_messages = [m for m in stream.calls[1]["messages"] if m.get("role") == "tool"]
    assert "42" in tool_messages[0]["content"]


def test_streaming_returns_caller_tool_calls_for_the_client_to_run(monkeypatch):
    """A call to the caller's own tool (not one of ours) can't be executed
    here, so it's handed back as one consolidated delta and the stream ends
    - mirroring test_completion_returns_caller_tool_calls_for_the_client_to_run."""
    stream = _ScriptedStream(
        [
            _stream_chunk(
                tool_call_deltas=[_tool_call_delta(0, "call_1", "client_tool", "{}")],
                finish_reason="tool_calls",
            )
        ],
    )
    monkeypatch.setattr(llm_client, "stream", stream)

    caller_tool = {"type": "function", "function": {"name": "client_tool", "parameters": {}}}
    with TestClient(create_app(_config(_mcp_config()))) as client:
        response = _completion(client, stream=True, tools=[caller_tool])

    assert response.status_code == 200
    assert "client_tool" in response.text
    assert "[DONE]" in response.text
    # Nothing for the router to execute, so the model is only asked once.
    assert len(stream.calls) == 1


def test_streaming_iteration_cap_forces_final_answer(monkeypatch):
    stream = _ScriptedStream(
        [
            _stream_chunk(
                tool_call_deltas=[_tool_call_delta(0, "call_1", "probe__add", '{"a": 1, "b": 1}')],
                finish_reason="tool_calls",
            )
        ],
        [
            _stream_chunk(
                tool_call_deltas=[_tool_call_delta(0, "call_2", "probe__add", '{"a": 2, "b": 2}')],
                finish_reason="tool_calls",
            )
        ],
        [_stream_chunk(content="Final from gathered evidence.", finish_reason="stop")],
    )
    monkeypatch.setattr(llm_client, "stream", stream)

    cfg = _config(_mcp_config(tool_policies=[]))
    cfg.mcp.tool_policies = [
        ToolPolicyConfig(model="m", allow=["probe.*"], deny=[], max_iterations=2)
    ]
    with TestClient(create_app(cfg)) as client:
        response = _completion(client, stream=True)

    assert response.status_code == 200
    assert "Final from gathered evidence." in response.text
    assert "[DONE]" in response.text
    assert len(stream.calls) == 3
    assert "tools" in stream.calls[0]["kwargs"]
    assert "tools" in stream.calls[1]["kwargs"]
    assert "tools" not in stream.calls[2]["kwargs"]
    assert "Do not call more tools" in stream.calls[2]["messages"][-1]["content"]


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
