"""End-to-end gateway tests against a real stdio MCP subprocess.

These deliberately use a live server rather than mocks: the bugs that actually
bit during development (anyio cancel-scope teardown, transport construction,
name flattening) only appear against a real session. The probe server is
small, so the whole file still runs in a couple of seconds.

`asyncio.run` is used directly instead of pytest-asyncio to avoid adding a
test-only dependency — each test owns one event loop, which is also what the
gateway's per-connection supervisor design requires.
"""
import asyncio
import sys
from pathlib import Path

from llm_eval_router.config import MCPConfig, MCPServerConfig, MCPTransport
from llm_eval_router.mcp_gateway.gateway import MCPGateway, to_wire_name
from llm_eval_router.mcp_gateway.policy import ToolPolicy

PROBE = str(Path(__file__).parent / "mcp_probe_server.py")


def _server(name: str = "probe", **kwargs) -> MCPServerConfig:
    return MCPServerConfig(
        name=name,
        transport=MCPTransport.STDIO,
        command=sys.executable,
        args=[PROBE],
        **kwargs,
    )


def _config(*servers: MCPServerConfig, **kwargs) -> MCPConfig:
    return MCPConfig(enabled=True, servers=list(servers or (_server(),)), **kwargs)


def _run(coro_factory):
    """Run one async body in a fresh event loop."""
    return asyncio.run(coro_factory())


# -- pure helpers ---------------------------------------------------------
def test_to_wire_name_flattens_dots():
    """OpenAI and Anthropic both reject '.' in a function name."""
    assert to_wire_name("git.status") == "git__status"


# -- lifecycle ------------------------------------------------------------
def test_start_connects_and_lists_tools():
    async def body():
        async with MCPGateway(_config()) as gw:
            statuses = gw.statuses
            assert len(statuses) == 1
            assert statuses[0].connected is True
            assert statuses[0].tool_count == 6
            return sorted(t.qualified_name for t in gw.tools())

    assert _run(body) == [
        "probe.add",
        "probe.boom",
        "probe.bulk",
        "probe.create_directory",
        "probe.shout",
        "probe.write_file",
    ]


def test_disabled_server_is_never_connected():
    async def body():
        async with MCPGateway(_config(_server(enabled=False))) as gw:
            return gw.statuses, gw.tools()

    statuses, tools = _run(body)
    assert statuses == []
    assert tools == []


def test_unreachable_server_is_reported_not_raised():
    """One broken server must not stop the gateway from serving the others."""

    async def body():
        cfg = MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="broken",
                    transport=MCPTransport.STDIO,
                    command=sys.executable,
                    args=["-c", "raise SystemExit(1)"],
                ),
                _server("good"),
            ],
            connect_timeout=15.0,
        )
        async with MCPGateway(cfg) as gw:
            return {s.name: s.connected for s in gw.statuses}, len(gw.tools())

    connected, tool_count = _run(body)
    assert connected == {"broken": False, "good": True}
    assert tool_count == 6


def test_aclose_is_idempotent_and_clears_state():
    async def body():
        gw = MCPGateway(_config())
        await gw.start()
        await gw.aclose()
        await gw.aclose()  # must not raise
        return gw.tools()

    assert _run(body) == []


def test_start_twice_does_not_reconnect():
    async def body():
        async with MCPGateway(_config()) as gw:
            first = gw.statuses
            second = await gw.start()
            return first, second, len(gw.tools())

    first, second, count = _run(body)
    assert first == second
    assert count == 6


# -- naming and lookup ----------------------------------------------------
def test_tool_is_namespaced_by_server_name():
    async def body():
        async with MCPGateway(_config(_server("alpha"))) as gw:
            tool = gw.get("alpha.add")
            return tool.qualified_name, tool.wire_name, tool.name, tool.server

    assert _run(body) == ("alpha.add", "alpha__add", "add", "alpha")


def test_tool_prefix_changes_the_namespace():
    async def body():
        async with MCPGateway(_config(_server("probe", tool_prefix="calc"))) as gw:
            return gw.get("calc.add") is not None, gw.get("probe.add") is None

    assert _run(body) == (True, True)


def test_get_accepts_both_qualified_and_wire_names():
    async def body():
        async with MCPGateway(_config()) as gw:
            return gw.get("probe.add") is gw.get("probe__add")

    assert _run(body) is True


def test_get_unknown_returns_none():
    async def body():
        async with MCPGateway(_config()) as gw:
            return gw.get("nope.nope")

    assert _run(body) is None


def test_two_servers_sharing_a_prefix_are_deduplicated():
    """A qualified collision gets a deterministic '#2' suffix rather than one
    server's tools silently shadowing the other's."""

    async def body():
        cfg = _config(
            _server("one", tool_prefix="same"),
            _server("two", tool_prefix="same"),
        )
        async with MCPGateway(cfg) as gw:
            return sorted(t.qualified_name for t in gw.tools())

    names = _run(body)
    assert "same.add" in names
    assert "same.add#2" in names
    assert len(names) == 12


# -- schemas --------------------------------------------------------------
def test_openai_schema_shape():
    async def body():
        async with MCPGateway(_config()) as gw:
            return gw.get("probe.add").openai_schema()

    schema = _run(body)
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "probe__add"
    # The origin server is prefixed so a model can disambiguate same-named
    # tools coming from different servers.
    assert schema["function"]["description"].startswith("[probe]")
    assert "a" in schema["function"]["parameters"]["properties"]


def test_openai_schemas_are_filtered_by_policy():
    async def body():
        async with MCPGateway(_config()) as gw:
            allow_one = ToolPolicy("m", ["probe.add"], [], 8)
            deny_all = ToolPolicy("m", [], [], 8)
            return (
                [s["function"]["name"] for s in gw.openai_schemas(allow_one)],
                gw.openai_schemas(deny_all),
                len(gw.openai_schemas()),
            )

    allowed, denied, unfiltered = _run(body)
    assert allowed == ["probe__add"]
    assert denied == []
    assert unfiltered == 6


# -- invocation -----------------------------------------------------------
def test_call_tool_by_qualified_name():
    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool("probe.add", {"a": 12, "b": 18})

    result = _run(body)
    assert result.is_error is False
    assert "30" in result.text
    assert result.qualified_name == "probe.add"


def test_call_tool_by_wire_name():
    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool("probe__shout", {"text": "hi"})

    assert "HI" in _run(body).text


def test_unknown_tool_returns_error_result_not_exception():
    """The loop has to hand failures to the model as tool messages, so the
    gateway reports errors in-band instead of raising."""

    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool("ghost.tool", {})

    result = _run(body)
    assert result.is_error is True
    assert "Unknown tool" in result.text


def test_failing_tool_is_reported_as_error_result():
    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool("probe.boom", {})

    result = _run(body)
    assert result.is_error is True
    assert result.text


def test_failing_tool_call_logs_a_warning(caplog):
    """The whole point of instrumenting call_tool: a tool that errors must
    leave a server-side trace, not just an error string handed to the model."""

    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool("probe.boom", {})

    with caplog.at_level("WARNING", logger="llm_eval_router.mcp_gateway.gateway"):
        _run(body)

    assert any("probe.boom" in record.message for record in caplog.records)


def test_successful_tool_call_logs_start_and_ok(caplog):
    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool("probe.add", {"a": 1, "b": 2})

    with caplog.at_level("INFO", logger="llm_eval_router.mcp_gateway.gateway"):
        _run(body)

    messages = [record.message for record in caplog.records]
    assert any("Tool call start" in m and "probe.add" in m for m in messages)
    assert any("Tool call ok" in m and "probe.add" in m for m in messages)


def test_unknown_tool_call_logs_a_warning(caplog):
    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool("ghost.tool", {})

    with caplog.at_level("WARNING", logger="llm_eval_router.mcp_gateway.gateway"):
        _run(body)

    assert any("ghost.tool" in record.message for record in caplog.records)


def test_bad_arguments_are_reported_as_error_result():
    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool("probe.add", {"a": "not-a-number", "b": 1})

    assert _run(body).is_error is True


def test_concurrent_calls_on_one_session():
    """The tool loop fans out a whole round of calls with asyncio.gather."""

    async def body():
        async with MCPGateway(_config()) as gw:
            results = await asyncio.gather(
                *(gw.call_tool("probe.add", {"a": i, "b": i}) for i in range(8))
            )
            return [r.is_error for r in results], [r.text for r in results]

    errors, texts = _run(body)
    assert not any(errors)
    assert "14" in texts[7]

# -- advisory namespaces (codebase-memory: cache, not ground truth) -------
def test_openai_schema_adds_advisory_caveat_for_advisory_namespaces():
    """A tool from an ADVISORY_NAMESPACES server gets the authoritative-tool
    reminder baked into its description, so a model sees it before ever
    deciding whether to call the tool - not just after a miss. Named
    "codebase-memory" here (pointed at the same probe script as every other
    test) purely to land in ADVISORY_NAMESPACES; the mechanism only cares
    about the server name in config, not what binary backs it."""

    async def body():
        async with MCPGateway(_config(_server(name="codebase-memory"))) as gw:
            return gw.get("codebase-memory.add").openai_schema()

    schema = _run(body)
    assert schema["function"]["description"].startswith("[codebase-memory]")
    assert "NOT authoritative" in schema["function"]["description"]


def test_openai_schema_omits_advisory_caveat_for_other_servers():
    """The caveat is specific to advisory namespaces - an ordinary tool's
    description is untouched."""

    async def body():
        async with MCPGateway(_config()) as gw:
            return gw.get("probe.add").openai_schema()

    schema = _run(body)
    assert "NOT authoritative" not in schema["function"]["description"]


def test_call_tool_appends_reminder_on_a_miss_from_an_advisory_namespace():
    """A failing (or otherwise miss-looking) call to an advisory-namespace
    tool gets the reminder appended to the *result* too, right where the
    model is about to read it - not just left to the description to have
    sunk in already."""

    async def body():
        async with MCPGateway(_config(_server(name="codebase-memory"))) as gw:
            return await gw.call_tool("codebase-memory.boom", {})

    result = _run(body)
    assert result.is_error is True
    assert "NOT authoritative" in result.text


def test_call_tool_does_not_append_reminder_for_other_servers():
    """Same failing tool, ordinary namespace: no reminder, since it isn't
    one of the cache/index-backed servers this exists for."""

    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool("probe.boom", {})

    result = _run(body)
    assert result.is_error is True
    assert "NOT authoritative" not in result.text


def test_call_tool_does_not_append_reminder_on_a_genuine_hit():
    """A successful, non-miss-looking call from an advisory namespace stays
    exactly as the tool returned it - the reminder is for misses only, not
    stapled onto every response regardless of content."""

    async def body():
        async with MCPGateway(_config(_server(name="codebase-memory"))) as gw:
            return await gw.call_tool("codebase-memory.add", {"a": 20, "b": 22})

    result = _run(body)
    assert result.is_error is False
    assert "42" in result.text
    assert "NOT authoritative" not in result.text


# -- write_file / create_directory auto-recovery ---------------------------
def test_call_tool_recovers_from_a_missing_parent_directory(tmp_path):
    """Regression test for the real bug this shipped to fix: a small local
    model called `write_file` on a path whose parent directory didn't
    exist, got a genuine ENOENT error three times in a row, then - instead
    of calling `create_directory` itself - gave up and fabricated a
    "done!" answer with invented file contents. The gateway now closes
    this class of failure itself: on an ENOENT from `write_file`, it
    creates the missing parent with `create_directory` and retries the
    exact same write once, before the model ever sees an error at all."""
    target = tmp_path / "nested" / "dir" / "health.py"

    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool(
                "probe.write_file", {"path": str(target), "content": "# hi\n"}
            )

    result = _run(body)
    assert result.is_error is False
    assert "Wrote" in result.text
    assert target.exists()
    assert target.read_text() == "# hi\n"


def test_call_tool_leaves_a_non_enoent_write_failure_alone(tmp_path):
    """A write_file failure for any other reason (not a missing parent
    directory) is not something auto-mkdir can fix, so it must surface to
    the model exactly as before - recovery only ever fires for the one
    specific, mechanically-fixable case."""
    # A path whose parent exists but is a file, not a directory - a real
    # error auto-creating a directory on top of it can't and shouldn't fix.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    target = blocker / "health.py"

    async def body():
        async with MCPGateway(_config()) as gw:
            return await gw.call_tool(
                "probe.write_file", {"path": str(target), "content": "# hi\n"}
            )

    result = _run(body)
    assert result.is_error is True
    assert not target.exists()
