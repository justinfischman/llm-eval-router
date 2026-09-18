"""build_transport()'s stdio cwd/env defaulting.

Regression coverage for a real bug: a stdio MCP server with no explicit
`cwd` used to inherit whatever ambient working directory (and HOME) the
router process itself happened to have at launch - invisible until a
file-dependent tool silently read/wrote in the wrong place (e.g. under
`/` or another user's home instead of the caller's actual home). See
transports.py::build_transport.
"""
from pathlib import Path

from llm_eval_router.config import MCPServerConfig, MCPTransport
from llm_eval_router.mcp_gateway.transports import build_transport


def _stdio_server(**kwargs) -> MCPServerConfig:
    return MCPServerConfig(name="probe", transport=MCPTransport.STDIO, command="npx", args=["-y", "some-tool"], **kwargs)


def test_unset_cwd_defaults_to_the_real_home_directory():
    transport = build_transport(_stdio_server())
    assert transport.cwd == str(Path.home())


def test_unset_cwd_default_also_sets_home_in_env():
    transport = build_transport(_stdio_server())
    assert transport.env["HOME"] == str(Path.home())


def test_explicit_cwd_is_not_overridden():
    transport = build_transport(_stdio_server(cwd="/some/project/dir"))
    assert transport.cwd == "/some/project/dir"


def test_explicit_home_env_override_is_not_overridden():
    transport = build_transport(_stdio_server(env={"HOME": "/some/other/home"}))
    assert transport.env["HOME"] == "/some/other/home"


def test_env_still_inherits_the_parent_process_environment(monkeypatch):
    monkeypatch.setenv("SOME_MARKER_VAR", "present")
    transport = build_transport(_stdio_server())
    assert transport.env["SOME_MARKER_VAR"] == "present"
