"""Validation rules for the MCP half of the config model.

These are pure-pydantic checks — no servers are launched. The point is that a
mistake in config.yaml (wrong transport fields, a duplicate server name, a
policy aimed at a model that doesn't exist) fails loudly at load time rather
than deep inside a request.
"""
import pytest
from pydantic import ValidationError

from llm_eval_router.config import (
    Config,
    MCPConfig,
    MCPServerConfig,
    MCPTransport,
    ModelConfig,
    Purpose,
    ToolPolicyConfig,
)


def _stdio(name: str = "probe", **kwargs) -> MCPServerConfig:
    return MCPServerConfig(name=name, transport=MCPTransport.STDIO, command="echo", **kwargs)


# -- transport cross-validation -------------------------------------------
def test_stdio_requires_command():
    with pytest.raises(ValidationError, match="requires 'command'"):
        MCPServerConfig(name="broken", transport=MCPTransport.STDIO)


def test_stdio_rejects_url():
    with pytest.raises(ValidationError, match="'url' is not applicable"):
        MCPServerConfig(
            name="broken",
            transport=MCPTransport.STDIO,
            command="echo",
            url="http://localhost:1234/mcp",
        )


def test_http_requires_url():
    with pytest.raises(ValidationError, match="requires 'url'"):
        MCPServerConfig(name="broken", transport=MCPTransport.HTTP)


def test_http_rejects_command():
    with pytest.raises(ValidationError, match="'command' is not applicable"):
        MCPServerConfig(
            name="broken",
            transport=MCPTransport.HTTP,
            url="http://localhost:1234/mcp",
            command="echo",
        )


def test_sse_transport_accepts_url_only():
    server = MCPServerConfig(
        name="remote", transport=MCPTransport.SSE, url="http://localhost:1234/sse"
    )
    assert server.transport is MCPTransport.SSE


# -- namespacing ----------------------------------------------------------
def test_namespace_defaults_to_name():
    assert _stdio("git").namespace == "git"


def test_tool_prefix_overrides_namespace():
    """Lets two installs of the same server coexist under distinct prefixes."""
    assert _stdio("git", tool_prefix="vcs").namespace == "vcs"


# -- MCPConfig lookups ----------------------------------------------------
def test_get_server_finds_and_misses():
    cfg = MCPConfig(servers=[_stdio("a"), _stdio("b")])
    assert cfg.get_server("b").name == "b"
    assert cfg.get_server("nope") is None


def test_policy_for_prefers_exact_over_wildcard():
    cfg = MCPConfig(
        tool_policies=[
            ToolPolicyConfig(model="*", allow=["*"]),
            ToolPolicyConfig(model="coder", allow=["git.*"]),
        ]
    )
    assert cfg.policy_for("coder").allow == ["git.*"]


def test_policy_for_falls_back_to_wildcard():
    cfg = MCPConfig(tool_policies=[ToolPolicyConfig(model="*", allow=["fetch.*"])])
    assert cfg.policy_for("anything").allow == ["fetch.*"]


def test_policy_for_returns_none_when_nothing_matches():
    assert MCPConfig().policy_for("coder") is None


def test_mcp_is_disabled_by_default():
    """MCP must be opt-in: an existing config gains no new behaviour on upgrade."""
    assert Config().mcp.enabled is False


# -- Config-level cross validation ----------------------------------------
def test_duplicate_server_names_rejected():
    with pytest.raises(ValidationError, match="duplicate MCP server name"):
        Config(mcp=MCPConfig(servers=[_stdio("dupe"), _stdio("dupe")]))


def test_policy_for_unknown_model_rejected():
    with pytest.raises(ValidationError, match="unknown model 'ghost'"):
        Config(
            models=[ModelConfig(name="real", provider="openai")],
            mcp=MCPConfig(tool_policies=[ToolPolicyConfig(model="ghost")]),
        )


def test_wildcard_policy_needs_no_matching_model():
    cfg = Config(
        models=[ModelConfig(name="real", provider="openai")],
        mcp=MCPConfig(tool_policies=[ToolPolicyConfig(model="*")]),
    )
    assert cfg.mcp.policy_for("real").model == "*"


# -- purpose --------------------------------------------------------------
def test_get_model_by_purpose():
    cfg = Config(
        models=[
            ModelConfig(name="big", provider="openai"),
            ModelConfig(name="small", provider="ollama", purpose=Purpose.SUMMARIZE),
        ]
    )
    assert cfg.get_model_by_purpose(Purpose.SUMMARIZE).name == "small"
    assert cfg.get_model_by_purpose(Purpose.MEMORY) is None


def test_models_support_tools_by_default():
    assert ModelConfig(name="m", provider="openai").supports_tools is True
