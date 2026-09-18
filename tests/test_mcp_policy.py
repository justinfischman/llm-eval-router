"""Per-model tool-permission resolution.

The security-relevant properties here are: deny always beats allow, a model
that declares `supports_tools: false` is denied everything, and a model with
no explicit policy gets the conservative default rather than full access.
"""
from llm_eval_router.config import (
    Config,
    MCPConfig,
    ModelConfig,
    ToolPolicyConfig,
)
from llm_eval_router.mcp_gateway.policy import (
    DANGEROUS_NAMESPACES,
    ToolPolicy,
    default_policy_for,
    resolve_policy,
)


def _policy(allow, deny=(), *, enabled=True, max_iterations=8) -> ToolPolicy:
    return ToolPolicy("m", allow, deny, max_iterations, enabled)


# -- pattern matching -----------------------------------------------------
def test_star_allows_everything():
    assert _policy(["*"]).permits("bash.run") is True


def test_server_wildcard_scopes_to_one_server():
    p = _policy(["git.*"])
    assert p.permits("git.status") is True
    assert p.permits("github.status") is False


def test_server_wildcard_does_not_match_bare_server_name():
    """'git.*' should match tools *on* git, not a tool literally named 'git'."""
    assert _policy(["git.*"]).permits("git") is False


def test_exact_pattern_matches_only_itself():
    p = _policy(["fetch.fetch"])
    assert p.permits("fetch.fetch") is True
    assert p.permits("fetch.other") is False


def test_unlisted_tool_is_denied():
    assert _policy(["git.*"]).permits("bash.run") is False


def test_empty_allow_denies_everything():
    assert _policy([]).permits("git.status") is False


# -- deny precedence ------------------------------------------------------
def test_deny_beats_broad_allow():
    assert _policy(["*"], ["bash.*"]).permits("bash.run") is False


def test_deny_beats_exact_allow():
    """A narrower allow must not be able to override an explicit deny."""
    assert _policy(["bash.run"], ["bash.run"]).permits("bash.run") is False


def test_deny_does_not_overreach():
    p = _policy(["*"], ["bash.*"])
    assert p.permits("git.status") is True


# -- supports_tools gate --------------------------------------------------
def test_tools_disabled_denies_everything():
    assert _policy(["*"], enabled=False).permits("git.status") is False


# -- filter ---------------------------------------------------------------
def test_filter_preserves_order_and_drops_denied():
    p = _policy(["*"], ["bash.*"])
    assert p.filter(["git.status", "bash.run", "fetch.fetch"]) == [
        "git.status",
        "fetch.fetch",
    ]


# -- defaults -------------------------------------------------------------
def test_local_ollama_model_gets_full_access():
    allowed = default_policy_for(ModelConfig(name="local", provider="ollama"))
    assert allowed.allow == ["*"]
    assert allowed.deny == []


def test_remote_model_is_denied_dangerous_namespaces():
    """A cloud provider shouldn't get shell access just by being routed a prompt."""
    policy = default_policy_for(ModelConfig(name="gpt", provider="openai"))
    assert policy.allow == ["*"]
    for namespace in DANGEROUS_NAMESPACES:
        assert f"{namespace}.*" in policy.deny


# -- resolve_policy -------------------------------------------------------
def _config(**mcp_kwargs) -> Config:
    return Config(
        models=[
            ModelConfig(name="local", provider="ollama"),
            ModelConfig(name="cloud", provider="openai"),
            ModelConfig(name="dumb", provider="openai", supports_tools=False),
        ],
        mcp=MCPConfig(**mcp_kwargs),
    )


def test_resolve_uses_explicit_policy():
    cfg = _config(tool_policies=[ToolPolicyConfig(model="cloud", allow=["git.*"])])
    resolved = resolve_policy(cfg, "cloud")
    assert resolved.permits("git.status") is True
    assert resolved.permits("fetch.fetch") is False


def test_explicit_policy_can_widen_past_the_default():
    """An explicit allow of a dangerous namespace overrides the safe default."""
    cfg = _config(tool_policies=[ToolPolicyConfig(model="cloud", allow=["bash.*"])])
    assert resolve_policy(cfg, "cloud").permits("bash.run") is True


def test_resolve_falls_back_to_default_for_unconfigured_model():
    cfg = _config()
    assert resolve_policy(cfg, "cloud").permits("bash.run") is False
    assert resolve_policy(cfg, "local").permits("bash.run") is True


def test_resolve_honours_supports_tools_over_policy():
    """Even an explicit '*' allow can't give tools to a model that can't use them."""
    cfg = _config(tool_policies=[ToolPolicyConfig(model="dumb", allow=["*"])])
    resolved = resolve_policy(cfg, "dumb")
    assert resolved.tools_enabled is False
    assert resolved.permits("git.status") is False


def test_resolve_for_unknown_model_is_conservative():
    resolved = resolve_policy(_config(), "never-heard-of-it")
    assert resolved.permits("git.status") is True
    assert resolved.permits("bash.run") is False


def test_resolve_carries_max_iterations():
    cfg = _config(
        tool_policies=[ToolPolicyConfig(model="cloud", allow=["*"], max_iterations=3)]
    )
    assert resolve_policy(cfg, "cloud").max_iterations == 3
