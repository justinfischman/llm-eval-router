"""Per-model MCP tool permissions.

A policy answers one question: *may this model call this tool?* Patterns are
matched against qualified ``server.tool`` names and support three forms:

- ``*`` — everything
- ``server.*`` — every tool on one server
- ``server.tool`` — one exact tool

``deny`` is always evaluated after ``allow``, so a deny pattern cannot be
overridden by a broader allow. A model whose ``supports_tools`` is False is
denied everything regardless of policy, because handing tool schemas to a
model that can't use them produces errors or hallucinated calls.
"""
from __future__ import annotations

from typing import Any, Iterable, List, Optional

from llm_eval_router.config import Config, ModelConfig, ToolPolicyConfig

# Servers whose tools can modify the machine or read arbitrary files. These
# are denied by default for any model that isn't running locally — a remote
# provider should not get shell access just because it was routed a prompt.
DANGEROUS_NAMESPACES = ("bash", "filesystem")

# Servers whose results are a cache/index over the real filesystem, not the
# filesystem itself - useful for a genuine semantic question ("where is X
# implemented", "what calls Y"), but never proof that a file or directory
# does or doesn't exist. An index can be missing for a project entirely, or
# stale after files change; `bash`/`filesystem` always reflect what's
# actually on disk right now. Tools on these servers are still offered
# freely (they're not a permission concern the way DANGEROUS_NAMESPACES
# is), but the gateway leans on this list twice: once to tell the model
# up front, in the tool's own description, and once to tell it again if a
# call ever comes back looking like a miss - see
# ``mcp_gateway.gateway.ADVISORY_CAVEAT`` and ``MCPGateway.call_tool``.
ADVISORY_NAMESPACES = ("codebase-memory",)


def _matches(pattern: str, qualified_name: str) -> bool:
    """Does one pattern match a ``server.tool`` name?"""
    if pattern == "*":
        return True
    if pattern.endswith(".*"):
        return qualified_name.startswith(pattern[:-1])
    return pattern == qualified_name


class ToolPolicy:
    """Resolved, immutable view of what one model may call."""

    def __init__(
        self,
        model_name: str,
        allow: Iterable[str],
        deny: Iterable[str],
        max_iterations: int,
        tools_enabled: bool = True,
    ) -> None:
        self.model_name = model_name
        self.allow: List[str] = list(allow)
        self.deny: List[str] = list(deny)
        self.max_iterations = max_iterations
        # False when the model declares `supports_tools: false`.
        self.tools_enabled = tools_enabled

    def permits(self, qualified_name: str) -> bool:
        """Whether ``server.tool`` may be called by this model."""
        if not self.tools_enabled:
            return False
        if any(_matches(p, qualified_name) for p in self.deny):
            return False
        return any(_matches(p, qualified_name) for p in self.allow)

    def filter_tools(self, tools: Iterable[Any]) -> List[Any]:
        """Subset of tools this model may call, order preserved."""
        return [t for t in tools if self.permits(t.qualified_name)]

    def filter(self, qualified_names: Iterable[str]) -> List[str]:
        """Subset of names this model may call, order preserved."""
        return [n for n in qualified_names if self.permits(n)]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ToolPolicy(model={self.model_name!r}, allow={self.allow!r}, "
            f"deny={self.deny!r}, enabled={self.tools_enabled})"
        )


def default_policy_for(model: ModelConfig) -> ToolPolicyConfig:
    """The policy applied to a model with nothing configured explicitly.

    Local models get everything; anything reached over the network is denied
    the dangerous namespaces. This is the safe default — widen it deliberately
    with ``llm-eval-router tools policy``.
    """
    from llm_eval_router.config import Provider

    if model.provider == Provider.OLLAMA:
        return ToolPolicyConfig(model=model.name, allow=["*"], deny=[])
    return ToolPolicyConfig(
        model=model.name,
        allow=["*"],
        deny=[f"{ns}.*" for ns in DANGEROUS_NAMESPACES],
    )


def resolve_policy(config: Config, model_name: str) -> ToolPolicy:
    """Build the effective :class:`ToolPolicy` for a model.

    Precedence: an exact per-model policy, then a ``*`` policy, then the
    conservative built-in default. The model's ``supports_tools`` flag gates
    the whole thing.
    """
    model = config.get_model(model_name)
    configured: Optional[ToolPolicyConfig] = config.mcp.policy_for(model_name)

    if configured is None:
        configured = (
            default_policy_for(model)
            if model is not None
            else ToolPolicyConfig(
                model=model_name,
                allow=["*"],
                deny=[f"{ns}.*" for ns in DANGEROUS_NAMESPACES],
            )
        )

    return ToolPolicy(
        model_name=model_name,
        allow=configured.allow,
        deny=configured.deny,
        max_iterations=configured.max_iterations,
        tools_enabled=bool(model.supports_tools) if model is not None else True,
    )
