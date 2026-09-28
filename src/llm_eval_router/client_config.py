"""Client-facing setup helpers.

These helpers deliberately produce generic connection snippets instead of
tool-specific installers. Different LLM clients expose their MCP settings in
different places, but most of them accept one of these two shapes: a direct
streamable-HTTP endpoint, or a stdio launcher that proxies to that endpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from llm_eval_router.config import Config, MCPServerConfig, MCPTransport


class MCPExportStyle(str, Enum):
    """Supported generic MCP client config shapes."""

    STREAMABLE_HTTP = "streamable-http"
    STDIO_PROXY = "stdio-proxy"


@dataclass(frozen=True)
class ClientEndpoint:
    """URLs a client can use once ``llm-eval-router serve`` is running."""

    base_url: str
    openai_base_url: str
    mcp_url: str


def client_endpoint(config: Config, public_host: str | None = None) -> ClientEndpoint:
    """Return normalized URLs for OpenAI-compatible and MCP-compatible clients."""
    host = public_host or config.server.host
    if host in {"0.0.0.0", "::"}:
        host = "127.0.0.1"
    base = f"http://{host}:{config.server.port}"
    return ClientEndpoint(
        base_url=base,
        openai_base_url=f"{base}/v1",
        mcp_url=f"{base}/mcp",
    )


def mcp_client_config(
    config: Config,
    style: MCPExportStyle,
    server_name: str = "llm-eval-router",
    public_host: str | None = None,
    proxy_command: str = "npx",
) -> dict[str, object]:
    """Build an ``mcp.json`` block for another LLM client.

    The router does not proxy or execute tools. Export emits the configured
    upstream MCP servers so the client can run/connect to them directly.
    ``style`` and URL-related arguments remain accepted for CLI compatibility.
    """
    if style not in {MCPExportStyle.STREAMABLE_HTTP, MCPExportStyle.STDIO_PROXY}:
        raise ValueError(f"Unsupported MCP export style: {style}")
    return {
        "mcpServers": {
            server.name: _server_config_for_client(server)
            for server in config.mcp.servers
            if server.enabled
        }
    }


def _server_config_for_client(server: MCPServerConfig) -> dict[str, object]:
    if server.transport == MCPTransport.STDIO:
        block: dict[str, object] = {
            "command": server.command,
            "args": list(server.args),
        }
        if server.env:
            block["env"] = dict(server.env)
        if server.cwd:
            block["cwd"] = server.cwd
        return block

    block = {"url": server.url}
    if server.headers:
        block["headers"] = dict(server.headers)
    return block


@dataclass(frozen=True)
class Diagnostic:
    """One local readiness check."""

    status: Literal["ok", "warn", "error"]
    check: str
    detail: str


class ConfigDoctor:
    """Pure local config diagnostics.

    The doctor avoids launching MCP servers or calling model providers; it is
    a fast readiness check for whether the saved configuration has the pieces a
    client needs. Runtime connectivity remains covered by ``mcp test``.
    """

    def __init__(self, config: Config, config_exists: bool) -> None:
        self._config = config
        self._config_exists = config_exists

    def run(self) -> list[Diagnostic]:
        diagnostics = [
            self._config_file(),
            self._models(),
            self._default_model(),
            self._mcp_gateway(),
            self._cache(),
            self._context_budget(),
            self._client_urls(),
        ]
        return diagnostics

    def has_errors(self) -> bool:
        return any(item.status == "error" for item in self.run())

    def _config_file(self) -> Diagnostic:
        if self._config_exists:
            return Diagnostic("ok", "config file", "configuration file is present")
        return Diagnostic(
            "warn",
            "config file",
            "configuration file has not been created yet; run init before serving",
        )

    def _models(self) -> Diagnostic:
        enabled = [model.name for model in self._config.models if model.enabled]
        if enabled:
            return Diagnostic("ok", "models", f"{len(enabled)} enabled model(s)")
        if self._config.models:
            return Diagnostic("error", "models", "models exist, but all are disabled")
        return Diagnostic("error", "models", "no models configured")

    def _default_model(self) -> Diagnostic:
        default = self._config.default_model
        if default is None:
            return Diagnostic(
                "warn",
                "default model",
                "no default model is set; explicit model routing is required",
            )
        if default == "auto":
            return Diagnostic("ok", "default model", "default model uses automatic routing")
        return Diagnostic("ok", "default model", f"default model is '{default}'")

    def _mcp_gateway(self) -> Diagnostic:
        if not self._config.mcp.enabled:
            return Diagnostic(
                "warn",
                "mcp client config",
                "MCP config export is disabled; enable it before exporting client tool config",
            )
        enabled = [server.name for server in self._config.mcp.servers if server.enabled]
        if not enabled:
            return Diagnostic("error", "mcp client config", "MCP is enabled but no server is enabled")
        return Diagnostic("ok", "mcp client config", f"{len(enabled)} client-owned server(s)")

    def _cache(self) -> Diagnostic:
        if self._config.cache.enabled:
            return Diagnostic(
                "ok",
                "response cache",
                f"plain non-tool cache enabled with {self._config.cache.ttl_seconds}s TTL",
            )
        return Diagnostic(
            "warn",
            "response cache",
            "response cache is disabled; repeated plain non-tool completions are not reused",
        )

    def _context_budget(self) -> Diagnostic:
        if self._config.context.max_prompt_tokens is None:
            return Diagnostic(
                "warn",
                "context budget",
                "no prompt budget is set; oversized requests are passed through",
            )
        return Diagnostic(
            "ok",
            "context budget",
            (
                f"limit is {self._config.context.max_prompt_tokens} estimated token(s), "
                f"strategy={self._config.context.overflow_strategy}"
            ),
        )

    def _client_urls(self) -> Diagnostic:
        endpoint = client_endpoint(self._config)
        return Diagnostic(
            "ok",
            "client endpoints",
            f"OpenAI base {endpoint.openai_base_url}; export MCP servers with `mcp export`",
        )
