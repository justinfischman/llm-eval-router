"""Build an MCP SDK transport from an :class:`MCPServerConfig`.

Isolated from the gateway so the "how do I reach this server" decision is
testable on its own, and so adding a transport later touches one file.
Secret pointers in ``env``/``headers`` are resolved here, at connect time,
and never cached.

``mcp.Client`` accepts either ``StdioServerParameters`` (it launches the
subprocess itself) or any object satisfying the SDK's ``Transport`` protocol —
an async context manager yielding a read/write stream pair. The SDK's
``streamable_http_client`` / ``sse_client`` context managers satisfy that
protocol directly, so they are what the HTTP/SSE branches return.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Union

import httpx2
from mcp import StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from llm_eval_router.config import MCPServerConfig, MCPTransport
from llm_eval_router.security import CMD_PREFIX, ENV_PREFIX, resolve_mapping, resolve_secret

# What `mcp.Client(...)` accepts as its first positional argument. The SDK's
# `Transport` is a structural Protocol, so `Any` is the honest annotation for
# the context managers returned below.
Transport = Union[StdioServerParameters, Any]

# The SDK's own default read timeout for long-lived streams.
_SSE_READ_TIMEOUT = 300.0


def build_transport(server: MCPServerConfig) -> Transport:
    """Translate config into a connectable SDK transport.

    Raises ``RuntimeError`` if a declared secret pointer cannot be resolved —
    better to fail with "keychain lookup failed" than to connect with an
    empty credential and get an opaque 401 back.
    """
    if server.transport == MCPTransport.STDIO:
        if not server.command:  # pragma: no cover - guarded by config validation
            raise RuntimeError(f"MCP server '{server.name}' has no command to launch.")
        env = resolve_mapping(server.env, context=f"MCP server '{server.name}' env")
        # Arguments can carry secret pointers too — e.g. an `mcp-remote` shim
        # takes its bearer token as `--header`. The subprocess is launched
        # without a shell, so a pointer left unresolved here would be sent
        # verbatim as the credential.
        args = [
            resolve_secret(arg, context=f"MCP server '{server.name}' argument")
            if arg.startswith((ENV_PREFIX, CMD_PREFIX))
            else arg
            for arg in server.args
        ]
        # Inherit the parent environment so PATH (and therefore npx/uvx)
        # resolves, then layer the server's own vars on top. HOME defaults to
        # this process's actual home directory (same fallback as `cwd`
        # below) so a server never inherits a stray/incorrect HOME either -
        # still overridable per-server via `env`.
        home = str(Path.home())
        env_with_defaults = {**os.environ, "HOME": home, **env}

        # A server with no explicit `cwd` used to inherit whatever ambient
        # working directory *this router process* happened to have at
        # launch (e.g. `/` under a service manager, or another user's home
        # if started in an unexpected context) - invisible until a
        # file-dependent tool silently read/wrote in the wrong place.
        # Defaulting to this process's real home directory means a stdio
        # server always gets an explicit, sane cwd unless one is set.
        cwd = server.cwd if server.cwd is not None else home

        return StdioServerParameters(
            command=server.command,
            args=args,
            env=env_with_defaults,
            cwd=cwd,
        )

    if not server.url:  # pragma: no cover - guarded by config validation
        raise RuntimeError(f"MCP server '{server.name}' has no url to connect to.")

    headers = resolve_mapping(
        server.headers, context=f"MCP server '{server.name}' header"
    )

    if server.transport == MCPTransport.SSE:
        return sse_client(
            url=server.url,
            headers=headers or None,
            timeout=server.timeout,
            sse_read_timeout=_SSE_READ_TIMEOUT,
        )

    # On streamable-http, headers are carried by the httpx client rather than
    # the transport, so the client is built here with the resolved values.
    http_client = create_mcp_http_client(
        headers=headers or None,
        timeout=httpx2.Timeout(server.timeout, read=_SSE_READ_TIMEOUT),
    )
    return streamable_http_client(url=server.url, http_client=http_client)


def describe_transport(server: MCPServerConfig) -> str:
    """One-line, secret-free description for CLI output."""
    if server.transport == MCPTransport.STDIO:
        argv = " ".join([server.command or "?", *server.args])
        return argv if len(argv) <= 70 else argv[:67] + "..."
    return server.url or "?"
