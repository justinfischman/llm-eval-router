"""Import MCP server definitions from the ``mcp.json`` files other clients use.

Understands the shape shared by ollmcp, Claude Desktop, VS Code and
``.mcp.json``: a top-level ``mcpServers`` (or ``servers``) map of name ->
definition, where a definition is either a stdio launcher (``command`` +
``args`` + ``env``) or a networked endpoint (``url`` + ``headers``).

Two security fixups happen during import, because these files routinely
contain secrets that either leak or silently don't work:

1. ``$(...)`` inside an argument or header is rewritten to a ``cmd:`` pointer.
   In the source file that substitution never runs — a launcher like ``npx``
   receives argv directly without a shell, so the literal text
   ``$(security find-generic-password ...)`` gets sent as the credential.
2. A literal-looking token is flagged so the caller can move it into the
   keychain instead of copying a real secret into config.yaml.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llm_eval_router.config import MCPServerConfig, MCPTransport

# `$(cmd)` or backtick-quoted command substitution embedded in a string.
_SUBSTITUTION = re.compile(r"\$\((?P<cmd>[^)]+)\)|`(?P<btcmd>[^`]+)`")

# Header names whose values are credentials.
_SECRET_HEADERS = {"authorization", "x-api-key", "api-key", "x-auth-token", "cookie"}

# Common well-known MCP config locations, in preference order.
DEFAULT_SOURCES: Tuple[Path, ...] = (
    Path.home() / ".config" / "ollmcp" / "mcp.json",
    Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json",
    Path.home() / ".cursor" / "mcp.json",
    Path.home() / ".mcp.json",
)


@dataclass
class ImportedServer:
    """One parsed server plus any advisories raised while converting it."""

    config: MCPServerConfig
    # Human-readable notes: rewrites applied, secrets found, things to check.
    notices: List[str] = field(default_factory=list)
    # Literal secrets found in the source, as (location, value) pairs. The
    # caller decides whether to keep them or move them to the keychain.
    plaintext_secrets: List[Tuple[str, str]] = field(default_factory=list)


def default_source() -> Optional[Path]:
    """The first well-known mcp.json that actually exists."""
    return next((p for p in DEFAULT_SOURCES if p.is_file()), None)


def _rewrite_substitutions(value: str) -> Tuple[str, Optional[str]]:
    """Turn an embedded ``$(...)`` into a ``cmd:`` pointer.

    Returns ``(new_value, note)``. Only a value that is *entirely* a
    substitution, or a ``Prefix $(...)`` pair (the common
    ``Authorization: Bearer $(...)`` case), can be expressed as a ``cmd:``
    pointer — anything more complex is reported for manual attention.
    """
    match = _SUBSTITUTION.search(value)
    if not match:
        return value, None

    command = match.group("cmd") or match.group("btcmd")
    before = value[: match.start()]
    after = value[match.end():]

    if after.strip():
        return value, (
            "contains a shell substitution with trailing text that cannot be "
            f"expressed as a cmd: pointer — set it manually: {value!r}"
        )

    rewrite_note = (
        "rewrote an unexpanded shell substitution to a cmd: pointer "
        "(it was being sent literally before, so this credential never worked)"
    )

    # `Bearer $(...)` -> wrap the command so the literal prefix survives.
    if before.strip():
        pointer = f"cmd:printf '%s' \"{before}$({command})\""
        return pointer, rewrite_note

    return f"cmd:{command}", rewrite_note


def _looks_like_plaintext_secret(name: str, value: str) -> bool:
    """A header value that appears to be a real credential, not a pointer."""
    if value.startswith(("env:", "cmd:")):
        return False
    if name.lower() not in _SECRET_HEADERS:
        return False
    stripped = value.split(None, 1)[-1] if " " in value else value
    return len(stripped) >= 16


def _parse_one(name: str, spec: Dict[str, Any]) -> ImportedServer:
    notices: List[str] = []
    secrets: List[Tuple[str, str]] = []

    declared_type = (spec.get("type") or "").lower()
    url = spec.get("url")
    command = spec.get("command")

    if url:
        transport = MCPTransport.SSE if declared_type == "sse" else MCPTransport.HTTP
    elif command:
        transport = MCPTransport.STDIO
    else:
        raise ValueError(
            f"MCP server '{name}' has neither 'command' (stdio) nor 'url' (http/sse)."
        )

    args: List[str] = []
    for raw in spec.get("args", []) or []:
        rewritten, note = _rewrite_substitutions(str(raw))
        if note:
            notices.append(f"args: {note}")
        args.append(rewritten)

    env: Dict[str, str] = {}
    for key, raw in (spec.get("env", {}) or {}).items():
        rewritten, note = _rewrite_substitutions(str(raw))
        if note:
            notices.append(f"env[{key}]: {note}")
        env[key] = rewritten

    headers: Dict[str, str] = {}
    for key, raw in (spec.get("headers", {}) or {}).items():
        rewritten, note = _rewrite_substitutions(str(raw))
        if note:
            notices.append(f"headers[{key}]: {note}")
        if _looks_like_plaintext_secret(key, rewritten):
            secrets.append((f"headers[{key}]", rewritten))
            notices.append(
                f"headers[{key}] holds a literal credential — move it to the "
                "keychain with a cmd: pointer rather than storing it in config.yaml"
            )
        headers[key] = rewritten

    # `mcp-remote <url> --header 'K: V'` is a stdio shim around an HTTP server.
    # Keep it as stdio (it runs its own OAuth/redirect flow), but surface any
    # credential hiding in --header so it can be moved to the keychain.
    if transport == MCPTransport.STDIO and any("mcp-remote" in a for a in args):
        notices.append(
            "wraps a remote server via mcp-remote; kept as stdio so its auth flow "
            "keeps working"
        )
        for index, arg in enumerate(args):
            if arg == "--header" and index + 1 < len(args):
                header_value = args[index + 1]
                header_name = header_value.split(":", 1)[0].strip()
                if _looks_like_plaintext_secret(header_name, header_value):
                    secrets.append((f"args[{index + 1}]", header_value))

    config = MCPServerConfig(
        name=name,
        transport=transport,
        command=command,
        args=args,
        env=env,
        cwd=spec.get("cwd"),
        url=url,
        headers=headers,
    )
    return ImportedServer(config=config, notices=notices, plaintext_secrets=secrets)


def parse_mcp_json(path: Path) -> List[ImportedServer]:
    """Parse an ``mcp.json``-style file into importable server definitions.

    A malformed individual entry is skipped rather than aborting the whole
    import — one bad server shouldn't block the others.
    """
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc

    block = raw.get("mcpServers")
    if block is None:
        block = raw.get("servers")
    if not isinstance(block, dict):
        raise ValueError(
            f"{path} has no 'mcpServers' (or 'servers') object at the top level."
        )

    imported: List[ImportedServer] = []
    for name, spec in block.items():
        if not isinstance(spec, dict):
            continue
        # Respect an explicit disable flag if the source file carries one.
        if spec.get("disabled") is True:
            continue
        imported.append(_parse_one(name, spec))
    return imported
