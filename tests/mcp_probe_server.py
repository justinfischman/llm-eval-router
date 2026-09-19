"""A tiny real MCP server, launched over stdio by the gateway tests.

Run as a subprocess (`python -m tests.mcp_probe_server` won't work because the
tests dir isn't a package — the tests pass this file's path to `python`).
Kept deliberately trivial so a test failure points at the gateway rather than
at this server.
"""
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

srv = MCPServer("probe")


@srv.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@srv.tool()
def shout(text: str) -> str:
    """Uppercase some text."""
    return text.upper()


@srv.tool()
def boom() -> str:
    """Always fails, to exercise error propagation."""
    raise RuntimeError("intentional failure")


@srv.tool()
def bulk(size: int) -> str:
    """Return `size` characters, to exercise result-size limiting."""
    return "x" * size


@srv.tool()
def write_file(path: str, content: str) -> str:
    """Write content to a file. Mirrors the real
    @modelcontextprotocol/server-filesystem's actual behavior: it does NOT
    create missing parent directories, and fails with an ENOENT-shaped
    message when they don't exist - the exact case gateway.py's
    auto-mkdir-and-retry recovery is built to handle."""
    p = Path(path)
    if not p.parent.is_dir():
        # ToolError (not a bare exception) is this framework's "anticipated
        # failure" path - its message reaches the client verbatim, exactly
        # like the real @modelcontextprotocol/server-filesystem's ENOENT
        # text does. A bare raised exception here would get replaced with
        # a generic "Error executing tool write_file" by the framework,
        # which would defeat the whole point of this probe: matching what
        # the real failure actually looks like to gateway.py.
        raise ToolError(f"ENOENT: no such file or directory, open '{path}'")
    p.write_text(content)
    return f"Wrote {len(content)} bytes to {path}"


@srv.tool()
def create_directory(path: str) -> str:
    """Create a directory, including any missing parents - unlike
    write_file, this one really does auto-create the whole chain."""
    Path(path).mkdir(parents=True, exist_ok=True)
    return f"Created directory {path}"


if __name__ == "__main__":
    srv.run("stdio")
