"""A tiny real MCP server, launched over stdio by the gateway tests.

Run as a subprocess (`python -m tests.mcp_probe_server` won't work because the
tests dir isn't a package — the tests pass this file's path to `python`).
Kept deliberately trivial so a test failure points at the gateway rather than
at this server.
"""
from mcp.server.mcpserver import MCPServer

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


if __name__ == "__main__":
    srv.run("stdio")
