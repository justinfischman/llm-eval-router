"""The recursive task orchestrator.

Exposed as its own MCP server (see `server.py`) rather than wired into the
main router process, so every model reaches it through the identical
tool-calling path used for every other MCP tool - including recursively,
when a specialist calls back into it after a failed step. See
`engine.orchestrate` for the actual decompose/dispatch/validate loop.
"""
