"""MCP gateway: connect to many MCP servers, aggregate their tools, and both
execute them server-side and re-expose them as one MCP server.

The package is named ``mcp_gateway`` rather than ``mcp`` deliberately — the
project uses absolute imports throughout, and a local package named ``mcp``
would shadow the upstream SDK.
"""
from llm_eval_router.mcp_gateway.expose import build_aggregate_server
from llm_eval_router.mcp_gateway.gateway import (
    GatewayTool,
    MCPGateway,
    ServerStatus,
    ToolResult,
)
from llm_eval_router.mcp_gateway.importer import (
    ImportedServer,
    default_source,
    parse_mcp_json,
)
from llm_eval_router.mcp_gateway.loop import ToolLoop, ToolLoopOutcome
from llm_eval_router.mcp_gateway.policy import ToolPolicy, resolve_policy
from llm_eval_router.mcp_gateway.transports import build_transport, describe_transport

__all__ = [
    "GatewayTool",
    "ImportedServer",
    "MCPGateway",
    "ServerStatus",
    "ToolLoop",
    "ToolLoopOutcome",
    "ToolPolicy",
    "ToolResult",
    "build_aggregate_server",
    "build_transport",
    "default_source",
    "describe_transport",
    "parse_mcp_json",
    "resolve_policy",
]
