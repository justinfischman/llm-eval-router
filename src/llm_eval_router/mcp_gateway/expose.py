"""Re-expose the aggregated tool set as a single MCP server.

Point any MCP host (Claude Desktop, ollmcp, another llm-eval-router) at
``/mcp`` and it sees every upstream tool under its namespaced name, without
having to know about the individual servers or hold their credentials.

The SDK's high-level ``MCPServer`` derives each tool's schema from a Python
function signature, which a proxy cannot do — the schemas come from upstream
at runtime. So this uses the lowlevel ``Server`` with explicit
``on_list_tools`` / ``on_call_tool`` callbacks, which pass arbitrary schemas
through untouched.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import mcp_types as types
from mcp.server.lowlevel import Server

from llm_eval_router.mcp_gateway.gateway import MCPGateway
from llm_eval_router.mcp_gateway.policy import ToolPolicy

logger = logging.getLogger(__name__)

SERVER_NAME = "llm-eval-router"
SERVER_INSTRUCTIONS = (
    "Aggregated MCP gateway. Every tool is namespaced 'server__tool' after the "
    "upstream server it comes from."
)


def build_aggregate_server(
    gateway: MCPGateway,
    policy: Optional[ToolPolicy] = None,
    version: str = "0.1.0",
) -> Server:
    """Build a lowlevel MCP ``Server`` that proxies to ``gateway``.

    A fresh instance must be built per FastAPI app: the SDK's
    ``StreamableHTTPSessionManager.run()`` may only be entered once per
    instance, so sharing one across apps (as tests create) would raise.

    ``policy`` optionally restricts what the endpoint advertises and accepts,
    letting ``/mcp`` be narrower than what the router itself can call.
    """

    async def on_list_tools(
        _context: Any, _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        tools: list[types.Tool] = []
        for gateway_tool in gateway.tools():
            if policy is not None and not policy.permits(gateway_tool.qualified_name):
                continue
            upstream = gateway_tool.tool
            # Advertise under the wire name so the round trip is symmetric with
            # what an LLM would be given, and prefix the description with the
            # origin server for disambiguation.
            tools.append(
                types.Tool(
                    name=gateway_tool.wire_name,
                    title=upstream.title,
                    description=f"[{gateway_tool.server}] {gateway_tool.description}".strip(),
                    input_schema=upstream.input_schema
                    or {"type": "object", "properties": {}},
                    output_schema=upstream.output_schema,
                    annotations=upstream.annotations,
                )
            )
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(
        _context: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        gateway_tool = gateway.get(params.name)
        qualified = gateway_tool.qualified_name if gateway_tool else params.name

        if policy is not None and not policy.permits(qualified):
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"Tool '{qualified}' is not exposed by this gateway.",
                    )
                ],
                is_error=True,
            )

        result = await gateway.call_tool(params.name, dict(params.arguments or {}))
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=result.text)],
            structured_content=result.structured
            if isinstance(result.structured, dict)
            else None,
            is_error=result.is_error,
        )

    return Server(
        SERVER_NAME,
        version=version,
        instructions=SERVER_INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )
