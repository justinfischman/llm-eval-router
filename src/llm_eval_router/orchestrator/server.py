"""Stand-alone MCP stdio server exposing the orchestrator as an ordinary tool.

Run with: ``python -m llm_eval_router.orchestrator.server``

Registered in config.yaml like any other MCP server (see the wiring notes
in the project's docs), which is what makes it reachable through the exact
same tool-calling path every other tool uses - including recursively, when
a specialist calls back into it after a failed step. No changes to
``gateway.py``, ``loop.py`` or ``policy.py`` were needed to add this; it's a
plain new server entry plus a per-model tool-policy grant.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from llm_eval_router.orchestrator.engine import orchestrate

logger = logging.getLogger(__name__)

_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "goal": {"type": "string", "description": "The goal to decompose and work toward."},
        "root_task_id": {
            "type": "string",
            "description": (
                "Omit to start a new top-level task. When escalating recursively "
                "after a failed step, pass the root_task_id you were given so the "
                "whole attempt lands in one trace instead of starting a new tree."
            ),
        },
        "parent_task_id": {"type": "string"},
        "depth": {"type": "integer", "default": 0},
    },
    "required": ["goal"],
}


async def on_list_tools(
    _context: Any, _params: "types.PaginatedRequestParams | None"
) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            types.Tool(
                name="orchestrate",
                description=(
                    "Decompose a goal, dispatch it to the right specialist model, "
                    "validate the result, and retry or escalate as needed. Callable "
                    "recursively - a specialist that hits a problem it can't solve "
                    "should call this again, passing the failure as the new goal and "
                    "the same root_task_id, to get a corrected plan rather than "
                    "giving up."
                ),
                input_schema=_INPUT_SCHEMA,
            )
        ]
    )


async def on_call_tool(_context: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
    if params.name != "orchestrate":
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Unknown tool '{params.name}'.")],
            is_error=True,
        )
    args = dict(params.arguments or {})
    if "goal" not in args:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="Missing required argument 'goal'.")],
            is_error=True,
        )
    try:
        result = await orchestrate(
            args["goal"],
            root_task_id=args.get("root_task_id"),
            parent_task_id=args.get("parent_task_id"),
            depth=args.get("depth", 0),
        )
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller, not swallowed
        logger.exception("orchestrate() failed")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Orchestration failed: {exc}")],
            is_error=True,
        )
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(result))],
        structured_content=result if isinstance(result, dict) else None,
        is_error=result.get("status") == "failed",
    )


def build_server() -> Server:
    return Server(
        "orchestrator",
        version="0.1.0",
        instructions=(
            "Recursive task orchestrator: decompose a goal, dispatch to a "
            "specialist model, validate deterministically, retry or escalate. "
            "Call 'orchestrate' recursively to re-enter with a corrected plan."
        ),
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def main() -> None:
    from llm_eval_router.logging_config import configure_logging

    configure_logging()
    server = build_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
