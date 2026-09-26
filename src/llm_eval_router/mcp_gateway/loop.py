"""Server-side tool-execution loop.

The router executes tool calls itself rather than handing them back to the
caller, so an ordinary OpenAI client (Cline, curl, an eval harness) gets one
finished answer without having to speak MCP at all.

Flow per round:

1. Send the conversation plus the policy-filtered tool schemas.
2. If the reply has no ``tool_calls``, we're done.
3. Otherwise execute every requested call **concurrently**, append one
   ``role: "tool"`` message per call, and go round again.
4. At ``policy.max_iterations``, stop offering tools and ask the model to
   answer from the results already gathered.

Oversized results are compressed by the model whose ``purpose`` is
``summarize`` (falling back to truncation) so one large file read can't blow
a small local model's context window.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from llm_eval_router import llm_client
from llm_eval_router.config import Config, Purpose
from llm_eval_router.mcp_gateway.gateway import MCPGateway, ToolResult
from llm_eval_router.mcp_gateway.policy import ToolPolicy

logger = logging.getLogger(__name__)

# Prompt used when compressing an oversized tool result.
_SUMMARIZE_SYSTEM = (
    "You compress tool output. Preserve every concrete fact, identifier, "
    "path, number and error message that a developer would need. Drop "
    "repetition and formatting noise. Output only the compressed content."
)

_FINALIZE_AFTER_TOOL_CAP = (
    "The tool-call iteration limit has been reached. Do not call more tools. "
    "Answer the user's request now using only the conversation and tool "
    "results already available. If the gathered evidence is insufficient, "
    "say exactly what is missing."
)


@dataclass
class ToolCallRecord:
    """One executed tool call, for observability."""

    qualified_name: str
    arguments: Dict[str, Any]
    is_error: bool
    result_chars: int
    summarized: bool = False


@dataclass
class ToolLoopOutcome:
    """Final response plus what happened along the way."""

    response: Any
    model_name: str
    messages: List[dict]
    calls: List[ToolCallRecord] = field(default_factory=list)
    iterations: int = 0
    hit_iteration_cap: bool = False


def _extract_tool_calls(response: Any) -> List[Any]:
    """Pull tool calls off a litellm response, tolerating shape differences."""
    try:
        message = response.choices[0].message
    except (AttributeError, IndexError, TypeError):
        return []
    calls = getattr(message, "tool_calls", None)
    return list(calls) if calls else []


def _message_to_dict(message: Any) -> dict:
    """Normalise an assistant message into a plain dict for the next round."""
    if isinstance(message, dict):
        return message
    for method in ("model_dump", "dict"):
        if hasattr(message, method):
            try:
                return getattr(message, method)()
            except Exception:  # noqa: BLE001 - fall through to manual build
                pass
    built: dict = {
        "role": getattr(message, "role", "assistant"),
        "content": getattr(message, "content", None),
    }
    calls = getattr(message, "tool_calls", None)
    if calls:
        built["tool_calls"] = [
            {
                "id": getattr(c, "id", None),
                "type": "function",
                "function": {
                    "name": getattr(getattr(c, "function", None), "name", None),
                    "arguments": getattr(
                        getattr(c, "function", None), "arguments", "{}"
                    ),
                },
            }
            for c in calls
        ]
    return built


def _parse_arguments(raw: Any) -> Dict[str, Any]:
    """Tool-call arguments arrive as a JSON string; be forgiving about it."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("Could not parse tool arguments as JSON: %r", raw)
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def _compress(text: str, config: Config, limit: int) -> Tuple[str, bool]:
    """Shrink an oversized tool result. Returns ``(text, was_summarized)``.

    Uses the ``summarize``-purpose model if one is configured; otherwise
    truncates with an explicit marker so the model knows output was cut.
    """
    if len(text) <= limit:
        return text, False

    summarizer = config.get_model_by_purpose(Purpose.SUMMARIZE)
    if summarizer is not None:
        try:
            response, _ = await llm_client.complete(
                [
                    {"role": "system", "content": _SUMMARIZE_SYSTEM},
                    {
                        "role": "user",
                        "content": f"Compress this tool output:\n\n{text[: limit * 4]}",
                    },
                ],
                summarizer.name,
                config,
            )
            summary = response.choices[0].message.content or ""
            if summary.strip():
                return (
                    f"[compressed from {len(text)} chars by "
                    f"'{summarizer.name}']\n{summary}",
                    True,
                )
        except Exception as exc:  # noqa: BLE001 - truncation is a fine fallback
            logger.warning("Tool-output summarization failed (%s); truncating.", exc)

    kept = text[:limit]
    return (
        f"{kept}\n\n[truncated: {len(text) - limit} of {len(text)} chars omitted]",
        False,
    )


class ToolLoop:
    """Drives model -> tool -> model rounds until the model stops calling tools."""

    def __init__(self, gateway: MCPGateway, config: Config) -> None:
        self._gateway = gateway
        self._config = config

    async def run(
        self,
        messages: List[dict],
        model_name: str,
        policy: ToolPolicy,
        extra_tools: Optional[List[dict]] = None,
        **completion_kwargs: Any,
    ) -> ToolLoopOutcome:
        """Execute the loop and return the final assistant response.

        ``extra_tools`` are tool definitions the caller supplied itself. They
        are advertised to the model alongside the MCP tools, but a call to one
        of them ends the loop and is returned to the caller to execute —
        the router only owns tools it can actually invoke.
        """
        working: List[dict] = list(messages)
        mcp_schemas = self._gateway.openai_schemas(policy)
        caller_tools = list(extra_tools or [])
        all_tools = mcp_schemas + caller_tools

        if not all_tools:
            response, served_by = await llm_client.complete(
                working, model_name, self._config, **completion_kwargs
            )
            return ToolLoopOutcome(
                response=response, model_name=served_by, messages=working
            )

        caller_tool_names = {
            t.get("function", {}).get("name")
            for t in caller_tools
            if isinstance(t, dict)
        }

        records: List[ToolCallRecord] = []
        served_by = model_name
        response: Any = None

        for iteration in range(1, policy.max_iterations + 1):
            response, served_by = await llm_client.complete(
                working,
                model_name,
                self._config,
                tools=all_tools,
                **completion_kwargs,
            )

            tool_calls = _extract_tool_calls(response)
            if not tool_calls:
                return ToolLoopOutcome(
                    response=response,
                    model_name=served_by,
                    messages=working,
                    calls=records,
                    iterations=iteration,
                )

            # A call to a caller-owned tool is passed straight back — we have
            # no way to execute it, and silently dropping it would hang the
            # conversation.
            requested = {
                getattr(getattr(c, "function", None), "name", None) for c in tool_calls
            }
            if requested & caller_tool_names:
                return ToolLoopOutcome(
                    response=response,
                    model_name=served_by,
                    messages=working,
                    calls=records,
                    iterations=iteration,
                )

            working.append(_message_to_dict(response.choices[0].message))
            logger.info(
                "Tool loop iteration %d/%d for '%s': %d call(s) requested.",
                iteration,
                policy.max_iterations,
                model_name,
                len(tool_calls),
            )
            round_records = await self._execute_round(tool_calls, policy, working)
            records.extend(round_records)
            # This is the record that used to be computed and then thrown
            # away: no ToolCallRecord ever reached a log line, so a model
            # calling a tool that errored or hung was indistinguishable from
            # any other kind of failure once you were only looking at logs.
            for record in round_records:
                logger.info(
                    "Tool loop call result: '%s' error=%s result_chars=%d summarized=%s",
                    record.qualified_name,
                    record.is_error,
                    record.result_chars,
                    record.summarized,
                )

        # Iteration cap reached: stop offering tools and force one final
        # synthesis turn. Returning the last response as-is usually means
        # returning only another hidden tool_call, which leaves clients with
        # an empty answer.
        logger.warning(
            "Tool loop for '%s' hit its %d-iteration cap.",
            model_name,
            policy.max_iterations,
        )
        working.append({"role": "user", "content": _FINALIZE_AFTER_TOOL_CAP})
        response, served_by = await llm_client.complete(
            working,
            model_name,
            self._config,
            **completion_kwargs,
        )
        return ToolLoopOutcome(
            response=response,
            model_name=served_by,
            messages=working,
            calls=records,
            iterations=policy.max_iterations,
            hit_iteration_cap=True,
        )

    async def _execute_round(
        self,
        tool_calls: List[Any],
        policy: ToolPolicy,
        working: List[dict],
    ) -> List[ToolCallRecord]:
        """Run one round of tool calls concurrently and append their results.

        Results are appended in the original call order regardless of which
        finished first — the tool messages must line up with the assistant's
        ``tool_calls`` array.
        """
        results = await asyncio.gather(
            *(self._execute_one(call, policy) for call in tool_calls)
        )

        records: List[ToolCallRecord] = []
        for call, (result, record) in zip(tool_calls, results):
            working.append(
                {
                    "role": "tool",
                    "tool_call_id": getattr(call, "id", None),
                    "name": getattr(getattr(call, "function", None), "name", None),
                    "content": result.text,
                }
            )
            records.append(record)
        return records

    async def _execute_one(
        self, call: Any, policy: ToolPolicy
    ) -> Tuple[ToolResult, ToolCallRecord]:
        """Policy-check, invoke, and size-limit a single tool call."""
        function = getattr(call, "function", None)
        wire_name = getattr(function, "name", None) or ""
        arguments = _parse_arguments(getattr(function, "arguments", None))

        gateway_tool = self._gateway.get(wire_name)
        qualified = gateway_tool.qualified_name if gateway_tool else wire_name

        # Re-check permission at call time. The schemas were already filtered,
        # but a model can hallucinate a name it was never offered.
        if not policy.permits(qualified):
            result = ToolResult(
                qualified_name=qualified,
                text=(
                    f"Tool '{qualified}' is not permitted for model "
                    f"'{policy.model_name}'."
                ),
                is_error=True,
            )
            return result, ToolCallRecord(
                qualified_name=qualified,
                arguments=arguments,
                is_error=True,
                result_chars=len(result.text),
            )

        result = await self._gateway.call_tool(wire_name, arguments)

        text, summarized = await _compress(
            result.text, self._config, self._config.mcp.max_tool_result_chars
        )
        result.text = text

        return result, ToolCallRecord(
            qualified_name=qualified,
            arguments=arguments,
            is_error=result.is_error,
            result_chars=len(text),
            summarized=summarized,
        )
