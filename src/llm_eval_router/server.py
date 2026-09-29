"""OpenAI-compatible HTTP server that fronts multiple LLM providers.

Every request and response uses the same OpenAI-style chat-completions
shape regardless of which underlying provider actually served it — litellm
normalizes provider responses, and we normalize our own response model on
top of that so callers only ever deal with one format. Which model handles
a given prompt is picked dynamically by `llm_eval_router.router.select_model`,
unless the caller pins one explicitly via the `model` field.

Tool/function calling (used by agentic clients like Cline, Continue, etc.)
is passed through end-to-end: `tools`/`tool_choice` on the request reach
the underlying model via litellm, and any `tool_calls` the model emits are
carried back out in the response — both for a single completion and for
each streamed chunk.

MCP servers are intentionally not launched by this HTTP server. Tool
definitions supplied by an OpenAI-compatible client are passed through to the
chosen model, and emitted tool calls are returned to that client to execute.
"""
from __future__ import annotations

import contextlib
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

import litellm
from litellm.exceptions import APIConnectionError, MidStreamFallbackError

from llm_eval_router import llm_client
from llm_eval_router.config import Config, ModelConfig, ToolMode, load_config
from llm_eval_router.context_budget import (
    ContextBudgetExceededError,
    budget_messages,
    estimate_text_tokens,
)
from llm_eval_router.logging_config import structured_event
from llm_eval_router.model_state import ModelStateStore
from llm_eval_router.request_context import bind as bind_request_id
from llm_eval_router.response_cache import ResponseCache, cache_key
from llm_eval_router.usage_logger import TokenUsageLogger
from limits import RateLimitItemPerMinute
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from llm_eval_router.router import select_model

logger = logging.getLogger(__name__)

# Reserved model name a client can select to mean "let semantic routing
# decide" instead of pinning a specific configured model. Needed because
# most OpenAI-compatible clients (Cline included) always send a concrete
# `model` string once the user picks one from a dropdown — there's no way
# for them to send "no model" through their UI.
AUTO_MODEL_NAME = "auto"

# Cline (and similar agentic clients) append an <environment_details> block
# — open files, terminal state, file listings — to virtually every user
# turn, and relay tool results back as plain `user`-role messages with no
# distinguishing role tag. So "the most recent user message" is almost
# never just plain human-typed text; it's that plus (or entirely) injected
# noise. This marks where the injected block starts, so we can strip it off
# and route on whatever the human actually typed this turn, if anything.
_ENV_DETAILS_MARKER = re.compile(r"<environment_details>", re.IGNORECASE)


def _strip_agent_noise(text: str) -> str:
    """Drop everything from an injected <environment_details> block onward.
    A no-op for plain clients that never send one."""
    if not text:
        return ""
    return _ENV_DETAILS_MARKER.split(text)[0].strip()


def _message_text(message: "ChatMessage") -> str:
    """Return text from either classic string content or OpenAI content parts."""
    if isinstance(message.content, str):
        return message.content
    if message.content is None:
        return ""
    parts: List[str] = []
    for part in message.content:
        text = part.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


def _routing_text(messages: List["ChatMessage"]) -> str:
    """Find the most recent turn that actually reflects a human instruction,
    walking backward from the latest message, so a genuinely new ask
    mid-conversation is picked up on its own turn rather than sticking to
    whatever was routed at the start.

    A turn only counts once its Cline-injected noise is stripped and at
    least a few words of real text are left — a bare tool-result relay
    strips down to little or nothing and is skipped. This is a heuristic,
    not a guarantee: an unusually short but genuine follow-up ("use bash
    not zsh") could be skipped in favor of the original task. If nothing
    in the whole conversation clears that bar, falls back to the first
    user turn — the one message that's essentially always genuine.
    """
    user_msgs = [m for m in messages if m.role == "user" and _message_text(m)]
    if not user_msgs:
        return ""
    for m in reversed(user_msgs):
        stripped = _strip_agent_noise(_message_text(m))
        if len(stripped.split()) >= 4:
            return stripped
    first_text = _message_text(user_msgs[0])
    return _strip_agent_noise(first_text) or first_text


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool", "function"]
    content: Optional[str | List[Dict[str, object]]] = None
    # Present on an assistant message that is itself calling one or more tools.
    tool_calls: Optional[List[Dict[str, object]]] = None
    # Present on a "tool" role message: which tool_call this result answers.
    tool_call_id: Optional[str] = None
    # Legacy function-calling name field, still sent by some clients.
    name: Optional[str] = None

    def as_litellm_message(self) -> Dict[str, object]:
        """Dump the message shape accepted by litellm/provider adapters."""
        dumped = self.model_dump(exclude_none=True)
        if dumped["role"] == "developer":
            dumped["role"] = "system"
        return dumped


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = Field(
        default=None,
        description="Optional. Omit to let semantic routing pick a model; set to a configured model name to force it.",
    )
    messages: List[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    tools: Optional[List[Dict[str, object]]] = Field(
        default=None,
        description="OpenAI-style tool/function definitions, forwarded to the underlying model as-is.",
    )
    tool_choice: Optional[Any] = Field(
        default=None,
        description="'none' | 'auto' | 'required' | {'type': 'function', 'function': {'name': ...}} — forwarded as-is.",
    )


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    routed_model: str = Field(description="The configured model name that actually served this request.")
    choices: List[ChatCompletionChoice]
    usage: Usage


def _usage_int(usage: object | None, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        value = usage.get(key, 0)
    else:
        value = getattr(usage, key, 0)
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return max(0, int(value))
    return 0


def _usage_has_tokens(usage: object | None) -> bool:
    return any(
        _usage_int(usage, key) > 0
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    )


def _usage_from_response(
    provider_usage: object | None,
    *,
    prompt_tokens_estimate: int,
    completion_text: str,
) -> tuple[Usage, str]:
    prompt_tokens = _usage_int(provider_usage, "prompt_tokens")
    completion_tokens = _usage_int(provider_usage, "completion_tokens")
    total_tokens = _usage_int(provider_usage, "total_tokens")
    source = "provider" if _usage_has_tokens(provider_usage) else "estimate"

    if prompt_tokens <= 0:
        prompt_tokens = prompt_tokens_estimate
    if completion_tokens <= 0:
        completion_tokens = estimate_text_tokens(completion_text)
    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens

    return (
        Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        source,
    )


def _completion_usage_text(message: "ChatMessage") -> str:
    content = message.content if isinstance(message.content, str) else ""
    tool_calls = message.tool_calls or []
    if not tool_calls:
        return content
    return content + json.dumps(tool_calls, default=str, separators=(",", ":"))


def _record_server_usage(
    cfg: Config,
    *,
    routed_model: str,
    usage: Usage,
    source: str,
    stream: bool,
) -> None:
    TokenUsageLogger().record_usage(
        model=routed_model,
        usage=usage.model_dump(),
        metadata={"source": source, "stream": stream},
    )
    ModelStateStore(cfg).record_usage(
        routed_model,
        usage.total_tokens,
        usage.prompt_tokens,
        usage.completion_tokens,
    )


def _serialize_tool_calls(tool_calls: Any) -> Optional[List[dict]]:
    """Normalize litellm's tool_call objects into plain OpenAI-shape dicts.

    Used for a completed (non-streaming) message. Returns None if there
    are no tool calls, so callers can pass it straight through without an
    extra truthiness check.
    """
    if not tool_calls:
        return None
    serialized = []
    for tc in tool_calls:
        fn = getattr(tc, "function", None)
        serialized.append(
            {
                "id": getattr(tc, "id", None),
                "type": getattr(tc, "type", "function"),
                "function": {
                    "name": getattr(fn, "name", None) if fn else None,
                    "arguments": getattr(fn, "arguments", None) if fn else None,
                },
            }
        )
    return serialized


def _serialize_tool_call_deltas(tool_call_deltas: Any) -> List[dict]:
    """Normalize a streamed chunk's incremental tool_calls into OpenAI shape.

    Each entry is index-addressed (per the OpenAI streaming spec) so the
    client can accumulate partial `function.arguments` strings across
    multiple chunks for the same tool call.
    """
    serialized = []
    for tc in tool_call_deltas:
        entry: dict = {"index": getattr(tc, "index", 0)}
        if getattr(tc, "id", None):
            entry["id"] = tc.id
        if getattr(tc, "type", None):
            entry["type"] = tc.type
        fn = getattr(tc, "function", None)
        if fn is not None:
            fn_entry = {}
            if getattr(fn, "name", None):
                fn_entry["name"] = fn.name
            if getattr(fn, "arguments", None) is not None:
                fn_entry["arguments"] = fn.arguments
            if fn_entry:
                entry["function"] = fn_entry
        serialized.append(entry)
    return serialized


def _accumulate_tool_call_deltas(acc: Dict[int, dict], tool_call_deltas: Any) -> None:
    """Merge one streamed chunk's incremental tool_calls into a running
    per-index accumulator.

    OpenAI's own streaming spec sends a tool call's id and function name
    once, on its first fragment, then only incremental `function.arguments`
    string *pieces* afterward, meant to be concatenated until the model's
    turn ends. Not every backend actually streams that way, though - Ollama
    (via litellm) has been observed re-sending the *entire* arguments
    string, from the top, on more than one chunk for the same index rather
    than a true incremental fragment. Blindly concatenating in that case
    produces something like `{"a": 1}{"a": 1}` - two back-to-back JSON
    objects - which litellm's own ollama transform then fails to parse
    with a bare `json.decoder.JSONDecodeError: Extra data`, surfacing to
    the caller as an opaque `APIConnectionError`.

    To stay correct under both behaviors without knowing which one a given
    backend uses: keep appending fragments as they arrive, but the moment
    the accumulated string for an index is already valid, complete JSON,
    treat the *next* delta for that index as a fresh whole resend rather
    than another fragment - i.e. replace instead of append. A genuine
    incremental fragment never parses as complete JSON until the call is
    fully assembled, so this never fires early for a real OpenAI-style
    streamer; it only kicks in for a backend that repeats itself.
    """
    for tc in tool_call_deltas:
        idx = getattr(tc, "index", 0)
        entry = acc.setdefault(
            idx, {"id": None, "type": "function", "name": None, "arguments": "", "complete": False}
        )
        if getattr(tc, "id", None):
            entry["id"] = tc.id
        if getattr(tc, "type", None):
            entry["type"] = tc.type
        fn = getattr(tc, "function", None)
        if fn is not None:
            if getattr(fn, "name", None):
                entry["name"] = fn.name
            new_piece = getattr(fn, "arguments", None)
            if new_piece:
                if entry["complete"]:
                    entry["arguments"] = new_piece
                else:
                    entry["arguments"] += new_piece
                try:
                    json.loads(entry["arguments"])
                except (json.JSONDecodeError, TypeError):
                    entry["complete"] = False
                else:
                    entry["complete"] = True


def _tool_names(tools: List[Dict[str, object]]) -> set[str]:
    names: set[str] = set()
    for tool in tools:
        function = tool.get("function")
        if isinstance(function, dict):
            name = function.get("name")
            if isinstance(name, str):
                names.add(name)
    return names


def _tool_compatibility_instruction(tools: List[Dict[str, object]], tool_choice: object | None) -> dict[str, object]:
    """Tell models how to request tools when native tool-calling fails."""
    return {
        "role": "system",
        "content": (
            "If you can call tools natively, use the provided tool schema. "
            "If native tool-calling is unavailable and a tool is needed, respond only with JSON in this exact shape: "
            '{"tool_calls":[{"name":"tool_name","arguments":{}}]}. '
            "Use only the listed tool names and argument schemas. Do not execute tools. "
            "If no tool is needed, answer normally. "
            f"tool_choice={json.dumps(tool_choice)}\n"
            f"tools={json.dumps(tools, separators=(',', ':'))}"
        ),
    }


def _messages_for_tool_mode(
    messages: List[dict[str, object]],
    tools: List[Dict[str, object]] | None,
    tool_choice: object | None,
    tool_mode: ToolMode,
) -> List[dict[str, object]]:
    if tool_mode == ToolMode.DISABLED or not tools or tool_choice == "none":
        return messages
    return [_tool_compatibility_instruction(tools, tool_choice), *messages]


def _json_text_from_content(content: str) -> str:
    stripped = content.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 3:
        return stripped
    opening = lines[0].strip().lower()
    if opening not in {"```", "```json"} or lines[-1].strip() != "```":
        return stripped
    return "\n".join(lines[1:-1]).strip()


def _tool_arguments_json(arguments: object) -> str | None:
    if isinstance(arguments, dict):
        return json.dumps(arguments, separators=(",", ":"))
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            return json.dumps(parsed, separators=(",", ":"))
    return None


def _raw_tool_calls_from_payload(payload: object) -> list[object] | None:
    if not isinstance(payload, dict):
        return None
    raw_calls = payload.get("tool_calls")
    if raw_calls is None and isinstance(payload.get("tool_call"), dict):
        raw_calls = [payload["tool_call"]]
    if raw_calls is None and isinstance(payload.get("name"), str):
        raw_calls = [payload]
    return raw_calls if isinstance(raw_calls, list) else None


def _text_tool_calls(content: object, tools: List[Dict[str, object]] | None) -> Optional[List[dict]]:
    if not isinstance(content, str) or not tools:
        return None
    try:
        payload = json.loads(_json_text_from_content(content))
    except json.JSONDecodeError:
        return None
    raw_calls = _raw_tool_calls_from_payload(payload)
    if raw_calls is None:
        return None
    allowed = _tool_names(tools)
    calls: List[dict] = []
    for raw in raw_calls:
        if not isinstance(raw, dict):
            return None
        function = raw.get("function")
        if isinstance(function, dict):
            name = function.get("name")
            arguments = function.get("arguments", {})
        else:
            name = raw.get("name")
            arguments = raw.get("arguments", {})
        if not isinstance(name, str) or name not in allowed:
            return None
        arguments_json = _tool_arguments_json(arguments)
        if arguments_json is None:
            return None
        calls.append(
            {
                "id": raw.get("id") if isinstance(raw.get("id"), str) else f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": arguments_json,
                },
            }
        )
    return calls or None


def _canonical_tool_arguments(arguments: object) -> str | None:
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"))
    if isinstance(arguments, dict):
        return json.dumps(arguments, sort_keys=True, separators=(",", ":"))
    return None


def _tool_call_signature(tool_call: Dict[str, object]) -> tuple[str, str] | None:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    arguments = _canonical_tool_arguments(function.get("arguments", ""))
    if not isinstance(name, str) or arguments is None:
        return None
    return name, arguments


def _tool_error_message(message: "ChatMessage") -> str | None:
    if message.role != "tool" or not isinstance(message.content, str):
        return None
    try:
        payload = json.loads(message.content)
    except json.JSONDecodeError:
        return message.content if "error" in message.content.lower() else None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, dict):
        detail = error.get("message")
        return detail if isinstance(detail, str) else json.dumps(error, separators=(",", ":"))
    if isinstance(error, str):
        return error
    return None


def _matching_tool_call(message: "ChatMessage", tool_call_id: str | None) -> Dict[str, object] | None:
    if message.role != "assistant" or not message.tool_calls:
        return None
    if tool_call_id is None and len(message.tool_calls) == 1:
        return message.tool_calls[0]
    for tool_call in message.tool_calls:
        if tool_call.get("id") == tool_call_id:
            return tool_call
    return None


def _repeated_failed_tool_call(
    messages: List["ChatMessage"], threshold: int = 3
) -> tuple[str, str, str, int] | None:
    """Find a repeated identical tool-call failure at the end of history."""
    signature: tuple[str, str] | None = None
    error_message: str | None = None
    repeats = 0
    index = len(messages) - 1
    while index > 0:
        tool_message = messages[index]
        error = _tool_error_message(tool_message)
        if error is None:
            break
        tool_call = _matching_tool_call(messages[index - 1], tool_message.tool_call_id)
        if tool_call is None:
            break
        current_signature = _tool_call_signature(tool_call)
        if current_signature is None:
            break
        if signature is None:
            signature = current_signature
            error_message = error
        elif current_signature != signature or error != error_message:
            break
        repeats += 1
        index -= 2
    if signature is None or error_message is None or repeats < threshold:
        return None
    name, arguments = signature
    return name, arguments, error_message, repeats


def _tool_loop_guard_message(tool_name: str, error_message: str, repeats: int) -> str:
    return (
        f"Stopping because the tool `{tool_name}` failed {repeats} times with the same error: "
        f"{error_message}. I will not retry that exact tool call again."
    )


def _tool_loop_guard_response(
    *,
    requested_model: str,
    routed_model: str,
    message: str,
    prompt_tokens_estimate: int,
    stream: bool,
) -> JSONResponse | StreamingResponse:
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    usage = Usage(
        prompt_tokens=prompt_tokens_estimate,
        completion_tokens=estimate_text_tokens(message),
    )
    usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
    if stream:
        async def event_source():
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': routed_model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': routed_model, 'choices': [{'index': 0, 'delta': {'content': message}, 'finish_reason': None}]})}\n\n"
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': routed_model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': usage.model_dump()})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_source(),
            media_type="text/event-stream",
            headers={"X-Routed-Model": routed_model},
        )
    body = ChatCompletionResponse(
        id=chunk_id,
        created=created,
        model=requested_model,
        routed_model=routed_model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=message),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )
    return JSONResponse(body.model_dump(), headers={"X-Routed-Model": routed_model})


def _extra_completion_kwargs(req: "ChatCompletionRequest", tool_mode: ToolMode) -> dict:
    """Only forward fields the caller actually set, so we never send a
    stray None where litellm/the provider expects the key to be absent."""
    extra: dict = {}
    if tool_mode == ToolMode.NATIVE and req.tools is not None:
        extra["tools"] = req.tools
    if tool_mode == ToolMode.NATIVE and req.tool_choice is not None:
        extra["tool_choice"] = req.tool_choice
    if req.temperature is not None:
        extra["temperature"] = req.temperature
    if req.max_tokens is not None:
        extra["max_tokens"] = req.max_tokens
    return extra


def _completion_response_is_cacheable(message: "ChatMessage") -> bool:
    """Cache only final assistant text, not tool-call instructions."""
    if message.tool_calls:
        return False
    return isinstance(message.content, str)


def _cached_response_text(payload: dict[str, object]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        return ""
    message = choice.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _cached_finish_reason(payload: dict[str, object]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return "stop"
    choice = choices[0]
    if not isinstance(choice, dict):
        return "stop"
    finish_reason = choice.get("finish_reason")
    return finish_reason if isinstance(finish_reason, str) else "stop"


def _cached_int(payload: dict[str, object], key: str, default: int) -> int:
    value = payload.get(key)
    return value if isinstance(value, int) else default


def _cached_str(payload: dict[str, object], key: str, default: str) -> str:
    value = payload.get(key)
    return value if isinstance(value, str) else default


async def _request_json_for_event(request: Request) -> object:
    try:
        body = await request.body()
    except Exception:  # noqa: BLE001 - diagnostic-only path
        return "<unavailable>"
    if not body:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return body.decode("utf-8", errors="replace")


def _enforce_model_rate_limit(
    app: FastAPI, request: Request, model: Optional[ModelConfig], model_name: str
) -> None:
    """Stricter cap layered on top of the flat @limiter.limit backstop on the
    route itself - only engages for a model that sets its own
    rate_limit_per_minute in config.yaml. Keyed by client address *and*
    model name, so this model's limit doesn't eat into another model's
    budget for the same client.

    Uses the `limits` package directly (slowapi's own underlying engine)
    rather than slowapi's decorator, because the decorator only ever sees
    the raw Request - it can't know which model a request routed to until
    the body is parsed and (for 'auto') semantic routing has run.
    """
    if model is None or model.rate_limit_per_minute is None:
        return
    item = RateLimitItemPerMinute(model.rate_limit_per_minute)
    key = f"{get_remote_address(request)}:{model_name}"
    if not app.state.model_rate_limiter.hit(item, key):
        raise HTTPException(
            429,
            f"Rate limit exceeded for model '{model_name}': "
            f"{model.rate_limit_per_minute}/minute.",
        )


def create_app(config: Optional[Config] = None) -> FastAPI:
    cfg = config or load_config()
    # Tool execution belongs to the client. MCP server definitions may live in
    # config.yaml so the CLI can import/export/test them, but `serve` must not
    # launch those processes, expose them, inject their schemas, or run tools.
    gateway = None

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    app = FastAPI(
        title="llm-eval-router",
        description="Local semantic-routing proxy in front of multiple LLM backends. "
        "All endpoints use a single OpenAI-compatible chat-completion shape, "
        "including tool/function calling passthrough for client-owned tools.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.gateway = gateway

    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    @app.exception_handler(RequestValidationError)
    async def _request_validation_error(request: Request, exc: RequestValidationError):
        errors = jsonable_encoder(exc.errors())
        structured_event(
            logger,
            "http.request.validation_failed",
            method=request.method,
            path=request.url.path,
            query=str(request.url.query),
            errors=errors,
            request_body=await _request_json_for_event(request),
        )
        return JSONResponse(status_code=422, content={"detail": errors})

    # Per-model overrides (ModelConfig.rate_limit_per_minute) need the
    # *routed* model name, which isn't known until inside the handler body -
    # slowapi's decorator only ever sees the raw Request. So `limiter` above
    # (applied via the decorator on the route, using
    # cfg.server.default_rate_limit_per_minute) is a flat, server-wide
    # backstop, and `model_rate_limiter` is a second, stricter check applied
    # manually inside chat_completions once the model is resolved, for any
    # model that sets its own rate_limit_per_minute.
    app.state.model_rate_limiter = MovingWindowRateLimiter(MemoryStorage())

    # One JSON line per completed litellm call (see usage_logger.py). This
    # replaces litellm.callbacks wholesale rather than appending, so
    # create_app() stays idempotent across repeated calls (every test,
    # every `serve`) instead of accumulating duplicate loggers.
    litellm.callbacks = [TokenUsageLogger()]

    @app.middleware("http")
    async def _request_logging(request: Request, call_next):
        """Give every request a short id, log its start/end, and make sure an
        unhandled exception is written to the log (with a traceback) before
        it becomes a bare 500 - previously nothing did this, so a crash
        inside a handler left no server-side trace at all beyond whatever
        uvicorn's own access log happened to print.

        The id is bound for the lifetime of the request via a contextvar
        (see request_context.py), so every log line emitted anywhere further
        down the call stack - routing, the tool loop, individual tool calls -
        picks it up automatically without being passed as a parameter.
        """
        with bind_request_id() as request_id:
            start = time.monotonic()
            structured_event(
                logger,
                "http.request.start",
                method=request.method,
                path=request.url.path,
                query=str(request.url.query),
                client=get_remote_address(request),
                user_agent=request.headers.get("user-agent"),
            )
            logger.info("%s %s - start", request.method, request.url.path)
            try:
                response = await call_next(request)
            except Exception:
                structured_event(
                    logger,
                    "http.request.exception",
                    level=logging.ERROR,
                    method=request.method,
                    path=request.url.path,
                    duration_ms=(time.monotonic() - start) * 1000,
                )
                logger.exception(
                    "%s %s - unhandled exception after %.1fms",
                    request.method,
                    request.url.path,
                    (time.monotonic() - start) * 1000,
                )
                raise
            response.headers["X-Request-Id"] = request_id
            structured_event(
                logger,
                "http.request.end",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=(time.monotonic() - start) * 1000,
            )
            logger.info(
                "%s %s - %d in %.1fms",
                request.method,
                request.url.path,
                response.status_code,
                (time.monotonic() - start) * 1000,
            )
            return response

    @app.get("/health", summary="Liveness check")
    async def health():
        structured_event(logger, "health.check", configured_servers=len(cfg.mcp.servers))
        mcp_status: dict = {
            "enabled": False,
            "configured_servers": len(cfg.mcp.servers),
            "server_side_execution": False,
        }
        return {"status": "ok", "mcp": mcp_status}

    @app.get("/v1/models", summary="List configured models")
    async def list_models():
        cfg: Config = app.state.config
        structured_event(logger, "models.list", model_count=len(cfg.models))
        auto_entry = {
            "id": AUTO_MODEL_NAME,
            "object": "model",
            "created": 0,
            "owned_by": "llm-eval-router",
            "tier": "auto",
        }
        return {
            "object": "list",
            "data": [auto_entry]
            + [
                {
                    "id": m.name,
                    "object": "model",
                    # `created`/`owned_by` are required fields on some strict
                    # OpenAI-SDK-based clients' Model schema — always include them.
                    "created": 0,
                    "owned_by": m.provider,
                    "tier": m.tier,
                }
                for m in cfg.models
            ],
        }

    @app.get("/v1/router/state", summary="Inspect automatic-routing runtime state")
    async def router_state():
        store = ModelStateStore(app.state.config)
        structured_event(logger, "router.state.read", model_count=len(store.all()))
        return {
            "object": "router.state",
            "data": {
                name: {
                    "successes": state.successes,
                    "failures": state.failures,
                    "total_latency_ms": state.total_latency_ms,
                    "total_tokens": state.total_tokens,
                    "cooldown_until": state.cooldown_until,
                    "last_error": state.last_error,
                }
                for name, state in store.all().items()
            },
        }

    @app.post("/v1/router/state/reset", summary="Reset automatic-routing runtime state")
    async def reset_router_state(model: Optional[str] = None):
        ModelStateStore(app.state.config).reset(model)
        structured_event(logger, "router.state.reset", model=model)
        return {"status": "ok", "model": model}

    @app.get("/v1/cache/stats", summary="Inspect response cache state")
    async def cache_stats():
        structured_event(logger, "cache.stats.read")
        return ResponseCache(app.state.config).stats()

    @app.post("/v1/cache/clear", summary="Clear response cache")
    async def cache_clear():
        removed = ResponseCache(app.state.config).clear()
        structured_event(logger, "cache.clear", removed=removed)
        return {"status": "ok", "removed": removed}

    # Tool execution stays client-owned: this route forwards caller-supplied
    # OpenAI tool schemas and returns model-emitted tool calls unchanged.
    @app.post(
        "/v1/chat/completions",
        response_model=None,
        summary="OpenAI-compatible chat completion, with semantic routing + fallback",
    )
    @limiter.limit(f"{cfg.server.default_rate_limit_per_minute}/minute")
    async def chat_completions(request: Request, req: ChatCompletionRequest):
        cfg: Config = app.state.config
        if not req.messages:
            structured_event(logger, "completion.validation_failed", reason="empty_messages")
            raise HTTPException(400, "`messages` must not be empty.")

        if req.model and req.model != AUTO_MODEL_NAME and cfg.get_model(req.model) is None:
            structured_event(logger, "completion.validation_failed", reason="unknown_model", model=req.model)
            raise HTTPException(404, f"Unknown model '{req.model}'. See GET /v1/models.")

        # See _routing_text: re-derives from the most recent turn that
        # looks like a genuine instruction rather than Cline's injected
        # environment/tool-result noise, falling back to the original task
        # if nothing since qualifies.
        routing_text = _routing_text(req.messages)
        # exclude_none so a message that never used tool_calls/tool_call_id/name
        # doesn't send those keys as explicit nulls to the underlying provider.
        messages = [m.as_litellm_message() for m in req.messages]
        structured_event(
            logger,
            "completion.request",
            requested_model=req.model,
            stream=req.stream,
            message_count=len(req.messages),
            tools_count=len(req.tools or []),
            raw_request=req.model_dump(exclude_none=True),
            routing_text=routing_text,
            normalized_messages=messages,
        )
        repeated_failure = _repeated_failed_tool_call(req.messages)
        if repeated_failure is not None:
            tool_name, _arguments, error_message, repeats = repeated_failure
            guard_message = _tool_loop_guard_message(tool_name, error_message, repeats)
            prompt_tokens_estimate = estimate_text_tokens(json.dumps(messages, default=str))
            structured_event(
                logger,
                "tool_loop_guard.triggered",
                requested_model=req.model,
                stream=req.stream,
                tool_name=tool_name,
                repeats=repeats,
                error=error_message,
            )
            return _tool_loop_guard_response(
                requested_model=req.model or AUTO_MODEL_NAME,
                routed_model=req.model or AUTO_MODEL_NAME,
                message=guard_message,
                prompt_tokens_estimate=prompt_tokens_estimate,
                stream=req.stream,
            )
        try:
            budgeted = budget_messages(messages, cfg)
        except ContextBudgetExceededError as exc:
            structured_event(logger, "context_budget.rejected", estimated_reason=str(exc))
            raise HTTPException(400, str(exc)) from exc
        context_truncated = budgeted.truncated
        messages = budgeted.messages
        structured_event(
            logger,
            "context_budget.applied",
            estimated_tokens=budgeted.estimated_tokens,
            original_estimated_tokens=budgeted.original_estimated_tokens,
            truncated=budgeted.truncated,
            message_count=len(messages),
            original_message_count=budgeted.original_message_count,
        )
        if budgeted.truncated:
            logger.info(
                "Context budget truncated request to an estimated %d token(s).",
                budgeted.estimated_tokens,
            )
        try:
            pin_model = req.model if (req.model and req.model != AUTO_MODEL_NAME) else None
            model_name = pin_model or select_model(routing_text, cfg, prompt_tokens=budgeted.estimated_tokens)
        except RuntimeError as exc:
            structured_event(logger, "routing.failed", level=logging.WARNING, error=str(exc))
            logger.warning("Routing failed for request: %s", exc)
            raise HTTPException(400, str(exc)) from exc

        structured_event(
            logger,
            "completion.routed",
            selected_model=model_name,
            pinned=pin_model is not None,
            stream=req.stream,
            tools_count=len(req.tools or []),
        )
        logger.info(
            "Routed to '%s' (pinned=%s, stream=%s, tools=%d)",
            model_name,
            pin_model is not None,
            req.stream,
            len(req.tools or []),
        )

        model_cfg = cfg.get_model(model_name)
        tool_mode = model_cfg.effective_tool_mode() if model_cfg else ToolMode.NATIVE
        if req.tools and tool_mode == ToolMode.DISABLED:
            raise HTTPException(400, f"Model '{model_name}' is not configured for tool use.")
        messages = _messages_for_tool_mode(messages, req.tools, req.tool_choice, tool_mode)
        try:
            budgeted = budget_messages(messages, cfg)
        except ContextBudgetExceededError as exc:
            structured_event(logger, "context_budget.rejected", estimated_reason=str(exc), phase="tool_adapted")
            raise HTTPException(400, str(exc)) from exc
        context_truncated = context_truncated or budgeted.truncated
        messages = budgeted.messages
        structured_event(
            logger,
            "context_budget.applied",
            phase="tool_adapted",
            estimated_tokens=budgeted.estimated_tokens,
            original_estimated_tokens=budgeted.original_estimated_tokens,
            truncated=budgeted.truncated,
            message_count=len(messages),
            original_message_count=budgeted.original_message_count,
        )
        extra_kwargs = _extra_completion_kwargs(req, tool_mode)

        _enforce_model_rate_limit(app, request, model_cfg, model_name)
        structured_event(logger, "rate_limit.checked", model=model_name)

        cache = ResponseCache(cfg)
        use_cache = cfg.cache.enabled
        response_cache_key = cache_key(messages, model_name, extra_kwargs) if use_cache else None
        structured_event(
            logger,
            "cache.lookup",
            enabled=cfg.cache.enabled,
            used=use_cache,
            key=response_cache_key,
        )
        if response_cache_key is not None:
            cached = cache.get(response_cache_key)
            if cached is not None:
                structured_event(logger, "cache.hit", key=response_cache_key, model=model_name, stream=req.stream)
                logger.info("Cache hit for model '%s'.", model_name)
                if req.stream:
                    return _stream_cached_response(cached)
                return JSONResponse(cached)
            structured_event(logger, "cache.miss", key=response_cache_key, model=model_name)

        if req.stream:
            if tool_mode == ToolMode.PROMPTED:
                return await _stream_prompted_response(
                    messages,
                    model_name,
                    req.model or AUTO_MODEL_NAME,
                    cfg,
                    extra_kwargs,
                    req.tools,
                    cache,
                    response_cache_key,
                    budgeted.estimated_tokens,
                    context_truncated,
                )
            return await _stream_response(
                messages,
                model_name,
                req.model or AUTO_MODEL_NAME,
                cfg,
                extra_kwargs,
                req.tools,
                cache,
                response_cache_key,
                budgeted.estimated_tokens,
                context_truncated,
            )

        try:
            response, routed_model = await llm_client.complete(messages, model_name, cfg, **extra_kwargs)
        except llm_client.NoModelsAvailableError as exc:
            structured_event(logger, "completion.failed", level=logging.WARNING, model=model_name, error=str(exc))
            logger.warning("Completion for '%s' failed: %s", model_name, exc)
            raise HTTPException(502, str(exc)) from exc

        choice = response.choices[0]
        text_tool_calls = _text_tool_calls(choice.message.content, req.tools)
        message = ChatMessage(
            role="assistant",
            content=None if text_tool_calls else choice.message.content,
            tool_calls=text_tool_calls or _serialize_tool_calls(getattr(choice.message, "tool_calls", None)),
        )
        finish_reason = "tool_calls" if text_tool_calls else choice.finish_reason
        usage, usage_source = _usage_from_response(
            getattr(response, "usage", None),
            prompt_tokens_estimate=budgeted.estimated_tokens,
            completion_text=_completion_usage_text(message),
        )
        if usage_source == "estimate":
            _record_server_usage(
                cfg,
                routed_model=routed_model,
                usage=usage,
                source=usage_source,
                stream=False,
            )
        body = ChatCompletionResponse(
            id=response.id,
            created=int(response.created) if getattr(response, "created", None) else int(time.time()),
            model=req.model or "auto",
            routed_model=routed_model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=message,
                    finish_reason=finish_reason,
                )
            ],
            usage=usage,
        )
        if response_cache_key is not None and _completion_response_is_cacheable(message):
            cache.set(response_cache_key, body.model_dump())
            structured_event(logger, "cache.write", key=response_cache_key, model=routed_model)
        elif response_cache_key is not None:
            structured_event(
                logger,
                "cache.write.skipped",
                key=response_cache_key,
                model=routed_model,
                reason="tool_call_response",
            )
        structured_event(
            logger,
            "completion.response",
            response_id=body.id,
            requested_model=body.model,
            routed_model=routed_model,
            finish_reason=body.choices[0].finish_reason,
            usage=body.usage.model_dump(),
            usage_source=usage_source,
            context_truncated=context_truncated,
            response=body.model_dump(),
        )
        headers = {
            "X-Prompt-Tokens-Estimated": str(budgeted.estimated_tokens),
            "X-Context-Truncated": str(context_truncated).lower(),
        }
        return JSONResponse(body.model_dump(), headers=headers)

    return app



def _stream_cached_response(cached: dict[str, object]) -> StreamingResponse:
    routed_model = _cached_str(cached, "routed_model", _cached_str(cached, "model", AUTO_MODEL_NAME))
    model = _cached_str(cached, "model", routed_model)
    chunk_id = _cached_str(cached, "id", f"chatcmpl-{uuid.uuid4().hex}")
    created = _cached_int(cached, "created", int(time.time()))
    content = _cached_response_text(cached)
    finish_reason = _cached_finish_reason(cached)
    usage_payload = cached.get("usage")
    usage = usage_payload if isinstance(usage_payload, dict) else Usage().model_dump()

    async def event_source():
        first_payload = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ],
        }
        yield f"data: {json.dumps(first_payload)}\n\n"
        if content:
            content_payload = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "delta": {"content": content}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(content_payload)}\n\n"
        final_payload = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": finish_reason}
            ],
            "usage": usage,
        }
        yield f"data: {json.dumps(final_payload)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"X-Routed-Model": routed_model},
    )


async def _stream_prompted_response(
    messages: list,
    model_name: str,
    requested_model: str,
    cfg: Config,
    extra_kwargs: dict,
    tools: List[Dict[str, object]] | None,
    cache: ResponseCache,
    response_cache_key: str | None,
    prompt_tokens_estimate: int,
    context_truncated: bool,
) -> StreamingResponse:
    try:
        response, routed_model = await llm_client.complete(messages, model_name, cfg, **extra_kwargs)
    except llm_client.NoModelsAvailableError as exc:
        structured_event(logger, "stream.failed_to_start", level=logging.WARNING, model=model_name, error=str(exc))
        raise HTTPException(502, str(exc)) from exc

    choice = response.choices[0]
    content = choice.message.content
    tool_calls = _text_tool_calls(content, tools)
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    completion_message = ChatMessage(
        role="assistant",
        content=None if tool_calls else content,
        tool_calls=tool_calls,
    )
    usage, usage_source = _usage_from_response(
        getattr(response, "usage", None),
        prompt_tokens_estimate=prompt_tokens_estimate,
        completion_text=_completion_usage_text(completion_message),
    )
    if usage_source == "estimate":
        _record_server_usage(
            cfg,
            routed_model=routed_model,
            usage=usage,
            source=usage_source,
            stream=True,
        )

    async def event_source():
        yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': routed_model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
        if tool_calls:
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': routed_model, 'choices': [{'index': 0, 'delta': {'tool_calls': tool_calls}, 'finish_reason': None}]})}\n\n"
        elif isinstance(content, str) and content:
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': routed_model, 'choices': [{'index': 0, 'delta': {'content': content}, 'finish_reason': None}]})}\n\n"
        finish_reason = "tool_calls" if tool_calls else choice.finish_reason or "stop"
        yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': routed_model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish_reason}], 'usage': usage.model_dump()})}\n\n"
        if response_cache_key is not None and not tool_calls and isinstance(content, str):
            cached_body = ChatCompletionResponse(
                id=chunk_id,
                created=created,
                model=requested_model,
                routed_model=routed_model,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=completion_message,
                        finish_reason=finish_reason,
                    )
                ],
                usage=usage,
            )
            cache.set(response_cache_key, cached_body.model_dump())
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "X-Routed-Model": routed_model,
            "X-Prompt-Tokens-Estimated": str(prompt_tokens_estimate),
            "X-Context-Truncated": str(context_truncated).lower(),
        },
    )


async def _stream_response(
    messages: list,
    model_name: str,
    requested_model: str,
    cfg: Config,
    extra_kwargs: dict,
    tools: List[Dict[str, object]] | None,
    cache: ResponseCache,
    response_cache_key: str | None,
    prompt_tokens_estimate: int,
    context_truncated: bool,
) -> StreamingResponse:
    try:
        chunks, routed_model = await llm_client.stream(messages, model_name, cfg, **extra_kwargs)
    except llm_client.NoModelsAvailableError as exc:
        structured_event(logger, "stream.failed_to_start", level=logging.WARNING, model=model_name, error=str(exc))
        raise HTTPException(502, str(exc)) from exc
    structured_event(logger, "stream.started", requested_model=requested_model, routed_model=routed_model)

    async def event_source():
        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        # OpenAI-compatible clients expect the *first* chunk to carry the
        # role, exactly as api.openai.com does.
        first_payload = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": routed_model,
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ],
        }
        yield f"data: {json.dumps(first_payload)}\n\n"

        finish_reason: Optional[str] = None
        stream_error: Optional[str] = None
        content_parts: list[str] = []
        tool_call_parts: list[str] = []
        provider_usage: object | None = None
        chunk_count = 0
        saw_tool_call = False
        buffer_text_for_tool_compat = bool(tools)
        # contextlib.aclosing guarantees chunks.aclose() runs even if this
        # generator is torn down early - e.g. the client disconnects (they
        # close the tab, hit stop, or their HTTP client times out) while
        # we're suspended mid-loop below. Starlette closes `event_source`
        # via GeneratorExit in that case, which only unwinds *this* frame;
        # without an explicit aclose(), `chunks` (litellm's stream, holding
        # the open aiohttp connection to the provider) would just be
        # abandoned to the garbage collector instead of being released
        # immediately - the same "connection left open" failure mode
        # litellm's own aiohttp transport works around for its internal
        # connection pool (see aiohttp_transport.py's AiohttpResponseStream),
        # just one layer up, at the client-disconnect case litellm can't see.
        async with contextlib.aclosing(chunks):
            try:
                async for chunk in chunks:
                    chunk_usage = getattr(chunk, "usage", None)
                    if _usage_has_tokens(chunk_usage):
                        provider_usage = chunk_usage
                    if not getattr(chunk, "choices", None):
                        continue
                    choice = chunk.choices[0]
                    delta_obj = choice.delta
                    content = delta_obj.content or ""
                    tool_call_deltas = getattr(delta_obj, "tool_calls", None)
                    finish_reason = getattr(choice, "finish_reason", None) or finish_reason

                    # A tool-call-only chunk has no plain content — don't drop it.
                    if not content and not tool_call_deltas:
                        continue

                    delta_payload: dict = {}
                    if content:
                        content_parts.append(content)
                        if not buffer_text_for_tool_compat:
                            delta_payload["content"] = content
                    if tool_call_deltas:
                        saw_tool_call = True
                        tool_call_parts.append(json.dumps(_serialize_tool_call_deltas(tool_call_deltas), default=str))
                        delta_payload["tool_calls"] = _serialize_tool_call_deltas(tool_call_deltas)
                    if not delta_payload:
                        continue
                    chunk_count += 1

                    payload = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": routed_model,
                        "choices": [
                            {"index": 0, "delta": delta_payload, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
            except (APIConnectionError, MidStreamFallbackError) as exc:
                # The upstream provider's connection dropped partway through
                # the response (observed with free-tier OpenRouter models).
                # This is a transient network hiccup, not a bug in this
                # codebase - the same request often succeeds a moment later
                # - so it's logged as a one-line warning instead of a full
                # traceback. Behavior is otherwise identical to the
                # generic-exception branch below: end the SSE stream cleanly
                # since some content may already be on the wire.
                logger.warning(
                    "Stream from '%s' dropped mid-response (upstream connection closed): %s",
                    routed_model,
                    exc,
                )
                stream_error = str(exc)
                structured_event(
                    logger,
                    "stream.mid_response_error",
                    level=logging.WARNING,
                    routed_model=routed_model,
                    error=str(exc),
                )
            except Exception as exc:  # noqa: BLE001
                # llm_client.stream() already fell back quickly - it buffers
                # and checks each candidate's first chunk before returning,
                # so any error surfacing there switches models before
                # anything reaches this generator. An error here means we're
                # past that point and already committed to `routed_model`;
                # some content may already be on the wire, so the only safe
                # move left is to end the SSE stream cleanly instead of
                # letting the exception blow up the connection.
                logger.exception("Stream from '%s' failed mid-response", routed_model)
                stream_error = str(exc)
                structured_event(
                    logger,
                    "stream.mid_response_error",
                    level=logging.ERROR,
                    routed_model=routed_model,
                    error=str(exc),
                )

        buffered_content = "".join(content_parts)
        text_tool_calls = (
            _text_tool_calls(buffered_content, tools)
            if buffer_text_for_tool_compat and not saw_tool_call
            else None
        )
        if text_tool_calls:
            saw_tool_call = True
            finish_reason = "tool_calls"
            tool_call_parts.append(json.dumps(text_tool_calls, default=str))
            tool_payload = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": routed_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": text_tool_calls},
                        "finish_reason": None,
                    }
                ],
            }
            chunk_count += 1
            yield f"data: {json.dumps(tool_payload)}\n\n"
        elif buffer_text_for_tool_compat and buffered_content:
            content_payload = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": routed_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": buffered_content},
                        "finish_reason": None,
                    }
                ],
            }
            chunk_count += 1
            yield f"data: {json.dumps(content_payload)}\n\n"

        completion_text = buffered_content + "".join(tool_call_parts)
        usage, usage_source = _usage_from_response(
            provider_usage,
            prompt_tokens_estimate=prompt_tokens_estimate,
            completion_text=completion_text,
        )
        _record_server_usage(
            cfg,
            routed_model=routed_model,
            usage=usage,
            source=usage_source,
            stream=True,
        )
        final_payload = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": routed_model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason or ("error" if stream_error else "stop"),
                }
            ],
            "usage": usage.model_dump(),
        }
        if stream_error:
            final_payload["error"] = {"message": stream_error, "type": "mid_stream_error"}
        yield f"data: {json.dumps(final_payload)}\n\n"
        if response_cache_key is not None and not stream_error and not saw_tool_call:
            cached_body = ChatCompletionResponse(
                id=chunk_id,
                created=created,
                model=requested_model,
                routed_model=routed_model,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=buffered_content),
                        finish_reason=finish_reason or "stop",
                    )
                ],
                usage=usage,
            )
            cache.set(response_cache_key, cached_body.model_dump())
            structured_event(logger, "cache.write", key=response_cache_key, model=routed_model, stream=True)
        structured_event(
            logger,
            "stream.finished",
            routed_model=routed_model,
            finish_reason=finish_reason or ("error" if stream_error else "stop"),
            chunk_count=chunk_count,
            content_chars=len(buffered_content),
            saw_tool_call=saw_tool_call,
            usage=usage.model_dump(),
            usage_source=usage_source,
            context_truncated=context_truncated,
            error=stream_error,
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "X-Routed-Model": routed_model,
            "X-Prompt-Tokens-Estimated": str(prompt_tokens_estimate),
            "X-Context-Truncated": str(context_truncated).lower(),
        },
    )


def run_server(config: Optional[Config] = None) -> None:
    """Blocking call: start the uvicorn server using host/port from config."""
    import uvicorn

    from llm_eval_router.logging_config import configure_logging

    cfg = config or load_config()
    # force=True: the CLI's top-level callback (main.py) already configured
    # logging once with a default/CLI-flag level before this ever runs, but
    # config.yaml's own server.log_level/log_file are only known once cfg is
    # loaded here - this call is what actually makes them take effect.
    log_file = configure_logging(
        level=cfg.server.log_level,
        log_file=Path(cfg.server.log_file) if cfg.server.log_file else None,
        event_log_file=Path(cfg.server.event_log_file) if cfg.server.event_log_file else None,
        force=True,
    )
    logger.info("Logging to %s (console level: %s)", log_file, cfg.server.log_level)
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_config=None)
