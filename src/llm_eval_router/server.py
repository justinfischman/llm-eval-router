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

When MCP is enabled, the server additionally acts as a bidirectional
gateway. Inbound, tools aggregated from every configured MCP server are
offered to the routed model and executed here, so a plain OpenAI client gets
one finished answer without speaking MCP. Outbound, that same aggregate is
re-published as a single MCP server at `/mcp`.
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
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

import litellm
from litellm.exceptions import APIConnectionError, MidStreamFallbackError

from llm_eval_router import llm_client
from llm_eval_router.config import Config, ModelConfig, load_config
from llm_eval_router.context_budget import ContextBudgetExceededError, budget_messages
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
    user_msgs = [m for m in messages if m.role == "user" and m.content]
    if not user_msgs:
        return ""
    for m in reversed(user_msgs):
        stripped = _strip_agent_noise(m.content)
        if len(stripped.split()) >= 4:
            return stripped
    return _strip_agent_noise(user_msgs[0].content) or user_msgs[0].content


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: Optional[str] = None
    # Present on an assistant message that is itself calling one or more tools.
    tool_calls: Optional[List[dict]] = None
    # Present on a "tool" role message: which tool_call this result answers.
    tool_call_id: Optional[str] = None
    # Legacy function-calling name field, still sent by some clients.
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = Field(
        default=None,
        description="Optional. Omit to let semantic routing pick a model; set to a configured model name to force it.",
    )
    messages: List[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    tools: Optional[List[dict]] = Field(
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


class ToolCallRequest(BaseModel):
    """Body for POST /v1/tools/call."""

    name: str = Field(
        ...,
        description="Qualified ('git.status') or wire ('git__status') tool name.",
    )
    arguments: dict = Field(default_factory=dict, description="Tool arguments.")
    model: Optional[str] = Field(
        default=None,
        description="Enforce this model's tool policy for the call, if given.",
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


def _build_tool_call_objects(acc: Dict[int, dict]) -> List[Any]:
    """Turn the accumulator into objects shaped like litellm's own
    tool-call objects (attribute access: `.id`, `.function.name`,
    `.function.arguments`) so they can be fed straight into
    `ToolLoop._execute_round`/`_execute_one` unchanged - those read tool
    calls with `getattr`, not dict indexing, because that's the shape a
    non-streaming litellm response gives them."""
    from types import SimpleNamespace

    calls = []
    for idx in sorted(acc):
        entry = acc[idx]
        calls.append(
            SimpleNamespace(
                id=entry["id"],
                type=entry["type"],
                function=SimpleNamespace(name=entry["name"], arguments=entry["arguments"]),
            )
        )
    return calls


def _tool_call_objects_to_openai(tool_calls: List[Any]) -> List[dict]:
    """The OpenAI wire shape for a fully-assembled tool_calls array - used
    both to append the assistant's turn to `working` before executing our
    own tools, and to hand a caller-owned call back to the client as one
    consolidated delta instead of replaying the original fragment-by-
    fragment chunks (simpler, and every OpenAI-compatible client already
    has to support a tool call arriving in a single chunk, since that's
    exactly what a non-streaming response's tool_calls looks like)."""
    return [
        {
            "id": getattr(c, "id", None),
            "type": getattr(c, "type", None) or "function",
            "function": {
                "name": getattr(getattr(c, "function", None), "name", None),
                "arguments": getattr(getattr(c, "function", None), "arguments", "") or "",
            },
        }
        for c in tool_calls
    ]


def _extra_completion_kwargs(req: "ChatCompletionRequest") -> dict:
    """Only forward fields the caller actually set, so we never send a
    stray None where litellm/the provider expects the key to be absent."""
    extra: dict = {}
    if req.tools is not None:
        extra["tools"] = req.tools
    if req.tool_choice is not None:
        extra["tool_choice"] = req.tool_choice
    if req.temperature is not None:
        extra["temperature"] = req.temperature
    if req.max_tokens is not None:
        extra["max_tokens"] = req.max_tokens
    return extra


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
    mcp_enabled = cfg.mcp.enabled and bool(cfg.mcp.servers)

    # The gateway, its aggregate MCP server and the session manager are all
    # built per-app rather than as module-level singletons: the SDK's session
    # manager may only be run once per instance, and create_app() is called
    # repeatedly (every test, every `serve` invocation).
    gateway = None
    session_manager = None
    mcp_asgi_app = None
    if mcp_enabled:
        from llm_eval_router.mcp_gateway.gateway import MCPGateway

        gateway = MCPGateway(cfg.mcp)

        if cfg.mcp.expose_endpoint:
            from mcp.server.streamable_http_manager import (
                StreamableHTTPASGIApp,
                StreamableHTTPSessionManager,
            )

            from llm_eval_router.mcp_gateway.expose import build_aggregate_server

            # Built here (not via `Server.streamable_http_app()`) so the
            # session manager is ours to run inside FastAPI's lifespan.
            aggregate = build_aggregate_server(gateway)
            session_manager = StreamableHTTPSessionManager(app=aggregate)
            mcp_asgi_app = StreamableHTTPASGIApp(session_manager)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        """Connect MCP servers on startup, tear them down on shutdown.

        A failure here is logged and swallowed: the router's core job is
        proxying completions, and that must keep working even if every MCP
        server is unreachable.
        """
        if gateway is not None:
            try:
                statuses = await gateway.start()
                connected = [s for s in statuses if s.connected]
                total_tools = sum(s.tool_count for s in connected)
                logger.info(
                    "MCP gateway ready: %d/%d server(s), %d tool(s).",
                    len(connected),
                    len(statuses),
                    total_tools,
                )
                for status in statuses:
                    if not status.connected:
                        logger.warning(
                            "MCP server '%s' unavailable: %s", status.name, status.error
                        )
            except Exception as exc:  # noqa: BLE001 - never block startup
                logger.error("MCP gateway failed to start: %s", exc)

        if session_manager is not None:
            async with session_manager.run():
                yield
        else:
            yield

        if gateway is not None:
            with contextlib.suppress(Exception):
                await gateway.aclose()

    app = FastAPI(
        title="llm-eval-router",
        description="Local semantic-routing proxy in front of multiple LLM backends. "
        "All endpoints use a single OpenAI-compatible chat-completion shape, "
        "including tool/function calling passthrough. Aggregated MCP tools are "
        "executed server-side and re-exposed at /mcp.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.gateway = gateway

    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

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
            logger.info("%s %s - start", request.method, request.url.path)
            try:
                response = await call_next(request)
            except Exception:
                logger.exception(
                    "%s %s - unhandled exception after %.1fms",
                    request.method,
                    request.url.path,
                    (time.monotonic() - start) * 1000,
                )
                raise
            response.headers["X-Request-Id"] = request_id
            logger.info(
                "%s %s - %d in %.1fms",
                request.method,
                request.url.path,
                response.status_code,
                (time.monotonic() - start) * 1000,
            )
            return response

    if mcp_asgi_app is not None:
        # Mounted rather than routed: the streamable-http transport needs the
        # raw ASGI scope for GET (SSE), POST and DELETE on the same path.
        app.mount("/mcp", mcp_asgi_app)

    @app.get("/health", summary="Liveness check")
    async def health():
        mcp_status: dict = {"enabled": mcp_enabled}
        if gateway is not None:
            statuses = gateway.statuses
            mcp_status.update(
                servers_connected=sum(1 for s in statuses if s.connected),
                servers_total=len(statuses),
                tools=len(gateway.tools()),
            )
        return {"status": "ok", "mcp": mcp_status}

    @app.get("/v1/models", summary="List configured models")
    async def list_models():
        cfg: Config = app.state.config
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

    @app.get("/v1/tools", summary="List aggregated MCP tools")
    async def list_tools(model: Optional[str] = None):
        """Every aggregated tool, optionally filtered to what `model` may call."""
        if gateway is None:
            return {"object": "list", "data": [], "mcp_enabled": False}

        from llm_eval_router.mcp_gateway.policy import resolve_policy

        policy = resolve_policy(app.state.config, model) if model else None
        return {
            "object": "list",
            "mcp_enabled": True,
            "data": [
                {
                    "name": t.qualified_name,
                    "wire_name": t.wire_name,
                    "server": t.server,
                    "description": t.description,
                    "input_schema": t.tool.input_schema,
                    "permitted": policy.permits(t.qualified_name) if policy else True,
                }
                for t in gateway.tools()
            ],
        }

    @app.post("/v1/tools/call", summary="Invoke an aggregated MCP tool directly")
    async def call_tool(req: ToolCallRequest):
        """Call one tool by name, bypassing the model. Useful for debugging.

        If `model` is given, that model's policy is enforced — so this endpoint
        can't be used to escape a restriction the model itself has.
        """
        if gateway is None:
            raise HTTPException(404, "MCP is not enabled on this server.")

        if req.model:
            from llm_eval_router.mcp_gateway.policy import resolve_policy

            tool = gateway.get(req.name)
            qualified = tool.qualified_name if tool else req.name
            policy = resolve_policy(app.state.config, req.model)
            if not policy.permits(qualified):
                raise HTTPException(
                    403,
                    f"Tool '{qualified}' is not permitted for model '{req.model}'.",
                )

        result = await gateway.call_tool(req.name, req.arguments)
        return {
            "name": result.qualified_name,
            "content": result.text,
            "structured_content": result.structured,
            "is_error": result.is_error,
        }

    @app.get("/v1/router/state", summary="Inspect automatic-routing runtime state")
    async def router_state():
        store = ModelStateStore(app.state.config)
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
        return {"status": "ok", "model": model}

    @app.get("/v1/cache/stats", summary="Inspect response cache state")
    async def cache_stats():
        return ResponseCache(app.state.config).stats()

    @app.post("/v1/cache/clear", summary="Clear response cache")
    async def cache_clear():
        removed = ResponseCache(app.state.config).clear()
        return {"status": "ok", "removed": removed}

    # Server-side tool execution. Only engaged when MCP is on, the routed
    # model is actually allowed to use tools, and the request isn't
    # streamed — a streamed response can't be paused mid-flight to run a
    # tool and resume. Everything else takes the original passthrough
    # path unchanged.
    @app.post(
        "/v1/chat/completions",
        response_model=None,
        summary="OpenAI-compatible chat completion, with semantic routing + fallback",
    )
    @limiter.limit(f"{cfg.server.default_rate_limit_per_minute}/minute")
    async def chat_completions(request: Request, req: ChatCompletionRequest):
        cfg: Config = app.state.config
        if not req.messages:
            raise HTTPException(400, "`messages` must not be empty.")

        if req.model and req.model != AUTO_MODEL_NAME and cfg.get_model(req.model) is None:
            raise HTTPException(404, f"Unknown model '{req.model}'. See GET /v1/models.")

        # See _routing_text: re-derives from the most recent turn that
        # looks like a genuine instruction rather than Cline's injected
        # environment/tool-result noise, falling back to the original task
        # if nothing since qualifies.
        routing_text = _routing_text(req.messages)
        # exclude_none so a message that never used tool_calls/tool_call_id/name
        # doesn't send those keys as explicit nulls to the underlying provider.
        messages = [m.model_dump(exclude_none=True) for m in req.messages]
        try:
            budgeted = budget_messages(messages, cfg)
        except ContextBudgetExceededError as exc:
            raise HTTPException(400, str(exc)) from exc
        messages = budgeted.messages
        if budgeted.truncated:
            logger.info(
                "Context budget truncated request to an estimated %d token(s).",
                budgeted.estimated_tokens,
            )
        extra_kwargs = _extra_completion_kwargs(req)

        try:
            pin_model = req.model if (req.model and req.model != AUTO_MODEL_NAME) else None
            model_name = pin_model or select_model(routing_text, cfg)
        except RuntimeError as exc:
            logger.warning("Routing failed for request: %s", exc)
            raise HTTPException(400, str(exc)) from exc

        logger.info(
            "Routed to '%s' (pinned=%s, stream=%s, tools=%d)",
            model_name,
            pin_model is not None,
            req.stream,
            len(req.tools or []),
        )

        _enforce_model_rate_limit(app, request, cfg.get_model(model_name), model_name)

        cache = ResponseCache(cfg)
        use_cache = bool(
            cfg.cache.enabled
            and not req.stream
            and gateway is None
            and not req.tools
            and "tools" not in extra_kwargs
        )
        response_cache_key = cache_key(messages, model_name, extra_kwargs) if use_cache else None
        if response_cache_key is not None:
            cached = cache.get(response_cache_key)
            if cached is not None:
                logger.info("Cache hit for model '%s'.", model_name)
                return JSONResponse(cached)

        # Server-side tool execution. Engaged whenever MCP is on and the
        # routed model is actually allowed to use tools - streamed or not.
        # A streaming request used to always skip this (a streamed response
        # can't be paused mid-flight to run a tool and resume *on the
        # original connection*), but `_stream_response_with_tools` works
        # around that by buffering each turn's tool_calls, running ours
        # server-side between turns, and opening a fresh upstream stream
        # for the next turn - all under the same client-facing SSE
        # response, so the caller never sees the seams. Only a genuinely
        # tool-free request (no MCP tools configured, or the model can't
        # use tools) takes the original plain-passthrough path.
        if req.stream:
            if gateway is not None:
                from llm_eval_router.mcp_gateway.policy import resolve_policy

                stream_policy = resolve_policy(cfg, model_name)
                if stream_policy.tools_enabled and gateway.tools():
                    return await _stream_response_with_tools(
                        messages, model_name, cfg, extra_kwargs, gateway, stream_policy, req.tools
                    )
            return await _stream_response(messages, model_name, cfg, extra_kwargs)

        tool_outcome = None
        if gateway is not None:
            from llm_eval_router.mcp_gateway.loop import ToolLoop
            from llm_eval_router.mcp_gateway.policy import resolve_policy

            policy = resolve_policy(cfg, model_name)
            if policy.tools_enabled and gateway.tools():
                # The loop owns the `tools` argument: it merges the MCP
                # schemas with whatever the caller sent, so passing ours
                # through extra_kwargs as well would duplicate them.
                loop_kwargs = {k: v for k, v in extra_kwargs.items() if k != "tools"}
                try:
                    tool_outcome = await ToolLoop(gateway, cfg).run(
                        messages,
                        model_name,
                        policy,
                        extra_tools=req.tools,
                        **loop_kwargs,
                    )
                except llm_client.NoModelsAvailableError as exc:
                    logger.warning("Tool loop for '%s' failed: %s", model_name, exc)
                    raise HTTPException(502, str(exc)) from exc

        if tool_outcome is not None:
            response, routed_model = tool_outcome.response, tool_outcome.model_name
            logger.info(
                "Tool loop for '%s' finished after %d iteration(s), %d call(s)%s",
                model_name,
                tool_outcome.iterations,
                len(tool_outcome.calls),
                " (hit iteration cap)" if tool_outcome.hit_iteration_cap else "",
            )
        else:
            try:
                response, routed_model = await llm_client.complete(messages, model_name, cfg, **extra_kwargs)
            except llm_client.NoModelsAvailableError as exc:
                logger.warning("Completion for '%s' failed: %s", model_name, exc)
                raise HTTPException(502, str(exc)) from exc

        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        body = ChatCompletionResponse(
            id=response.id,
            created=int(response.created) if getattr(response, "created", None) else int(time.time()),
            model=req.model or "auto",
            routed_model=routed_model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        content=choice.message.content,
                        tool_calls=_serialize_tool_calls(getattr(choice.message, "tool_calls", None)),
                    ),
                    finish_reason=choice.finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                total_tokens=getattr(usage, "total_tokens", 0) or 0,
            ),
        )
        if response_cache_key is not None:
            cache.set(response_cache_key, body.model_dump())
        return body

    return app



async def _stream_response_with_tools(
    messages: list,
    model_name: str,
    cfg: Config,
    extra_kwargs: dict,
    gateway: Any,
    policy: Any,
    extra_tools: Optional[list],
) -> StreamingResponse:
    """Streaming counterpart to ``ToolLoop.run()``: executes the router's
    own MCP tools server-side even though the response is streamed.

    The complication a plain passthrough stream doesn't have: we don't know
    until a turn *ends* whether the tool_calls it produced are ours to run
    (an MCP tool from the gateway) or the caller's own (e.g. Cline's file/
    search tools, passed in as ``extra_tools`` - the router has no way to
    execute those, so ToolLoop hands them straight back for the caller to
    run and resume itself). So tool_call deltas are buffered per turn
    instead of being forwarded live; plain content deltas are still
    streamed to the client as they arrive, so text the model "thinks out
    loud" before calling a tool is still seen immediately. Once a turn
    resolves to one of our own tools, it's executed invisibly (never
    forwarded to the client) and a fresh upstream stream is opened for the
    next turn - all under the same client-facing SSE connection, so from
    the caller's side this looks exactly like the non-streaming ToolLoop
    path, just delivered incrementally.
    """
    from llm_eval_router.mcp_gateway.loop import ToolLoop
    from llm_eval_router.mcp_gateway.loop import _FINALIZE_AFTER_TOOL_CAP

    tool_loop = ToolLoop(gateway, cfg)
    mcp_schemas = gateway.openai_schemas(policy)
    caller_tools = list(extra_tools or [])
    all_tools = mcp_schemas + caller_tools

    if not all_tools:
        # Nothing configured for this model to call, server-side or
        # otherwise - identical to the plain passthrough path.
        return await _stream_response(messages, model_name, cfg, extra_kwargs)

    caller_tool_names = {
        t.get("function", {}).get("name") for t in caller_tools if isinstance(t, dict)
    }
    # `tools` is re-added explicitly as `all_tools` below (mirrors
    # ToolLoop.run()'s `loop_kwargs`) so a client-supplied `tools` list
    # doesn't shadow the merged set.
    loop_kwargs = {k: v for k, v in extra_kwargs.items() if k != "tools"}
    working: List[dict] = list(messages)

    async def event_source():
        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"

        served_by = model_name
        stream_error: Optional[str] = None
        finish_reason: Optional[str] = None

        for iteration in range(1, policy.max_iterations + 1):
            try:
                chunks, served_by = await llm_client.stream(
                    working, model_name, cfg, tools=all_tools, **loop_kwargs
                )
            except llm_client.NoModelsAvailableError as exc:
                logger.warning("Streamed tool loop for '%s' failed to start: %s", model_name, exc)
                stream_error = str(exc)
                break
            except (APIConnectionError, MidStreamFallbackError) as exc:
                # Same transient-upstream-drop case _stream_response already
                # treats as a warning, just at turn-start instead of
                # mid-chunk.
                logger.warning(
                    "Streamed tool loop for '%s' failed to start a turn (upstream connection issue): %s",
                    model_name,
                    exc,
                )
                stream_error = str(exc)
                break
            except Exception as exc:  # noqa: BLE001
                # Anything else `llm_client.stream()` can raise directly
                # (see its own docstring: `_should_fallback` returning False
                # re-raises the original error as-is instead of wrapping it
                # in NoModelsAvailableError) - a 400 from a model that
                # doesn't actually support tool-calling being the case that
                # exposed this gap. Without this, an uncaught exception here
                # kills the generator silently: by this point in a
                # BaseHTTPMiddleware-driven response the headers are already
                # sent and _request_logging's own exception handler has
                # already returned, so nothing else in this codebase would
                # ever see or log the failure - the client just gets a
                # connection that dies mid-stream with no explanation.
                logger.exception(
                    "Streamed tool loop for '%s' failed to start a turn", model_name
                )
                stream_error = str(exc)
                break

            finish_reason = None
            tool_call_acc: Dict[int, dict] = {}
            content_parts: List[str] = []

            async with contextlib.aclosing(chunks):
                try:
                    async for chunk in chunks:
                        choice = chunk.choices[0]
                        delta_obj = choice.delta
                        content = delta_obj.content or ""
                        tool_call_deltas = getattr(delta_obj, "tool_calls", None)
                        finish_reason = getattr(choice, "finish_reason", None) or finish_reason

                        if content:
                            content_parts.append(content)
                            payload = {
                                "id": chunk_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": served_by,
                                "choices": [
                                    {"index": 0, "delta": {"content": content}, "finish_reason": None}
                                ],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"

                        if tool_call_deltas:
                            # Buffered, not forwarded - see docstring: we
                            # don't yet know if this call is ours to run.
                            _accumulate_tool_call_deltas(tool_call_acc, tool_call_deltas)
                except (APIConnectionError, MidStreamFallbackError) as exc:
                    logger.warning(
                        "Streamed tool loop for '%s' dropped mid-response (upstream connection closed): %s",
                        served_by,
                        exc,
                    )
                    stream_error = str(exc)
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Streamed tool loop for '%s' failed mid-response", served_by)
                    stream_error = str(exc)

            if stream_error:
                break

            tool_calls = _build_tool_call_objects(tool_call_acc)
            full_content = "".join(content_parts)

            if not tool_calls:
                # Ordinary finish - the model gave a final answer, nothing
                # left to execute.
                break

            requested = {
                getattr(getattr(c, "function", None), "name", None) for c in tool_calls
            }
            if requested & caller_tool_names:
                # A call to one of the caller's own tools - we have no way
                # to execute it, so it goes back as one consolidated delta
                # (rather than replaying the original chunk-by-chunk
                # fragments, which we no longer have) and the stream ends
                # here, exactly like ToolLoop.run() returning the raw
                # response early for this same case.
                tc_payload = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": served_by,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"tool_calls": _tool_call_objects_to_openai(tool_calls)},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(tc_payload)}\n\n"
                finish_reason = finish_reason or "tool_calls"
                break

            # Every call belongs to us - run it server-side, invisibly to
            # the client, and loop back to the model with the results.
            working.append(
                {
                    "role": "assistant",
                    "content": full_content or None,
                    "tool_calls": _tool_call_objects_to_openai(tool_calls),
                }
            )
            logger.info(
                "Streamed tool loop iteration %d/%d for '%s': %d call(s) requested.",
                iteration,
                policy.max_iterations,
                model_name,
                len(tool_calls),
            )
            round_records = await tool_loop._execute_round(tool_calls, policy, working)
            for record in round_records:
                logger.info(
                    "Streamed tool loop call result: '%s' error=%s result_chars=%d summarized=%s",
                    record.qualified_name,
                    record.is_error,
                    record.result_chars,
                    record.summarized,
                )
            finish_reason = None  # more turns to come
        else:
            # The for-loop ran out of iterations without ever `break`-ing,
            # i.e. the model was still requesting tool calls on the very
            # last allowed round. Stop offering tools and force one final
            # synthesis stream so the client does not receive an empty
            # answer after a long invisible tool loop.
            logger.warning(
                "Streamed tool loop for '%s' hit its %d-iteration cap.",
                model_name,
                policy.max_iterations,
            )
            working.append({"role": "user", "content": _FINALIZE_AFTER_TOOL_CAP})
            try:
                chunks, served_by = await llm_client.stream(
                    working, model_name, cfg, **loop_kwargs
                )
                async with contextlib.aclosing(chunks):
                    async for chunk in chunks:
                        choice = chunk.choices[0]
                        delta_obj = choice.delta
                        content = delta_obj.content or ""
                        finish_reason = getattr(choice, "finish_reason", None) or finish_reason
                        if content:
                            payload = {
                                "id": chunk_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": served_by,
                                "choices": [
                                    {"index": 0, "delta": {"content": content}, "finish_reason": None}
                                ],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"
            except Exception as exc:  # noqa: BLE001
                logger.exception("Streamed tool loop for '%s' failed final synthesis", model_name)
                stream_error = str(exc)
            finish_reason = finish_reason or "stop"

        final_payload = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": served_by,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason or ("error" if stream_error else "stop"),
                }
            ],
        }
        if stream_error:
            final_payload["error"] = {"message": stream_error, "type": "mid_stream_error"}
        yield f"data: {json.dumps(final_payload)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        # Best available at header-construction time: HTTP headers must be
        # finalized before the body starts streaming, but which model
        # actually serves this request (served_by, inside event_source) can
        # still change via fallback mid-generator - unlike _stream_response
        # below, which resolves its model synchronously before creating the
        # response and so can report the true served_by here. Fixing this
        # one properly would mean restructuring to resolve the first
        # candidate before opening the stream; left as model_name (the
        # originally routed-to name) rather than a broken reference to a
        # name that only exists inside the generator.
        headers={"X-Routed-Model": model_name},
    )


async def _stream_response(messages: list, model_name: str, cfg: Config, extra_kwargs: dict) -> StreamingResponse:
    try:
        chunks, routed_model = await llm_client.stream(messages, model_name, cfg, **extra_kwargs)
    except llm_client.NoModelsAvailableError as exc:
        raise HTTPException(502, str(exc)) from exc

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
                        delta_payload["content"] = content
                    if tool_call_deltas:
                        delta_payload["tool_calls"] = _serialize_tool_call_deltas(tool_call_deltas)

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
        }
        if stream_error:
            final_payload["error"] = {"message": stream_error, "type": "mid_stream_error"}
        yield f"data: {json.dumps(final_payload)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"X-Routed-Model": routed_model},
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
        force=True,
    )
    logger.info("Logging to %s (console level: %s)", log_file, cfg.server.log_level)
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_config=None)
