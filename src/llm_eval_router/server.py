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
from typing import Any, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import litellm

from llm_eval_router import llm_client
from llm_eval_router.config import Config, ModelConfig, load_config
from llm_eval_router.request_context import bind as bind_request_id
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

        # Server-side tool execution. Only engaged when MCP is on, the routed
        # model is actually allowed to use tools, and the request isn't
        # streamed — a streamed response can't be paused mid-flight to run a
        # tool and resume. Everything else takes the original passthrough
        # path unchanged.
        if req.stream:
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
        return ChatCompletionResponse(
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

    return app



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
        except Exception as exc:  # noqa: BLE001
            # llm_client.stream() already fell back quickly - it buffers and
            # checks each candidate's first chunk before returning, so any
            # error surfacing there switches models before anything reaches
            # this generator. An error here means we're past that point and
            # already committed to `routed_model`; some content may already
            # be on the wire, so the only safe move left is to end the SSE
            # stream cleanly instead of letting the exception blow up the
            # connection.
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
