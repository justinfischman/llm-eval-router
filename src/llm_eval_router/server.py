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
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llm_eval_router import llm_client
from llm_eval_router.config import Config, load_config
from llm_eval_router.router import select_model

# Reserved model name a client can select to mean "let semantic routing
# decide" instead of pinning a specific configured model. Needed because
# most OpenAI-compatible clients (Cline included) always send a concrete
# `model` string once the user picks one from a dropdown — there's no way
# for them to send "no model" through their UI.
AUTO_MODEL_NAME = "auto"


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


def create_app(config: Optional[Config] = None) -> FastAPI:
    app = FastAPI(
        title="llm-eval-router",
        description="Local semantic-routing proxy in front of multiple LLM backends. "
        "All endpoints use a single OpenAI-compatible chat-completion shape, "
        "including tool/function calling passthrough.",
        version="0.1.0",
    )
    app.state.config = config or load_config()

    @app.get("/health", summary="Liveness check")
    async def health():
        return {"status": "ok"}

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

    @app.post(
        "/v1/chat/completions",
        response_model=None,
        summary="OpenAI-compatible chat completion, with semantic routing + fallback",
    )
    async def chat_completions(req: ChatCompletionRequest):
        cfg: Config = app.state.config
        if not req.messages:
            raise HTTPException(400, "`messages` must not be empty.")

        if req.model and req.model != AUTO_MODEL_NAME and cfg.get_model(req.model) is None:
            raise HTTPException(404, f"Unknown model '{req.model}'. See GET /v1/models.")

        last_user = next(
            (m.content for m in reversed(req.messages) if m.role == "user" and m.content),
            req.messages[-1].content or "",
        )
        # exclude_none so a message that never used tool_calls/tool_call_id/name
        # doesn't send those keys as explicit nulls to the underlying provider.
        messages = [m.model_dump(exclude_none=True) for m in req.messages]
        extra_kwargs = _extra_completion_kwargs(req)

        try:
            pin_model = req.model if (req.model and req.model != AUTO_MODEL_NAME) else None
            model_name = pin_model or select_model(last_user, cfg)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc

        if req.stream:
            return await _stream_response(messages, model_name, cfg, extra_kwargs)

        try:
            response, routed_model = await llm_client.complete(messages, model_name, cfg, **extra_kwargs)
        except llm_client.NoModelsAvailableError as exc:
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

        final_payload = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": routed_model,
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": finish_reason or "stop"}
            ],
        }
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

    cfg = config or load_config()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port)
