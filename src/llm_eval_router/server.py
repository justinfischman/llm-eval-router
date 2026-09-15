"""OpenAI-compatible HTTP server that fronts multiple LLM providers.

Every request and response uses the same OpenAI-style chat-completions
shape regardless of which underlying provider actually served it — litellm
normalizes provider responses, and we normalize our own response model on
top of that so callers only ever deal with one format. Which model handles
a given prompt is picked dynamically by `llm_eval_router.router.select_model`,
unless the caller pins one explicitly via the `model` field.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llm_eval_router import llm_client
from llm_eval_router.config import Config, load_config
from llm_eval_router.router import select_model


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = Field(
        default=None,
        description="Optional. Omit to let semantic routing pick a model; set to a configured model name to force it.",
    )
    messages: List[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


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


def create_app(config: Optional[Config] = None) -> FastAPI:
    app = FastAPI(
        title="llm-eval-router",
        description="Local semantic-routing proxy in front of multiple LLM backends. "
        "All endpoints use a single OpenAI-compatible chat-completion shape.",
        version="0.1.0",
    )
    app.state.config = config or load_config()

    @app.get("/health", summary="Liveness check")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models", summary="List configured models")
    async def list_models():
        cfg: Config = app.state.config
        return {
            "object": "list",
            "data": [
                {"id": m.name, "object": "model", "provider": m.provider, "tier": m.tier}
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

        if req.model and cfg.get_model(req.model) is None:
            raise HTTPException(404, f"Unknown model '{req.model}'. See GET /v1/models.")

        last_user = next(
            (m.content for m in reversed(req.messages) if m.role == "user"),
            req.messages[-1].content,
        )
        messages = [m.model_dump() for m in req.messages]

        try:
            model_name = req.model or select_model(last_user, cfg)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc

        if req.stream:
            return await _stream_response(messages, model_name, cfg, req.model)

        try:
            response, routed_model = await llm_client.complete(messages, model_name, cfg)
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
                    message=ChatMessage(role="assistant", content=choice.message.content or ""),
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


async def _stream_response(
    messages: list, model_name: str, cfg: Config, requested_model: Optional[str]
) -> StreamingResponse:
    try:
        chunks, routed_model = await llm_client.stream(messages, model_name, cfg)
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
            delta = choice.delta.content or ""
            finish_reason = getattr(choice, "finish_reason", None) or finish_reason
            if not delta:
                continue
            payload = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": routed_model,
                "choices": [
                    {"index": 0, "delta": {"content": delta}, "finish_reason": None}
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
