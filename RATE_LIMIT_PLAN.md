# Rate Limiting & Token Management Plan

## 1. Fallback Reliability
`llm_client.stream()` now pulls each candidate's first chunk before
returning it to the caller (see docstring), so a 429/500/503 that surfaces
at connect time *or* on the first chunk (where most providers put it)
triggers an immediate, silent retry against the next model in the fallback
chain — nothing has reached the client yet at that point. A failure after
that first chunk is a genuine mid-stream error; `server.py`'s SSE loop now
catches it and ends the stream cleanly (a `finish_reason: "error"` chunk +
`[DONE]`) instead of crashing, since content may already be on the wire and
switching models transparently isn't safe there.

## 2. Server-Side Rate Limiting
- **Flat backstop**: `slowapi` enforces `ServerConfig.default_rate_limit_per_minute`
  (default 20/minute) on `/v1/chat/completions`, keyed by client address.
- **Per-model override**: `ModelConfig.rate_limit_per_minute` (optional). When
  a model sets it, a stricter cap is enforced manually right after the model
  is resolved (keyed by client address *and* model name), using the `limits`
  package directly — slowapi's own decorator can't see the routed model
  name, since routing (including 'auto') only happens inside the handler.

## 3. Token Management
- **Tracking**: `usage_logger.TokenUsageLogger` (a `litellm.CustomLogger`)
  appends one JSON line per completed call to `~/.llm-eval-router/usage.jsonl`
  — `{ts, model, prompt_tokens, completion_tokens, total_tokens}`. Registered
  in `create_app()`.
- **Proactive throttling** (estimate remaining quota from the logged usage
  and switch models before hitting a limit): not yet implemented — natural
  follow-up once `usage.jsonl` has real data to work from.

## 4. Implementation Priority
1. [x] Create this plan.
2. [x] Add `rate_limit_per_minute` to `ModelConfig` (+ `default_rate_limit_per_minute`
       on `ServerConfig`) and enforce both in `server.py`.
3. [x] Fast-fallback in `llm_client.stream` (first-chunk buffering) + clean
       mid-stream error handling in `server.py`'s SSE loop.
4. [x] Add token usage logging.
5. [ ] Proactive throttling using logged usage (future work).
