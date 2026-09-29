# llm-eval-router

A small, local CLI + proxy server that sits in front of any number of LLM
backends (OpenAI, Anthropic, Ollama, Azure, anything [litellm](https://github.com/BerriAI/litellm)
supports), picks which one should answer a given prompt using configurable
semantic or scored routing, tracks runtime health/cooldowns generically, and
automatically falls back to another model if the chosen one is rate-limited
or erroring.

```
                 ┌─────────────────────┐
   prompt   ───▶ │   routing strategy   │  intent / keyword / hybrid / manual
                 └──────────┬──────────┘
                            │ model name
                            ▼
                 ┌─────────────────────┐        429 / 500 / 503
                 │   fallback chain     │ ──────────────────────┐
                 └──────────┬──────────┘                        │
                            │                                   ▼
                            ▼                          ┌──────────────────┐
                 ┌─────────────────────┐                │  next model in   │
                 │  litellm.acompletion │ ◀───────────── │  the chain       │
                 └──────────┬──────────┘                └──────────────────┘
                            │
                            ▼
                 OpenAI-shaped chat.completion response
```

## Common Workflows

Here is the recommended order of operations to get started:

1. **Initialize**: Run `llm-eval-router init` to create the config file.
2. **Add Models**: Run `llm-eval-router models add` to add your backends (repeat as needed).
3. **Set Strategy**: Set your routing strategy with `llm-eval-router routes strategy intent`, `keyword`, `hybrid`, or `manual`.
4. **Configure Routes**: If using `intent`, `keyword`, or `hybrid` routing, add routes with `llm-eval-router routes add`.
5. **Configure Tooling**: Import or add MCP servers with `llm-eval-router mcp import` or `mcp add`, then export a client snippet with `llm-eval-router mcp export`.
6. **Validate**: Run `llm-eval-router doctor` for local setup checks and `llm-eval-router mcp test` for MCP connectivity checks.
7. **Start**: Run `llm-eval-router serve` to start the proxy.

## Features

- **Local proxy server** (`serve`) exposing an OpenAI-compatible
  `/v1/chat/completions`, `/v1/models`, and `/health`. Every request and
  response uses the same shape no matter which provider served it.
- **Once-off CLI runs** (`run "<prompt>"`) — route and evaluate a single
  prompt without starting the server.
- **Interactive configuration** for any number of models (`models add`) and
  routes (`routes add`), no hand-editing YAML required (though you can).
- **Multiple routing strategies**, switchable at any time:
  - `intent` — semantic similarity via [`semantic-router`](https://github.com/aurelio-labs/semantic-router)
    and a HuggingFace encoder. Robust to rephrasing.
  - `keyword` — plain substring matching. Instant, deterministic, no model
    download required.
  - `manual` — routing off; every prompt goes to one `default_model`.
  - `scored` — generic `auto` routing across enabled configured models using
    runtime success/failure/cooldown/latency state plus config weights.
- **Reserved `auto` model** — OpenAI-compatible clients can select `auto` to
  let the router choose the best eligible configured model. No real model named
  `auto` is required.
- **Generic runtime state** — success/failure counts, latency, token totals and
  provider cooldowns are tracked locally and used to avoid models currently
  failing or rate-limited.
- **Safe response cache** — optional SQLite cache for completed assistant text
  responses, including follow-up turns that contain client-executed tool
  results. Streamed responses are cached after successful completion and
  replayed as SSE on later identical requests.
- **Generic context budget** — optional preflight prompt-size guard that can
  reject or truncate oversized requests before they hit a provider.
- **Automatic fallback** — configure a chain of backup models per primary
  model, and pick which HTTP status codes (429/500/503 by default) should
  trigger falling back to the next one.
- **Stateful, single config file** at `~/.llm-eval-router/config.yaml`,
  created and managed for you. Works the same on macOS, Linux, and Windows.
- **Security-conscious**: API keys can be stored as `env:VAR_NAME` pointers
  instead of literal secrets, the config file is chmod'd `600` on POSIX
  systems, and keys are always masked when printed to the terminal.
- **Async** end-to-end — the server and the once-off `run` command both call
  `litellm.acompletion`, so concurrent requests to `serve` aren't blocked on
  each other.
- **Installable as a uv tool**, with `--help` on every command and command
  group.
- **Client-owned MCP config export** (`mcp export`) so tools run in the LLM
  client, not inside the router.
- **Local readiness checks** (`doctor`) for config, routing, cache, context,
  MCP exposure and client endpoints, without contacting model providers.

## Installation

Requires Python ≥3.10 and [uv](https://docs.astral.sh/uv/).

```bash
# From a local checkout / the unzipped project folder:
uv tool install .

# Or, for local development (editable install, picks up code changes immediately):
uv tool install --editable .
```

### Homebrew

A formula lives at `Formula/llm-eval-router.rb` in this same repo (not a
separate tap repo, so the short `brew tap user/repo` form doesn't apply —
that shorthand only works for repos literally named `homebrew-<name>`).
Tap and install with the explicit two-argument form instead:

```bash
brew tap justinfischman/llm-eval-router https://github.com/justinfischman/llm-eval-router.git
brew install justinfischman/llm-eval-router/llm-eval-router
```

The formula only depends on `uv` — it creates its own virtualenv under the
formula's `libexec` directory and runs `uv pip install .` into it (the same
normal-wheel resolution path as the manual `uv tool install` above), then
wraps the entry point into `bin` so `brew uninstall`/`brew upgrade`/`brew
list` all work correctly. `brew upgrade` re-fetches `main` and reinstalls.

This installs the `llm-eval-router` command onto your `PATH`. Verify with:

```bash
llm-eval-router --version
llm-eval-router --help
```

To develop against it without installing globally:

```bash
uv sync --extra dev
uv run llm-eval-router --help
uv run pytest
```

## Quickstart

```bash
# 1. Create the config file
llm-eval-router init

# 2. Add a couple of models. You'll be prompted interactively.
llm-eval-router models add
#   Name: gpt4o-mini
#   Provider: openai
#   litellm model string override: [blank]
#   API key, or env:VAR_NAME: env:OPENAI_API_KEY
#   API base URL: [blank]
#   Tier: standard

llm-eval-router models add
#   Name: claude-sonnet
#   Provider: anthropic
#   API key, or env:VAR_NAME: env:ANTHROPIC_API_KEY
#   Tier: premium

# 3. Pick a routing strategy and add a route
llm-eval-router routes strategy keyword
llm-eval-router routes add
#   Route name: code
#   Enter keywords, one per line: python / sql / stack trace / traceback [blank to finish]
#   Target model: claude-sonnet

# 4. (Optional) configure fallback for when a model is rate-limited
llm-eval-router fallbacks set gpt4o-mini --fallback claude-sonnet

# 5. (Optional) export MCP tools for the client to run directly
llm-eval-router mcp import --source /path/to/mcp.json
llm-eval-router mcp configure --enabled
llm-eval-router mcp export --style streamable-http
llm-eval-router doctor
llm-eval-router mcp test

# 6. Run a prompt once-off
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
llm-eval-router run "fix this python traceback for me"

# 7. Or start the proxy server and hit it like any OpenAI-compatible endpoint
llm-eval-router serve
curl http://127.0.0.1:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "fix this python traceback for me"}]}'
```

## Command reference

Every command and group below supports `--help`.

| Command | Purpose |
|---|---|
| `init` | Create an empty `config.yaml` if one doesn't exist. |
| `doctor [--json]` | Check local readiness without contacting model providers or MCP servers. |
| `serve [--host] [--port]` | Start the local OpenAI-compatible proxy (blocking). |
| `run "<prompt>" [--model NAME]` | Route + evaluate a single prompt, print the answer, exit. |
| `models add` | Interactively add or update a model backend. |
| `models configure NAME [options]` | Non-interactively update any runtime model field: provider, API pointers, tool support, purpose, rate limit, scoring metadata, tags, or litellm params. |
| `models list` | Table of configured models (API keys masked). |
| `models remove NAME` | Remove a model. |
| `models set-caps NAME [--supports-tools/--no-supports-tools] [--purpose ...]` | Shortcut for model tool-calling support and purpose. |
| `routes add` | Interactively add or update a route. |
| `routes list` | Table of configured routes. |
| `routes remove NAME` | Remove a route. |
| `routes strategy [intent\|keyword\|hybrid\|manual\|scored]` | Get, or set, the global routing strategy. |
| `fallbacks set MODEL -f FALLBACK [-f FALLBACK ...] [--trigger-status ...]` | Configure a model's fallback chain. |
| `fallbacks list` | Table of configured fallback chains. |
| `config show` | Print the config file path and contents. |
| `config set-default MODEL` | Set the default model, or `auto` for scored automatic selection. |
| `config encoder [ENCODER_ID]` | Get or set the HuggingFace encoder used by `intent` routing. |
| `config server [options]` | Show or update `serve` host, port, rate limit, log level, and log file. |
| `config smart-routing [options]` | Show or update runtime-aware routing weights, cooldowns and state path. |
| `config cache [options]` | Show or update safe response-cache settings. |
| `config context [options]` | Show or update prompt-budget guardrails. |
| `router state` / `router reset-state` | Inspect or reset automatic-routing runtime state. |
| `cache stats` / `cache clear` | Inspect or clear the response cache. |
| `mcp configure [options]` | Show or update MCP client-config settings. |
| `mcp export [--style streamable-http\|stdio-proxy]` | Print MCP server config for clients to run/connect to tools directly. |
| `mcp import --source PATH` | Import upstream MCP servers from an existing MCP config file. |
| `mcp add NAME [options]` | Add or replace one upstream MCP server. |
| `mcp enable [NAME]` / `mcp disable [NAME]` | Enable or disable client export, or one MCP server entry. |
| `mcp list` / `mcp test` / `mcp tools` / `mcp call` | Inspect, test, list, or directly call configured MCP tools. |
| `tools policy MODEL [--allow ...] [--deny ...]` | Configure which MCP tools a model may call and how many tool rounds it gets. |
| `tools show [MODEL]` | Show configured tool policies or one model's effective policy. |

## Configuration file

Lives at `~/.llm-eval-router/config.yaml` (created via `init`, edited via the
CLI, or by hand — it's plain YAML). Example:

```yaml
version: "1.0"
routing_strategy: keyword
default_model: gpt4o-mini
encoder: sentence-transformers/all-MiniLM-L6-v2
server:
  host: 127.0.0.1
  port: 4000
  default_rate_limit_per_minute: 20
  log_level: INFO
  log_file: null
  event_log_file: null
models:
  - name: gpt4o-mini
    provider: openai
    litellm_model: null      # defaults to "<provider>/<name>"
    api_key: env:OPENAI_API_KEY
    api_base: null
    tier: standard
    supports_tools: true
    tool_mode: native          # native | prompted | disabled
    purpose: null
    escalation_tier: null
    extra_params: {}
    rate_limit_per_minute: null
    enabled: true
    priority: 0.0
    cost_weight: 0.0
    context_window: null
    tags: []
  - name: claude-sonnet
    provider: anthropic
    api_key: env:ANTHROPIC_API_KEY
    tier: premium
routes:
  - name: code
    utterances: [python, sql, "stack trace", traceback]
    model: claude-sonnet
fallbacks:
  - model: gpt4o-mini
    fallback_models: [claude-sonnet]
    trigger_on_status: [429, 500, 503]
smart_routing:
  enabled: true
  state_file: ~/.llm-eval-router/model-state.json
  failure_cooldown_seconds: 60
  retry_after_max_seconds: 3600
  local_bonus: 0.2
  free_bonus: 0.15
  success_weight: 1.0
  latency_weight: 0.05
  failure_penalty: 0.4
cache:
  enabled: false
  path: ~/.llm-eval-router/cache.sqlite3
  ttl_seconds: 3600
context:
  max_prompt_tokens: null
  overflow_strategy: truncate
  preserve_system: true
  preserve_recent_messages: 8
mcp:
  enabled: false
  expose_endpoint: false
  connect_timeout: 20.0
  max_tool_result_chars: 16000
  servers: []
  tool_policies: []
```

The CLI has a command for every runtime configuration field above. Use
`llm-eval-router <group> <command> --help` for the accepted values and
argument shapes. Enum-style fields are surfaced directly in help:
providers are `openai`, `anthropic`, `ollama`, `openrouter`, `azure`,
`gemini`, `vertex_ai`, `huggingface`, `cohere`, `mistral`; routing
strategies are `intent`, `keyword`, `hybrid`, `manual`, `scored`; model
purposes are `general`, `tool_exec`, `summarize`, `memory`; MCP transports
are `stdio`, `http`, `sse`.

## Client setup

Run `llm-eval-router serve`, then point OpenAI-compatible clients at:

```text
http://127.0.0.1:4000/v1
```

For MCP-capable clients, export a generic snippet:

```bash
llm-eval-router mcp export --style streamable-http
```

Clients that cannot connect to a remote MCP URL directly can usually use a
stdio proxy snippet instead:

```bash
llm-eval-router mcp export --style stdio-proxy
```

The router does not expose `/mcp` or execute tools. `mcp export` emits the
configured upstream MCP servers so the client can own tool execution. Per-model
`tool_mode` controls how caller-supplied tools reach a model: `native` forwards
OpenAI-style schemas, `prompted` only injects strict JSON tool-call instructions,
and `disabled` rejects tool requests for that model. For any enabled tool mode,
the router also normalizes strict JSON tool-call text from custom backends back
into OpenAI `tool_calls` when the requested tool name matches a caller-supplied
schema. If the same tool call fails with the same client-side tool error three
times in a row, the router returns a normal stop response instead of sending the
loop back to the model until the rate limit is exhausted.

## Routing strategies, in more depth

| Strategy | How it picks a model | Cost | Good for |
|---|---|---|---|
| `intent` | Embeds the prompt and each route's example utterances, routes to the closest match by cosine similarity | Loads a HuggingFace encoder on first use | Natural-language prompts where exact wording varies |
| `keyword` | Case-insensitive substring match against each route's literal keyword list | Free, instant | Deterministic rules, no ML dependency needed at runtime |
| `hybrid` | Finds overlapping configured routes, filters unavailable/oversized models, then scores within those candidates. If no route overlaps, it scores only generic models. | Free, instant | General traffic plus specialty routes without letting specialty models win unrelated prompts |
| `manual` | No matching at all — every prompt goes to `default_model` | Free | Getting started, or when you simply don't want dynamic routing |
| `scored` | Ranks all enabled configured models using runtime state and config metadata | Free | Generic `auto` routing without hand-maintaining routes |

If a client sends model `auto`, the configured strategy chooses the model. When
`default_model` is `auto`, `manual`, `keyword`, and `intent` can fall back to
scored selection if no usable explicit model is available. Runtime state is
stored in `smart_routing.state_file` and can be inspected/reset with
`router state` and `router reset-state`.

`hybrid` is the safest default for mixed general/specialty setups: route
utterances define candidate pools, and the runtime score chooses among the
matched models. A prompt with no route overlap is sent only to generic
candidates: models with `purpose: general` if any exist, otherwise the
configured `default_model` and models that are not route targets. When
`context_window` is set on a model, `hybrid` skips it for prompts estimated to
exceed that window.

Scoring is deliberately generic: the router never hardcodes particular model
names or tool stacks. It combines configured model metadata (`enabled`,
`priority`, `cost_weight`, `tier`, provider-locality) with observed health
(success rate, failures, latency, cooldowns). Projects that use
`llm-eval-router` should express their preferences in config rather than in
router code.

## Context budget and cache

`context.max_prompt_tokens` is disabled by default. When set, the router
estimates prompt size before provider calls. `overflow_strategy: reject`
returns a 400 for oversized prompts; `truncate` keeps system messages and the
most recent configured number of messages. Completion responses include
`X-Prompt-Tokens-Estimated` and `X-Context-Truncated` headers so clients and
logs can see the budget decision that was applied.

The response cache is disabled by default and only stores safe completed text
responses. Requests may include caller tools and prior tool-result messages;
the full normalized message history and tool definitions are part of the cache
key. Responses that ask the client to execute a tool are not cached, avoiding
replay of filesystem, shell, git, or other tool side effects. Streamed
completions are cached after the upstream stream finishes cleanly, then
replayed as SSE on later identical requests.

## Fallback behavior

Each model can have its own `fallbacks` entry: an ordered list of backup
models, and the HTTP status codes that should trigger moving to the next one
(429 - rate limited, 500/503 - upstream errors, by default). When a request
comes in for a model with a configured fallback chain, `llm-eval-router`
tries the primary model first; if it raises one of the trigger statuses, the
next model in the chain is tried automatically, and so on. The response
always reports which model actually served the request via `routed_model`
(HTTP API) or a printed notice (CLI).

## Endpoints (when running `serve`)

All requests/responses use one consistent, OpenAI-compatible shape.

**`POST /v1/chat/completions`**

Request:
```json
{
  "model": null,
  "messages": [{"role": "user", "content": "fix this python traceback"}],
  "stream": false
}
```
Set `model` to a configured model name to bypass routing; leave it `null`
to let the configured strategy choose.

Response:
```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1737654321,
  "model": "auto",
  "routed_model": "claude-sonnet",
  "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}
  ],
  "usage": {"prompt_tokens": 12, "completion_tokens": 48, "total_tokens": 60}
}
```

Set `"stream": true` for a `text/event-stream` response instead (the model
actually used is reported in the `X-Routed-Model` response header). The final
stream chunk includes `usage`; if the upstream provider omits token counts,
the router fills them with its local prompt/output estimate so clients still
have a compaction signal.

**`GET /v1/models`** — lists configured models (`id`, `provider`, `tier`).

**`GET /health`** — `{"status": "ok"}`.

## Security notes

- Prefer `env:VAR_NAME` over literal keys when running `models add` — the
  value is only ever read from the environment at request time and never
  touches disk.
- If you do store a literal key, `config.yaml` is written with owner-only
  permissions (`chmod 600`) on macOS/Linux. (This is a no-op on Windows,
  where the equivalent protection is your user account's file permissions —
  keep `env:` references there too if you can.)
- The CLI never prints a raw key back to you — `models list` always shows a
  masked form (`sk-a...9f2c`).

## Logging

Every `serve` run and every CLI command writes to a rotating human-readable
log file at `~/.llm-eval-router/router.log` (10MB x 5 backups) in addition
to the console, specifically so a lost or garbled terminal capture — a
wedged shell, a client whose shell integration drops output — never loses
the only copy of what actually happened server-side.

The same logging pipeline also writes a rotating structured JSONL event log
at `~/.llm-eval-router/router-events.jsonl`. Each line is a standalone JSON
object with `ts`, `level`, `logger`, `request_id`, `message`, and, for
workflow events, `event` plus structured `data`. This is the log to parse
with `jq`, import into SQLite, or feed into external debugging tools. It
records request workflows across all HTTP endpoints, not just completions,
and includes completion request/response payloads, normalized messages,
routing text, route/model scores, cache decisions, provider attempts,
fallback decisions, stream outcomes, validation failures, and token usage
correlation ids. Treat it as sensitive: prompts and model outputs may be
present by design.

Each HTTP request gets a short id (also returned as the `X-Request-Id`
response header), and that id is stamped onto every log line the request
triggers, including the model it was routed to, so you can grep the log for
one id and see the request path:

```
2026-09-18 13:12:48 INFO [req-3ea8a9f9] llm_eval_router.server: POST /v1/chat/completions - start
2026-09-18 13:12:48 INFO [req-3ea8a9f9] llm_eval_router.server: Routed to 'coder' (pinned=False, stream=False, tools=4)
2026-09-18 13:12:50 INFO [req-3ea8a9f9] llm_eval_router.server: POST /v1/chat/completions - 200 in 1820.4ms
```

Tool calls are returned to the client to execute, so tool-side logs live with
the client/tool host rather than in the router log.

Control verbosity, in order of precedence:

1. `--log-level DEBUG` / `--verbose` (`-v`) on the CLI, e.g.
   `llm-eval-router --verbose serve`.
2. `LLM_EVAL_ROUTER_LOG_LEVEL=DEBUG` in the environment.
3. `server.log_level` in `config.yaml` (default `INFO`).

The console level above controls what you see scroll by; the log *file*
always captures DEBUG regardless, so turning up verbosity after the fact
never loses anything that already happened. `server.log_file` in
`config.yaml` overrides where the file is written if you want it
somewhere other than `~/.llm-eval-router/router.log`; `server.event_log_file`
does the same for the JSONL event log.

## Development

```bash
uv sync --extra dev
uv run pytest
uv run llm-eval-router --help
```

Project layout:

```
src/llm_eval_router/
  __init__.py         # package version
  config.py           # pydantic models + YAML load/save + permission locking
  security.py         # API-key resolution (env: pointers) and masking
  router.py           # intent / keyword / manual model-selection strategies
  llm_client.py       # async litellm calls + fallback-chain walking
  logging_config.py   # console + rotating-file logging setup
  request_context.py  # per-request correlation id
  server.py           # FastAPI app: /v1/chat/completions, /v1/models, /health
  main.py             # typer CLI: init, serve, run, config/model/MCP commands
  mcp_gateway/         # MCP config import/test/debug helpers
tests/
  test_router.py         # unit tests for the keyword/manual routing logic
  test_logging_config.py # logging setup + request-id correlation
  test_cli_config.py     # non-interactive CLI configuration coverage
```

## License

MIT — see [LICENSE](LICENSE).
