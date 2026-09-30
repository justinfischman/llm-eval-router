# AGENTS.md

## Overview
`llm-eval-router` is a CLI tool and local proxy server that manages LLM traffic by routing prompts across configured backends, enforcing context budgets, caching responses, and handling automatic fallbacks.

## Operational Standards
- **Routing**: Configured globally (`routing_strategy`) and per-model. `auto` model is a special alias for scored/smart routing.
- **Fallbacks**: Managed via `fallbacks set` commands. Configurable by status code (429, 500, 503 default).
- **Configuration**: Managed primarily through CLI commands. Files are written to `~/.llm-eval-router/config.yaml`.
- **Async**: The proxy and `run` commands are fully async (`litellm.acompletion`).

## Development Shortcuts
- **Setup**: `uv sync --extra dev`
- **Run Tests**: `uv run pytest` or `./full-test-suite.sh`
- **Verify**: `llm-eval-router doctor`
- **Configuration**: Always prefer `env:VAR_NAME` over literal API keys for security.

## Important Gotchas
- **Logs**: Always check `~/.llm-eval-router/router.log` (human-readable) and `~/.llm-eval-router/router-events.jsonl` (structured) when debugging failures.
- **MCP**: The router does not execute tools itself. `mcp export` provides the configuration for clients to connect directly to tools.
- **State**: Runtime health state (cooldowns, success/fail counts) is in `~/.llm-eval-router/model-state.json`. Use `llm-eval-router router reset-state` if behavior becomes erratic.
- **Caching**: The cache is SQLite-based. It does NOT cache streaming or tool-call-heavy interactions.

## Post-Change Audit Checklist
- Run `uv run pytest`
- Run `./full-test-suite.sh`
- Ensure CLI commands retain help and validation schemas.
