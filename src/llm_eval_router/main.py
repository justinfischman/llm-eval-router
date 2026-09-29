"""llm-eval-router: a semantic-routing CLI proxy across multiple LLMs.

Run `llm-eval-router --help`, or `<command> --help` / `<group> <command> --help`,
for usage details on anything below.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import List, Optional

import click

import typer
from rich.console import Console
from rich.table import Table

from llm_eval_router import __version__
from llm_eval_router.client_config import ConfigDoctor, MCPExportStyle, mcp_client_config
from llm_eval_router.config import (
    CONFIG_FILE,
    Config,
    FallbackConfig,
    MCPConfig,
    MCPServerConfig,
    MCPTransport,
    ModelConfig,
    Provider,
    Purpose,
    RouteConfig,
    RoutingStrategy,
    Tier,
    ToolPolicyConfig,
    load_config,
    save_config,
)
from llm_eval_router.logging_config import configure_logging
from llm_eval_router.security import mask_secret

app = typer.Typer(
    help="A local semantic-routing proxy CLI: configure multiple LLM backends, "
    "route prompts to them by intent/keyword, and get automatic fallback on rate limits.",
    no_args_is_help=True,
)
models_app = typer.Typer(help="Add, list, and remove configured LLM backends.", no_args_is_help=True)
routes_app = typer.Typer(help="Configure semantic routes (intent/keyword mapping) and routing strategy.", no_args_is_help=True)
fallbacks_app = typer.Typer(help="Configure fallback chains for when a model errors out.", no_args_is_help=True)
config_app = typer.Typer(help="Inspect or tweak top-level settings.", no_args_is_help=True)
orchestrator_app = typer.Typer(
    help="Configure the built-in recursive orchestrator MCP tool.", no_args_is_help=True
)
mcp_app = typer.Typer(
    help="Manage client-owned MCP server definitions: import/export/test them without making the router run tools.",
    no_args_is_help=True,
)
tools_app = typer.Typer(
    help="Inspect legacy MCP tool-policy settings.", no_args_is_help=True
)
router_app = typer.Typer(help="Inspect and reset automatic-routing runtime state.", no_args_is_help=True)
cache_app = typer.Typer(help="Inspect and clear the safe response cache.", no_args_is_help=True)

app.add_typer(models_app, name="models")
app.add_typer(routes_app, name="routes")
app.add_typer(fallbacks_app, name="fallbacks")
app.add_typer(config_app, name="config")
app.add_typer(mcp_app, name="mcp")
app.add_typer(tools_app, name="tools")
app.add_typer(router_app, name="router")
app.add_typer(cache_app, name="cache")

console = Console()


def _parse_pairs(items: List[str], sep: str, label: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if sep not in item:
            console.print(f"[bold red]Malformed --{label} (expected K{sep}V): {item}[/bold red]")
            raise typer.Exit(1)
        key, value = item.split(sep, 1)
        key = key.strip()
        if not key:
            console.print(f"[bold red]Malformed --{label}: key must not be empty.[/bold red]")
            raise typer.Exit(1)
        out[key] = value.strip()
    return out


def _parse_retry_budget(items: List[str]) -> dict[str, int]:
    budgets: dict[str, int] = {}
    for tier, raw_value in _parse_pairs(items, "=", "retry-before-escalate").items():
        try:
            value = int(raw_value)
        except ValueError:
            console.print(
                f"[bold red]Retry budget for '{tier}' must be an integer: {raw_value}[/bold red]"
            )
            raise typer.Exit(1)
        if value < 0:
            console.print(f"[bold red]Retry budget for '{tier}' must be >= 0.[/bold red]")
            raise typer.Exit(1)
        budgets[tier] = value
    return budgets


def _parse_json_object(raw: Optional[str], label: str) -> Optional[dict[str, object]]:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        console.print(f"[bold red]{label} is not valid JSON: {exc}[/bold red]")
        raise typer.Exit(1)
    if not isinstance(parsed, dict):
        console.print(f"[bold red]{label} must be a JSON object.[/bold red]")
        raise typer.Exit(1)
    return dict(parsed)


def _save_config_checked(config: Config) -> None:
    try:
        checked = Config(**config.model_dump())
    except ValueError as exc:
        console.print(f"[bold red]Configuration would be invalid: {exc}[/bold red]")
        raise typer.Exit(1)
    save_config(checked)


def _format_optional(value: object) -> str:
    return "(none)" if value is None else str(value)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"llm-eval-router {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    version: Optional[bool] = typer.Option(
        None, "--version", callback=_version_callback, is_eager=True, help="Print the version and exit."
    ),
    log_level: Optional[str] = typer.Option(
        None,
        "--log-level",
        help="DEBUG, INFO, WARNING, ERROR or CRITICAL. Also settable via LLM_EVAL_ROUTER_LOG_LEVEL. "
        "Overrides config.yaml's server.log_level for this invocation.",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Shorthand for --log-level DEBUG."
    ),
) -> None:
    """llm-eval-router: semantic-routing CLI proxy across multiple LLMs."""
    # Every CLI invocation goes through here first, so this is the one place
    # that needs to configure logging - including for commands used to
    # debug a live problem (`mcp call`, `mcp test`) where the whole point
    # is having a durable log of what happened, not just what scrolled past
    # in the terminal. An explicit --log-level/--verbose here is stashed on
    # the context so `serve` (which otherwise prefers config.yaml's own
    # server.log_level) knows a CLI override should win instead.
    explicit_level = "DEBUG" if verbose else log_level
    ctx.obj = {"log_level_override": explicit_level}
    log_file = configure_logging(level=explicit_level)
    if explicit_level:
        console.print(f"[dim]Logging to {log_file}[/dim]")


# ---------------------------------------------------------------------------
# top-level commands
# ---------------------------------------------------------------------------


@app.command()
def init() -> None:
    """Create an empty config.yaml if one doesn't already exist."""
    if CONFIG_FILE.exists():
        console.print(f"[yellow]Config already exists at {CONFIG_FILE}[/yellow]")
        raise typer.Exit()
    save_config(Config())
    console.print(f"[bold green]Initialized config at {CONFIG_FILE}[/bold green]")


@app.command()
def doctor(
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print machine-readable diagnostics.",
    )
) -> None:
    """Check local readiness without contacting model providers or MCP servers."""
    cfg = load_config()
    diagnostics = ConfigDoctor(cfg, CONFIG_FILE.exists()).run()

    if json_output:
        console.print(json.dumps([item.__dict__ for item in diagnostics], indent=2))
    else:
        table = Table(title="Local readiness")
        table.add_column("Status")
        table.add_column("Check")
        table.add_column("Detail")
        styles = {"ok": "green", "warn": "yellow", "error": "red"}
        for item in diagnostics:
            table.add_row(
                f"[{styles[item.status]}]{item.status}[/{styles[item.status]}]",
                item.check,
                item.detail,
            )
        console.print(table)
        console.print("[dim]Connectivity checks live under `llm-eval-router mcp test`.[/dim]")

    if any(item.status == "error" for item in diagnostics):
        raise typer.Exit(1)


@app.command()
def serve(
    ctx: typer.Context,
    host: Optional[str] = typer.Option(None, help="Override the configured host."),
    port: Optional[int] = typer.Option(None, help="Override the configured port."),
) -> None:
    """Start the local OpenAI-compatible proxy server (blocking).

    Exposes POST /v1/chat/completions, GET /v1/models and GET /health.
    Every incoming prompt is routed to a model using the configured
    strategy, with automatic fallback on 429/500/503.
    """
    from llm_eval_router.server import run_server

    cfg = load_config()
    if not cfg.models:
        console.print("[bold red]No models configured yet.[/bold red] Run `llm-eval-router models add` first.")
        raise typer.Exit(1)
    if host:
        cfg.server.host = host
    if port:
        cfg.server.port = port

    # A --log-level/--verbose given on the top-level command wins; otherwise
    # config.yaml's server.log_level applies. run_server() re-configures
    # logging itself (force=True there) precisely so this override can take
    # effect even though `main()` already configured logging once above.
    override = (ctx.obj or {}).get("log_level_override")
    if override:
        cfg.server.log_level = override

    console.print(
        f"[bold]Starting proxy[/bold] on http://{cfg.server.host}:{cfg.server.port} "
        f"(routing strategy: [cyan]{cfg.routing_strategy.value}[/cyan])"
    )
    run_server(cfg)


@app.command()
def run(
    prompt: str = typer.Argument(..., help="The prompt to route and evaluate."),
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Bypass routing and force a specific configured model."
    ),
) -> None:
    """Run a single prompt once-off through the router, print the response, and exit.

    Uses the same routing + fallback logic as `serve`, without needing the
    server running — handy for quick checks or scripting.
    """
    from llm_eval_router import llm_client
    from llm_eval_router.context_budget import estimate_tokens
    from llm_eval_router.router import select_model

    cfg = load_config()
    if not cfg.models:
        console.print("[bold red]No models configured yet.[/bold red] Run `llm-eval-router models add` first.")
        raise typer.Exit(1)

    try:
        prompt_tokens = estimate_tokens([{"role": "user", "content": prompt}])
        model_name = model or select_model(prompt, cfg, prompt_tokens=prompt_tokens)
    except RuntimeError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(1)

    console.print(f"Routed to: [bold blue]{model_name}[/bold blue]")

    async def _go():
        return await llm_client.complete([{"role": "user", "content": prompt}], model_name, cfg)

    try:
        response, routed_model = asyncio.run(_go())
    except llm_client.NoModelsAvailableError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(1)

    if routed_model != model_name:
        console.print(f"[yellow]Primary model failed, fell back to: {routed_model}[/yellow]")
    console.print(f"\n[green]{response.choices[0].message.content}[/green]")


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


@models_app.command("add")
def models_add() -> None:
    """Interactively add (or update) a model backend."""
    cfg = load_config()
    console.print("[bold]Add a model[/bold]")

    name = typer.prompt("Name (unique, used elsewhere in config)")
    provider = typer.prompt(
        "Provider",
        type=click.Choice([p.value for p in Provider], case_sensitive=False),
    )
    litellm_model = typer.prompt(
        "litellm model string override (blank = automatic, recommended)", default="", show_default=False
    )
    console.print(
        "[dim]Tip: store 'env:YOUR_VAR_NAME' or 'cmd:your-keychain-lookup-command' instead of "
        "a raw key to keep secrets out of config.yaml.[/dim]"
    )
    api_key = typer.prompt("API key, or env:VAR_NAME (blank if not needed)", default="", show_default=False)
    api_base = typer.prompt("API base URL (blank for provider default)", default="", show_default=False)
    tier = typer.prompt(
        "Tier",
        type=click.Choice([t.value for t in Tier], case_sensitive=False),
        default=Tier.STANDARD.value,
    )

    model = ModelConfig(
        name=name,
        provider=provider,
        litellm_model=litellm_model or None,
        api_key=api_key or None,
        api_base=api_base or None,
        tier=tier,
    )
    cfg.models = [m for m in cfg.models if m.name != name] + [model]
    if cfg.default_model is None:
        cfg.default_model = name
    save_config(cfg)
    console.print(f"[bold green]Saved model '{name}'.[/bold green]")


@models_app.command("list")
def models_list() -> None:
    """List configured models."""
    cfg = load_config()
    if not cfg.models:
        console.print("No models configured. Run `llm-eval-router models add`.")
        raise typer.Exit()

    table = Table(title="Configured models")
    table.add_column("Name")
    table.add_column("Provider")
    table.add_column("litellm id")
    table.add_column("API key")
    table.add_column("Tier")
    table.add_column("Tools?")
    table.add_column("Purpose")
    table.add_column("Default?")
    for m in cfg.models:
        table.add_row(
            m.name,
            m.provider.value,
            m.litellm_id(),
            mask_secret(m.api_key),
            m.tier.value,
            "yes" if m.supports_tools else "no",
            m.purpose.value if m.purpose else "",
            "yes" if m.name == cfg.default_model else "",
        )
    console.print(table)


@models_app.command("remove")
def models_remove(name: str = typer.Argument(..., help="Name of the model to remove.")) -> None:
    """Remove a configured model."""
    cfg = load_config()
    if cfg.get_model(name) is None:
        console.print(f"[bold red]No such model: {name}[/bold red]")
        raise typer.Exit(1)
    cfg.models = [m for m in cfg.models if m.name != name]
    if cfg.default_model == name:
        cfg.default_model = cfg.models[0].name if cfg.models else None
    save_config(cfg)
    console.print(f"[bold green]Removed model '{name}'.[/bold green]")


@models_app.command("set-caps")
def models_set_caps(
    name: str = typer.Argument(..., help="Name of the model to update."),
    supports_tools: Optional[bool] = typer.Option(
        None,
        "--supports-tools/--no-supports-tools",
        help="Whether this model can handle tool/function calling. When false, MCP "
        "tools are never offered to it.",
    ),
    purpose: Optional[Purpose] = typer.Option(
        None,
        "--purpose",
        help="Specialisation: general, tool_exec, summarize or memory.",
    ),
    clear_purpose: bool = typer.Option(
        False, "--clear-purpose", help="Remove any purpose currently set on the model."
    ),
) -> None:
    """Declare a model's capabilities — what it can do, and what it is for.

    These flags are authoritative: no runtime capability probing happens, so a
    model that chokes on tool schemas must be marked `--no-supports-tools`
    explicitly.
    """
    cfg = load_config()
    model = cfg.get_model(name)
    if model is None:
        console.print(f"[bold red]No such model: {name}[/bold red]")
        raise typer.Exit(1)
    if supports_tools is None and purpose is None and not clear_purpose:
        console.print("[yellow]Nothing to change — pass --supports-tools / --purpose.[/yellow]")
        raise typer.Exit(1)
    if purpose is not None and clear_purpose:
        console.print("[bold red]--purpose and --clear-purpose are mutually exclusive.[/bold red]")
        raise typer.Exit(1)

    if supports_tools is not None:
        model.supports_tools = supports_tools
    if clear_purpose:
        model.purpose = None
    elif purpose is not None:
        model.purpose = purpose

    save_config(cfg)
    console.print(
        f"[bold green]{model.name}: supports_tools={model.supports_tools}, "
        f"purpose={model.purpose.value if model.purpose else '(none)'}[/bold green]"
    )


@models_app.command("configure")
def models_configure(
    name: str = typer.Argument(..., help="Name of the existing model to update."),
    provider: Optional[Provider] = typer.Option(
        None,
        "--provider",
        help="Provider used by litellm. Choices: openai, anthropic, ollama, "
        "openrouter, azure, gemini, vertex_ai, huggingface, cohere, mistral.",
    ),
    litellm_model: Optional[str] = typer.Option(
        None,
        "--litellm-model",
        help="Exact litellm model id. Omit or clear to derive it from provider/name.",
    ),
    clear_litellm_model: bool = typer.Option(
        False, "--clear-litellm-model", help="Remove the litellm model override."
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        help="API key value or pointer. Prefer env:VAR or cmd:<command>; literal secrets are stored in config.yaml.",
    ),
    clear_api_key: bool = typer.Option(False, "--clear-api-key", help="Remove the API key setting."),
    api_base: Optional[str] = typer.Option(
        None, "--api-base", help="Provider base URL, for local or compatible endpoints."
    ),
    clear_api_base: bool = typer.Option(False, "--clear-api-base", help="Remove the API base URL."),
    tier: Optional[Tier] = typer.Option(
        None, "--tier", help="Display classification label for routing and UI output."
    ),
    supports_tools: Optional[bool] = typer.Option(
        None,
        "--supports-tools/--no-supports-tools",
        help="Whether this model can handle tool/function schemas. False means MCP tools are never offered.",
    ),
    purpose: Optional[Purpose] = typer.Option(
        None,
        "--purpose",
        help="Runtime specialisation. Choices: general, tool_exec, summarize, memory.",
    ),
    clear_purpose: bool = typer.Option(False, "--clear-purpose", help="Remove the model purpose."),
    escalation_tier: Optional[str] = typer.Option(
        None,
        "--escalation-tier",
        help="Free-form tier label used by orchestrator retry budgets, e.g. 0.6b or 14b.",
    ),
    clear_escalation_tier: bool = typer.Option(
        False, "--clear-escalation-tier", help="Remove the orchestrator escalation tier label."
    ),
    extra_params: Optional[str] = typer.Option(
        None,
        "--extra-params",
        help='JSON object merged into each litellm call, e.g. \'{"temperature": 0.2}\'.',
    ),
    clear_extra_params: bool = typer.Option(
        False, "--clear-extra-params", help="Remove all provider-specific extra params."
    ),
    rate_limit_per_minute: Optional[int] = typer.Option(
        None,
        "--rate-limit-per-minute",
        min=1,
        help="Per-client requests/minute limit for this model. Omit to inherit the server default.",
    ),
    clear_rate_limit: bool = typer.Option(
        False, "--clear-rate-limit", help="Remove this model's per-minute rate limit override."
    ),
    enabled: Optional[bool] = typer.Option(None, "--enabled/--disabled", help="Whether automatic routing may use this model."),
    priority: Optional[float] = typer.Option(None, "--priority", help="Config-driven score bonus for automatic routing."),
    cost_weight: Optional[float] = typer.Option(None, "--cost-weight", help="Config-driven score adjustment for automatic routing."),
    context_window: Optional[int] = typer.Option(None, "--context-window", min=1, help="Optional model context-window metadata."),
    clear_context_window: bool = typer.Option(False, "--clear-context-window", help="Remove context-window metadata."),
    tags: Optional[str] = typer.Option(None, "--tags", help="Comma-separated free-form model tags."),
    clear_tags: bool = typer.Option(False, "--clear-tags", help="Remove all model tags."),
) -> None:
    """Update any runtime setting on an existing model.

    This is the non-interactive counterpart to `models add`: use it when a
    script or deployment needs to set fields precisely without editing YAML.
    """
    cfg = load_config()
    model = cfg.get_model(name)
    if model is None:
        console.print(f"[bold red]No such model: {name}[/bold red]")
        raise typer.Exit(1)

    if clear_litellm_model and litellm_model is not None:
        console.print("[bold red]--litellm-model and --clear-litellm-model are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_api_key and api_key is not None:
        console.print("[bold red]--api-key and --clear-api-key are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_api_base and api_base is not None:
        console.print("[bold red]--api-base and --clear-api-base are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_purpose and purpose is not None:
        console.print("[bold red]--purpose and --clear-purpose are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_escalation_tier and escalation_tier is not None:
        console.print("[bold red]--escalation-tier and --clear-escalation-tier are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_extra_params and extra_params is not None:
        console.print("[bold red]--extra-params and --clear-extra-params are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_rate_limit and rate_limit_per_minute is not None:
        console.print("[bold red]--rate-limit-per-minute and --clear-rate-limit are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_context_window and context_window is not None:
        console.print("[bold red]--context-window and --clear-context-window are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_tags and tags is not None:
        console.print("[bold red]--tags and --clear-tags are mutually exclusive.[/bold red]")
        raise typer.Exit(1)

    parsed_extra_params = _parse_json_object(extra_params, "--extra-params")

    if provider is not None:
        model.provider = provider
    if clear_litellm_model:
        model.litellm_model = None
    elif litellm_model is not None:
        model.litellm_model = litellm_model
    if clear_api_key:
        model.api_key = None
    elif api_key is not None:
        model.api_key = api_key
    if clear_api_base:
        model.api_base = None
    elif api_base is not None:
        model.api_base = api_base
    if tier is not None:
        model.tier = tier
    if supports_tools is not None:
        model.supports_tools = supports_tools
    if clear_purpose:
        model.purpose = None
    elif purpose is not None:
        model.purpose = purpose
    if clear_escalation_tier:
        model.escalation_tier = None
    elif escalation_tier is not None:
        model.escalation_tier = escalation_tier
    if clear_extra_params:
        model.extra_params = {}
    elif parsed_extra_params is not None:
        model.extra_params = parsed_extra_params
    if clear_rate_limit:
        model.rate_limit_per_minute = None
    elif rate_limit_per_minute is not None:
        model.rate_limit_per_minute = rate_limit_per_minute
    if enabled is not None:
        model.enabled = enabled
    if priority is not None:
        model.priority = priority
    if cost_weight is not None:
        model.cost_weight = cost_weight
    if clear_context_window:
        model.context_window = None
    elif context_window is not None:
        model.context_window = context_window
    if clear_tags:
        model.tags = []
    elif tags is not None:
        model.tags = [tag.strip() for tag in tags.split(",") if tag.strip()]

    _save_config_checked(cfg)
    console.print(f"[bold green]Updated model '{model.name}'.[/bold green]")


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------


@routes_app.command("strategy")
def routes_strategy(
    value: Optional[RoutingStrategy] = typer.Argument(
        None, help="One of: intent, keyword, hybrid, manual, scored. Omit to print the current strategy."
    )
) -> None:
    """Get or set the global routing strategy."""
    cfg = load_config()
    if value is None:
        console.print(f"Current strategy: [cyan]{cfg.routing_strategy.value}[/cyan]")
        raise typer.Exit()
    cfg.routing_strategy = value
    save_config(cfg)
    console.print(f"[bold green]Routing strategy set to '{value.value}'.[/bold green]")


@routes_app.command("add")
def routes_add() -> None:
    """Interactively add (or update) a route.

    For 'intent' strategy, enter a few example phrases. For 'keyword',
    enter the literal keywords/substrings to match against incoming prompts.
    """
    cfg = load_config()
    if not cfg.models:
        console.print("[bold red]Add at least one model first: llm-eval-router models add[/bold red]")
        raise typer.Exit(1)

    name = typer.prompt("Route name (e.g. 'code', 'creative-writing')")
    console.print(f"Enter example phrases/keywords (strategy: {cfg.routing_strategy.value}).")
    console.print("One per line. Empty line to finish.")
    utterances: List[str] = []
    while True:
        line = typer.prompt("  -", default="", show_default=False)
        if not line:
            break
        utterances.append(line)

    model_names = [m.name for m in cfg.models]
    target_model = typer.prompt(f"Target model ({', '.join(model_names)})")
    if target_model not in model_names:
        console.print(f"[bold red]Unknown model: {target_model}[/bold red]")
        raise typer.Exit(1)

    route = RouteConfig(name=name, utterances=utterances, model=target_model)
    cfg.routes = [r for r in cfg.routes if r.name != name] + [route]
    save_config(cfg)
    console.print(f"[bold green]Saved route '{name}' -> '{target_model}'.[/bold green]")


@routes_app.command("list")
def routes_list() -> None:
    """List configured routes."""
    cfg = load_config()
    if not cfg.routes:
        console.print("No routes configured.")
        raise typer.Exit()
    table = Table(title=f"Routes (strategy: {cfg.routing_strategy.value})")
    table.add_column("Name")
    table.add_column("Model")
    table.add_column("Utterances / keywords")
    for r in cfg.routes:
        table.add_row(r.name, r.model, ", ".join(r.utterances))
    console.print(table)


@routes_app.command("remove")
def routes_remove(name: str = typer.Argument(..., help="Name of the route to remove.")) -> None:
    """Remove a configured route."""
    cfg = load_config()
    cfg.routes = [r for r in cfg.routes if r.name != name]
    save_config(cfg)
    console.print(f"[bold green]Removed route '{name}' (if it existed).[/bold green]")


# ---------------------------------------------------------------------------
# fallbacks
# ---------------------------------------------------------------------------


@fallbacks_app.command("set")
def fallbacks_set(
    model: str = typer.Argument(..., help="Primary model name."),
    fallback: List[str] = typer.Option(
        [], "--fallback", "-f", help="Fallback model name; repeat for multiple, tried in the order given."
    ),
    trigger_status: List[int] = typer.Option(
        [429, 500, 503], "--trigger-status", help="HTTP status codes that should trigger falling back."
    ),
) -> None:
    """Configure the fallback chain for a model, e.g. on 429 rate-limit errors."""
    cfg = load_config()
    if cfg.get_model(model) is None:
        console.print(f"[bold red]Unknown model: {model}[/bold red]")
        raise typer.Exit(1)
    for f in fallback:
        if cfg.get_model(f) is None:
            console.print(f"[bold red]Unknown fallback model: {f}[/bold red]")
            raise typer.Exit(1)

    fb = FallbackConfig(model=model, fallback_models=fallback, trigger_on_status=trigger_status)
    cfg.fallbacks = [f for f in cfg.fallbacks if f.model != model] + [fb]
    save_config(cfg)
    console.print(f"[bold green]{model} -> {' -> '.join(fallback) or '(none)'} on {trigger_status}[/bold green]")


@fallbacks_app.command("list")
def fallbacks_list() -> None:
    """List configured fallback chains."""
    cfg = load_config()
    if not cfg.fallbacks:
        console.print("No fallbacks configured.")
        raise typer.Exit()
    table = Table(title="Fallback chains")
    table.add_column("Model")
    table.add_column("Falls back to")
    table.add_column("Trigger status codes")
    for f in cfg.fallbacks:
        table.add_row(f.model, " -> ".join(f.fallback_models), ", ".join(map(str, f.trigger_on_status)))
    console.print(table)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


@config_app.command("show")
def config_show() -> None:
    """Print the config file location and its contents."""
    console.print(f"Config file: [bold]{CONFIG_FILE}[/bold]\n")
    if CONFIG_FILE.exists():
        console.print(CONFIG_FILE.read_text())
    else:
        console.print("[yellow](not yet created — run `llm-eval-router init`)[/yellow]")


@config_app.command("set-default")
def config_set_default(
    model: str = typer.Argument(..., help="Model name to use as the default / manual-strategy model, or 'auto'.")
) -> None:
    """Set the default model (used by the 'manual' strategy and as a last resort)."""
    cfg = load_config()
    if model != "auto" and cfg.get_model(model) is None:
        console.print(f"[bold red]Unknown model: {model}[/bold red]")
        raise typer.Exit(1)
    cfg.default_model = model
    save_config(cfg)
    console.print(f"[bold green]Default model set to '{model}'.[/bold green]")


@config_app.command("encoder")
def config_encoder(
    value: Optional[str] = typer.Argument(
        None,
        help="HuggingFace encoder id for intent routing. Omit to show the current value.",
    )
) -> None:
    """Get or set the embedding encoder used by the `intent` routing strategy."""
    cfg = load_config()
    if value is None:
        console.print(f"Encoder: [cyan]{cfg.encoder}[/cyan]")
        raise typer.Exit()
    cfg.encoder = value
    _save_config_checked(cfg)
    console.print(f"[bold green]Encoder set to '{value}'.[/bold green]")


@config_app.command("server")
def config_server(
    host: Optional[str] = typer.Option(
        None, "--host", help="Host interface for `serve`, e.g. 127.0.0.1 or 0.0.0.0."
    ),
    port: Optional[int] = typer.Option(None, "--port", min=1, max=65535, help="TCP port for `serve`."),
    default_rate_limit_per_minute: Optional[int] = typer.Option(
        None,
        "--default-rate-limit-per-minute",
        min=1,
        help="Server-wide requests/minute per client address; per-model limits may be stricter.",
    ),
    log_level: Optional[str] = typer.Option(
        None,
        "--log-level",
        help="Console log level for `serve`: DEBUG, INFO, WARNING, ERROR or CRITICAL.",
    ),
    log_file: Optional[str] = typer.Option(
        None, "--log-file", help="Path to the rotating router log file."
    ),
    clear_log_file: bool = typer.Option(
        False, "--clear-log-file", help="Use the default log file path again."
    ),
    event_log_file: Optional[str] = typer.Option(
        None, "--event-log-file", help="Path to the rotating JSONL event log file."
    ),
    clear_event_log_file: bool = typer.Option(
        False, "--clear-event-log-file", help="Use the default JSONL event log path again."
    ),
) -> None:
    """Show or update HTTP server settings used by `llm-eval-router serve`."""
    cfg = load_config()
    if (
        host is None
        and port is None
        and default_rate_limit_per_minute is None
        and log_level is None
        and log_file is None
        and not clear_log_file
        and event_log_file is None
        and not clear_event_log_file
    ):
        table = Table(title="Server settings")
        table.add_column("Field")
        table.add_column("Value")
        table.add_row("host", cfg.server.host)
        table.add_row("port", str(cfg.server.port))
        table.add_row("default_rate_limit_per_minute", str(cfg.server.default_rate_limit_per_minute))
        table.add_row("log_level", cfg.server.log_level)
        table.add_row("log_file", _format_optional(cfg.server.log_file))
        table.add_row("event_log_file", _format_optional(cfg.server.event_log_file))
        console.print(table)
        raise typer.Exit()

    if clear_log_file and log_file is not None:
        console.print("[bold red]--log-file and --clear-log-file are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_event_log_file and event_log_file is not None:
        console.print("[bold red]--event-log-file and --clear-event-log-file are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if log_level is not None:
        normalized = log_level.upper()
        if normalized not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            console.print("[bold red]--log-level must be DEBUG, INFO, WARNING, ERROR or CRITICAL.[/bold red]")
            raise typer.Exit(1)
        cfg.server.log_level = normalized
    if host is not None:
        cfg.server.host = host
    if port is not None:
        cfg.server.port = port
    if default_rate_limit_per_minute is not None:
        cfg.server.default_rate_limit_per_minute = default_rate_limit_per_minute
    if clear_log_file:
        cfg.server.log_file = None
    elif log_file is not None:
        cfg.server.log_file = log_file
    if clear_event_log_file:
        cfg.server.event_log_file = None
    elif event_log_file is not None:
        cfg.server.event_log_file = event_log_file

    _save_config_checked(cfg)
    console.print("[bold green]Server settings updated.[/bold green]")


@config_app.command("smart-routing")
def config_smart_routing(
    enabled: Optional[bool] = typer.Option(None, "--enabled/--disabled", help="Enable runtime-aware automatic routing."),
    state_file: Optional[str] = typer.Option(None, "--state-file", help="Path to model runtime state JSON."),
    failure_cooldown_seconds: Optional[int] = typer.Option(None, "--failure-cooldown-seconds", min=1),
    retry_after_max_seconds: Optional[int] = typer.Option(None, "--retry-after-max-seconds", min=1),
    local_bonus: Optional[float] = typer.Option(None, "--local-bonus"),
    free_bonus: Optional[float] = typer.Option(None, "--free-bonus"),
    success_weight: Optional[float] = typer.Option(None, "--success-weight"),
    latency_weight: Optional[float] = typer.Option(None, "--latency-weight"),
    failure_penalty: Optional[float] = typer.Option(None, "--failure-penalty"),
) -> None:
    """Show or update generic runtime-aware routing settings."""
    cfg = load_config()
    smart = cfg.smart_routing
    if all(
        value is None
        for value in [
            enabled,
            state_file,
            failure_cooldown_seconds,
            retry_after_max_seconds,
            local_bonus,
            free_bonus,
            success_weight,
            latency_weight,
            failure_penalty,
        ]
    ):
        table = Table(title="Smart routing settings")
        table.add_column("Field")
        table.add_column("Value")
        for field in [
            "enabled",
            "state_file",
            "failure_cooldown_seconds",
            "retry_after_max_seconds",
            "local_bonus",
            "free_bonus",
            "success_weight",
            "latency_weight",
            "failure_penalty",
        ]:
            table.add_row(field, str(getattr(smart, field)))
        console.print(table)
        raise typer.Exit()

    if enabled is not None:
        smart.enabled = enabled
    if state_file is not None:
        smart.state_file = state_file
    if failure_cooldown_seconds is not None:
        smart.failure_cooldown_seconds = failure_cooldown_seconds
    if retry_after_max_seconds is not None:
        smart.retry_after_max_seconds = retry_after_max_seconds
    if local_bonus is not None:
        smart.local_bonus = local_bonus
    if free_bonus is not None:
        smart.free_bonus = free_bonus
    if success_weight is not None:
        smart.success_weight = success_weight
    if latency_weight is not None:
        smart.latency_weight = latency_weight
    if failure_penalty is not None:
        smart.failure_penalty = failure_penalty

    _save_config_checked(cfg)
    console.print("[bold green]Smart routing settings updated.[/bold green]")


@config_app.command("cache")
def config_cache(
    enabled: Optional[bool] = typer.Option(None, "--enabled/--disabled", help="Enable safe response caching."),
    path: Optional[str] = typer.Option(None, "--path", help="SQLite cache path."),
    ttl_seconds: Optional[int] = typer.Option(None, "--ttl-seconds", min=1),
) -> None:
    """Show or update safe response-cache settings."""
    cfg = load_config()
    cache = cfg.cache
    if enabled is None and path is None and ttl_seconds is None:
        table = Table(title="Response cache settings")
        table.add_column("Field")
        table.add_column("Value")
        table.add_row("enabled", str(cache.enabled))
        table.add_row("path", cache.path)
        table.add_row("ttl_seconds", str(cache.ttl_seconds))
        console.print(table)
        raise typer.Exit()

    if enabled is not None:
        cache.enabled = enabled
    if path is not None:
        cache.path = path
    if ttl_seconds is not None:
        cache.ttl_seconds = ttl_seconds
    _save_config_checked(cfg)
    console.print("[bold green]Response cache settings updated.[/bold green]")


@config_app.command("context")
def config_context(
    max_prompt_tokens: Optional[int] = typer.Option(None, "--max-prompt-tokens", min=1),
    clear_max_prompt_tokens: bool = typer.Option(False, "--clear-max-prompt-tokens"),
    overflow_strategy: Optional[str] = typer.Option(None, "--overflow-strategy", help="reject or truncate."),
    preserve_system: Optional[bool] = typer.Option(None, "--preserve-system/--drop-system"),
    preserve_recent_messages: Optional[int] = typer.Option(None, "--preserve-recent-messages", min=1),
) -> None:
    """Show or update generic prompt-budget settings."""
    cfg = load_config()
    context = cfg.context
    if (
        max_prompt_tokens is None
        and not clear_max_prompt_tokens
        and overflow_strategy is None
        and preserve_system is None
        and preserve_recent_messages is None
    ):
        table = Table(title="Context budget settings")
        table.add_column("Field")
        table.add_column("Value")
        table.add_row("max_prompt_tokens", str(context.max_prompt_tokens))
        table.add_row("overflow_strategy", context.overflow_strategy)
        table.add_row("preserve_system", str(context.preserve_system))
        table.add_row("preserve_recent_messages", str(context.preserve_recent_messages))
        console.print(table)
        raise typer.Exit()
    if clear_max_prompt_tokens and max_prompt_tokens is not None:
        console.print("[bold red]--max-prompt-tokens and --clear-max-prompt-tokens are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if overflow_strategy is not None and overflow_strategy not in {"reject", "truncate"}:
        console.print("[bold red]--overflow-strategy must be reject or truncate.[/bold red]")
        raise typer.Exit(1)

    if clear_max_prompt_tokens:
        context.max_prompt_tokens = None
    elif max_prompt_tokens is not None:
        context.max_prompt_tokens = max_prompt_tokens
    if overflow_strategy is not None:
        context.overflow_strategy = overflow_strategy
    if preserve_system is not None:
        context.preserve_system = preserve_system
    if preserve_recent_messages is not None:
        context.preserve_recent_messages = preserve_recent_messages
    _save_config_checked(cfg)
    console.print("[bold green]Context budget settings updated.[/bold green]")


@router_app.command("state")
def router_state() -> None:
    """Show automatic-routing runtime state."""
    from llm_eval_router.model_state import ModelStateStore

    cfg = load_config()
    table = Table(title="Model runtime state")
    for column in ["Model", "Successes", "Failures", "Avg latency ms", "Tokens", "Cooldown until", "Last error"]:
        table.add_column(column)
    for name, state in ModelStateStore(cfg).all().items():
        table.add_row(
            name,
            str(state.successes),
            str(state.failures),
            f"{state.average_latency_ms:.1f}",
            str(state.total_tokens),
            str(state.cooldown_until),
            state.last_error or "",
        )
    console.print(table)


@router_app.command("reset-state")
def router_reset_state(model: Optional[str] = typer.Option(None, "--model", help="Only reset this model.")) -> None:
    """Reset automatic-routing runtime state."""
    from llm_eval_router.model_state import ModelStateStore

    ModelStateStore(load_config()).reset(model)
    console.print("[bold green]Router state reset.[/bold green]")


@cache_app.command("stats")
def cache_stats() -> None:
    """Show response-cache stats."""
    from llm_eval_router.response_cache import ResponseCache

    stats = ResponseCache(load_config()).stats()
    table = Table(title="Response cache stats")
    table.add_column("Field")
    table.add_column("Value")
    for key, value in stats.items():
        table.add_row(str(key), str(value))
    console.print(table)


@cache_app.command("clear")
def cache_clear() -> None:
    """Clear the response cache."""
    from llm_eval_router.response_cache import ResponseCache

    removed = ResponseCache(load_config()).clear()
    console.print(f"[bold green]Removed {removed} cached response(s).[/bold green]")


# ---------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------


@orchestrator_app.command("show")
def orchestrator_show() -> None:
    """Show the full recursive orchestrator configuration."""
    cfg = load_config()
    orch = cfg.orchestrator

    table = Table(title="Orchestrator settings")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("enabled", str(orch.enabled))
    table.add_row("model", _format_optional(orch.model))
    table.add_row("max_depth", str(orch.max_depth))
    table.add_row("status_field", orch.status_field)
    table.add_row("retry_before_escalate", json.dumps(orch.retry_before_escalate, sort_keys=True))
    table.add_row("memory_server", orch.memory_server)
    table.add_row("memory.entity_type_task", orch.memory.entity_type_task)
    table.add_row("memory.entity_type_file", orch.memory.entity_type_file)
    table.add_row("memory.relation_parent_child", orch.memory.relation_parent_child)
    table.add_row("memory.relation_modifies", orch.memory.relation_modifies)
    table.add_row("memory.relation_invalidates", orch.memory.relation_invalidates)
    table.add_row("lock.backend", orch.lock.backend)
    table.add_row("lock.path", orch.lock.path)
    table.add_row("lock.scope", orch.lock.scope)
    table.add_row("lock.timeout_seconds", str(orch.lock.timeout_seconds))
    table.add_row("lock.stale_after_seconds", str(orch.lock.stale_after_seconds))
    console.print(table)


@orchestrator_app.command("configure")
def orchestrator_configure(
    enabled: Optional[bool] = typer.Option(
        None,
        "--enabled/--disabled",
        help="Master switch for the orchestrator tool. Enabled requires --model and a configured memory server.",
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="Configured model name that plans the next step."
    ),
    clear_model: bool = typer.Option(False, "--clear-model", help="Unset the planner model."),
    max_depth: Optional[int] = typer.Option(
        None,
        "--max-depth",
        min=1,
        help="Maximum recursive escalation depth before the orchestrator gives up.",
    ),
    status_field: Optional[str] = typer.Option(
        None,
        "--status-field",
        help="Structured response field specialists use for ok/escalation status.",
    ),
    retry_before_escalate: List[str] = typer.Option(
        [],
        "--retry-before-escalate",
        help="Retry budget as TIER=COUNT, keyed by model escalation_tier. Repeat for several.",
    ),
    clear_retry_before_escalate: bool = typer.Option(
        False, "--clear-retry-before-escalate", help="Remove all retry-budget entries."
    ),
    memory_server: Optional[str] = typer.Option(
        None, "--memory-server", help="Configured MCP server name used for task-tree memory."
    ),
    entity_type_task: Optional[str] = typer.Option(
        None, "--entity-type-task", help="Memory entity type for task nodes."
    ),
    entity_type_file: Optional[str] = typer.Option(
        None, "--entity-type-file", help="Memory entity type for file manifest entries."
    ),
    relation_parent_child: Optional[str] = typer.Option(
        None, "--relation-parent-child", help="Memory relation type from parent task to child task."
    ),
    relation_modifies: Optional[str] = typer.Option(
        None, "--relation-modifies", help="Memory relation type from task/file to modified file."
    ),
    relation_invalidates: Optional[str] = typer.Option(
        None, "--relation-invalidates", help="Memory relation type from changed file to stale dependent."
    ),
    lock_backend: Optional[str] = typer.Option(
        None, "--lock-backend", help="Lock backend. Currently only: file."
    ),
    lock_path: Optional[str] = typer.Option(
        None, "--lock-path", help="Directory where orchestrator lock files are stored."
    ),
    lock_scope: Optional[str] = typer.Option(
        None, "--lock-scope", help="Lock scope. Choices: per_root_task, global."
    ),
    lock_timeout_seconds: Optional[float] = typer.Option(
        None, "--lock-timeout-seconds", min=0.1, help="Seconds to wait for a lock."
    ),
    lock_stale_after_seconds: Optional[float] = typer.Option(
        None,
        "--lock-stale-after-seconds",
        min=1.0,
        help="Age in seconds after which an abandoned lock file may be reclaimed.",
    ),
) -> None:
    """Update settings for the built-in `orchestrator.orchestrate` MCP tool.

    The orchestrator is served as a stdio MCP server by
    `python -m llm_eval_router.orchestrator.server`, then made available to
    models through the normal MCP gateway and tool-policy system.
    """
    cfg = load_config()
    orch = cfg.orchestrator

    if clear_model and model is not None:
        console.print("[bold red]--model and --clear-model are mutually exclusive.[/bold red]")
        raise typer.Exit(1)
    if clear_retry_before_escalate and retry_before_escalate:
        console.print(
            "[bold red]--retry-before-escalate and --clear-retry-before-escalate are mutually exclusive.[/bold red]"
        )
        raise typer.Exit(1)
    if model is not None and cfg.get_model(model) is None:
        console.print(f"[bold red]Unknown planner model: {model}[/bold red]")
        raise typer.Exit(1)
    if memory_server is not None and cfg.mcp.get_server(memory_server) is None:
        console.print(f"[bold red]Unknown MCP memory server: {memory_server}[/bold red]")
        raise typer.Exit(1)
    if lock_backend is not None and lock_backend != "file":
        console.print("[bold red]--lock-backend currently only supports 'file'.[/bold red]")
        raise typer.Exit(1)
    if lock_scope is not None and lock_scope not in {"per_root_task", "global"}:
        console.print("[bold red]--lock-scope must be per_root_task or global.[/bold red]")
        raise typer.Exit(1)

    if enabled is not None:
        orch.enabled = enabled
    if clear_model:
        orch.model = None
    elif model is not None:
        orch.model = model
    if max_depth is not None:
        orch.max_depth = max_depth
    if status_field is not None:
        orch.status_field = status_field
    if clear_retry_before_escalate:
        orch.retry_before_escalate = {}
    elif retry_before_escalate:
        orch.retry_before_escalate = _parse_retry_budget(retry_before_escalate)
    if memory_server is not None:
        orch.memory_server = memory_server
    if entity_type_task is not None:
        orch.memory.entity_type_task = entity_type_task
    if entity_type_file is not None:
        orch.memory.entity_type_file = entity_type_file
    if relation_parent_child is not None:
        orch.memory.relation_parent_child = relation_parent_child
    if relation_modifies is not None:
        orch.memory.relation_modifies = relation_modifies
    if relation_invalidates is not None:
        orch.memory.relation_invalidates = relation_invalidates
    if lock_backend is not None:
        orch.lock.backend = "file"
    if lock_path is not None:
        orch.lock.path = lock_path
    if lock_scope is not None:
        orch.lock.scope = lock_scope
    if lock_timeout_seconds is not None:
        orch.lock.timeout_seconds = lock_timeout_seconds
    if lock_stale_after_seconds is not None:
        orch.lock.stale_after_seconds = lock_stale_after_seconds

    _save_config_checked(cfg)
    console.print("[bold green]Orchestrator settings updated.[/bold green]")


# ---------------------------------------------------------------------------
# mcp
# ---------------------------------------------------------------------------


def _connect_servers(servers: List[MCPServerConfig], mcp_cfg: MCPConfig):
    """Connect to `servers` once and return (statuses, tools).

    The gateway is started and closed inside a single ``asyncio.run`` because
    its sessions are bound to the loop that opened them.
    """
    from llm_eval_router.mcp_gateway.gateway import MCPGateway

    probe_cfg = mcp_cfg.model_copy(update={"servers": servers, "enabled": True})

    async def _go():
        gateway = MCPGateway(probe_cfg)
        try:
            statuses = await gateway.start()
            return statuses, gateway.tools()
        finally:
            await gateway.aclose()

    return asyncio.run(_go())


def _require_mcp_servers(cfg: Config) -> None:
    if not cfg.mcp.servers:
        console.print(
            "[bold red]No MCP servers configured.[/bold red] "
            "Run `llm-eval-router mcp import` or `llm-eval-router mcp add`."
        )
        raise typer.Exit(1)


@mcp_app.command("configure")
def mcp_configure(
    enabled: Optional[bool] = typer.Option(
        None,
        "--enabled/--disabled",
        help="Whether MCP server definitions should be exported for clients.",
    ),
    expose_endpoint: Optional[bool] = typer.Option(
        None,
        "--expose-endpoint/--hide-endpoint",
        help="Deprecated compatibility setting. `serve` no longer exposes /mcp.",
    ),
    connect_timeout: Optional[float] = typer.Option(
        None,
        "--connect-timeout",
        min=0.1,
        help="Seconds to wait while connecting each upstream MCP server at startup.",
    ),
    max_tool_result_chars: Optional[int] = typer.Option(
        None,
        "--max-tool-result-chars",
        min=1,
        help="Deprecated compatibility setting. Tool results are handled by the client.",
    ),
) -> None:
    """Show or update MCP client-config settings.

    Individual upstream servers are managed with `mcp add`, `mcp import`,
    `mcp enable`, and `mcp disable`.
    """
    cfg = load_config()
    if (
        enabled is None
        and expose_endpoint is None
        and connect_timeout is None
        and max_tool_result_chars is None
    ):
        table = Table(title="MCP client-config settings")
        table.add_column("Field")
        table.add_column("Value")
        table.add_row("enabled", str(cfg.mcp.enabled))
        table.add_row("expose_endpoint", str(cfg.mcp.expose_endpoint))
        table.add_row("connect_timeout", str(cfg.mcp.connect_timeout))
        table.add_row("max_tool_result_chars", str(cfg.mcp.max_tool_result_chars))
        console.print(table)
        raise typer.Exit()

    if enabled is not None:
        cfg.mcp.enabled = enabled
    if expose_endpoint is not None:
        cfg.mcp.expose_endpoint = expose_endpoint
    if connect_timeout is not None:
        cfg.mcp.connect_timeout = connect_timeout
    if max_tool_result_chars is not None:
        cfg.mcp.max_tool_result_chars = max_tool_result_chars

    _save_config_checked(cfg)
    console.print("[bold green]MCP client-config settings updated.[/bold green]")


@mcp_app.command("export")
def mcp_export(
    style: MCPExportStyle = typer.Option(
        MCPExportStyle.STREAMABLE_HTTP,
        "--style",
        help="Client config shape: streamable-http or stdio-proxy.",
    ),
    name: str = typer.Option(
        "llm-eval-router",
        "--name",
        help="Server name to place in the exported mcpServers block.",
    ),
    public_host: Optional[str] = typer.Option(
        None,
        "--public-host",
        help="Host clients should use. Defaults to configured host; 0.0.0.0 exports as 127.0.0.1.",
    ),
    proxy_command: str = typer.Option(
        "npx",
        "--proxy-command",
        help="Command used by --style stdio-proxy.",
    ),
) -> None:
    """Print a generic MCP client configuration snippet.

    The router does not proxy or execute tools. This exports the configured
    upstream MCP servers so an LLM client can run/connect to them directly.
    """
    cfg = load_config()
    snippet = mcp_client_config(
        cfg,
        style,
        server_name=name,
        public_host=public_host,
        proxy_command=proxy_command,
    )
    console.print(json.dumps(snippet, indent=2))


@mcp_app.command("import")
def mcp_import(
    source: Optional[Path] = typer.Option(
        None,
        "--source",
        "-s",
        help="Path to an mcp.json / claude_desktop_config.json. Defaults to the "
        "first well-known location that exists.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be imported without saving."
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replace servers that already exist by name."
    ),
    enable: bool = typer.Option(
        True, "--enable/--no-enable", help="Mark MCP definitions enabled for client export after importing."
    ),
) -> None:
    """Import MCP servers from the mcp.json another client already uses.

    Unexpanded `$(...)` shell substitutions are rewritten to `cmd:` pointers
    (in the source file they were being sent literally, so those credentials
    never worked), and literal tokens are flagged so they can be moved into
    the keychain instead of being copied into config.yaml.
    """
    from llm_eval_router.mcp_gateway.importer import default_source, parse_mcp_json

    path = source or default_source()
    if path is None:
        console.print(
            "[bold red]No mcp.json found in any well-known location.[/bold red] "
            "Pass one with --source."
        )
        raise typer.Exit(1)
    if not path.is_file():
        console.print(f"[bold red]No such file: {path}[/bold red]")
        raise typer.Exit(1)

    try:
        imported = parse_mcp_json(path)
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(1)

    if not imported:
        console.print(f"[yellow]No importable servers found in {path}.[/yellow]")
        raise typer.Exit()

    cfg = load_config()
    existing = {s.name for s in cfg.mcp.servers}

    table = Table(title=f"Servers in {path}")
    table.add_column("Name")
    table.add_column("Transport")
    table.add_column("Target")
    table.add_column("Action")
    added, skipped = [], []
    for entry in imported:
        server = entry.config
        target = server.url or " ".join([server.command or ""] + server.args).strip()
        if server.name in existing and not overwrite:
            action = "[yellow]skip (exists)[/yellow]"
            skipped.append(server.name)
        else:
            action = "[green]replace[/green]" if server.name in existing else "[green]add[/green]"
            added.append(server)
        table.add_row(server.name, server.transport.value, target, action)
    console.print(table)

    for entry in imported:
        for notice in entry.notices:
            console.print(f"[yellow]{entry.config.name}: {notice}[/yellow]")
        for location, value in entry.plaintext_secrets:
            console.print(
                f"[bold yellow]{entry.config.name}: {location} = {mask_secret(value)} "
                "is a literal credential — consider replacing it with a "
                "'cmd:security find-generic-password ...' pointer.[/bold yellow]"
            )

    if dry_run:
        console.print("[dim]--dry-run: nothing was saved.[/dim]")
        raise typer.Exit()
    if not added:
        console.print("[yellow]Nothing new to import (use --overwrite to replace).[/yellow]")
        raise typer.Exit()

    new_names = {s.name for s in added}
    cfg.mcp.servers = [s for s in cfg.mcp.servers if s.name not in new_names] + added
    if enable:
        cfg.mcp.enabled = True
    save_config(cfg)
    console.print(
        f"[bold green]Imported {len(added)} server(s)"
        f"{f', skipped {len(skipped)}' if skipped else ''}. "
        f"MCP is {'enabled' if cfg.mcp.enabled else 'disabled'}.[/bold green]"
    )
    console.print("[dim]Next: `llm-eval-router mcp test` to check they all connect.[/dim]")


@mcp_app.command("add")
def mcp_add(
    name: str = typer.Argument(..., help="Unique name; also the tool namespace prefix."),
    transport: MCPTransport = typer.Option(
        MCPTransport.STDIO, "--transport", "-t", help="stdio, http or sse."
    ),
    command: Optional[str] = typer.Option(
        None, "--command", "-c", help="Executable to launch (stdio), e.g. 'npx' or 'uvx'."
    ),
    arg: List[str] = typer.Option(
        [], "--arg", "-a", help="Argument for --command; repeat, in order (stdio)."
    ),
    env: List[str] = typer.Option(
        [],
        "--env",
        "-e",
        help="KEY=VALUE for the subprocess (stdio). VALUE may be an 'env:VAR' or "
        "'cmd:<shell command>' pointer. Repeat for several.",
    ),
    cwd: Optional[str] = typer.Option(None, "--cwd", help="Working directory (stdio)."),
    url: Optional[str] = typer.Option(None, "--url", "-u", help="Endpoint URL (http/sse)."),
    header: List[str] = typer.Option(
        [],
        "--header",
        "-H",
        help="'Name: value' HTTP header (http/sse). Values may use 'env:'/'cmd:' pointers.",
    ),
    tool_prefix: Optional[str] = typer.Option(
        None, "--tool-prefix", help="Namespace for this server's tools. Defaults to `name`."
    ),
    timeout: float = typer.Option(30.0, "--timeout", help="Per-request timeout in seconds."),
) -> None:
    """Add (or replace) a single MCP server by hand.

    Prefer `mcp import` when the server is already configured in another
    client; this is for one-offs and servers unique to the router.
    """

    cfg = load_config()
    try:
        server = MCPServerConfig(
            name=name,
            transport=transport,
            command=command,
            args=list(arg),
            env=_parse_pairs(env, "=", "env"),
            cwd=cwd,
            url=url,
            headers=_parse_pairs(header, ":", "header"),
            tool_prefix=tool_prefix,
            timeout=timeout,
        )
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(1)

    cfg.mcp.servers = [s for s in cfg.mcp.servers if s.name != name] + [server]
    save_config(cfg)
    console.print(f"[bold green]Saved MCP server '{name}' ({transport.value}).[/bold green]")
    if not cfg.mcp.enabled:
        console.print("[yellow]MCP is still disabled — run `llm-eval-router mcp enable`.[/yellow]")


@mcp_app.command("remove")
def mcp_remove(name: str = typer.Argument(..., help="Name of the MCP server to remove.")) -> None:
    """Remove a configured MCP server."""
    cfg = load_config()
    if cfg.mcp.get_server(name) is None:
        console.print(f"[bold red]No such MCP server: {name}[/bold red]")
        raise typer.Exit(1)
    cfg.mcp.servers = [s for s in cfg.mcp.servers if s.name != name]
    save_config(cfg)
    console.print(f"[bold green]Removed MCP server '{name}'.[/bold green]")


@mcp_app.command("list")
def mcp_list() -> None:
    """List configured MCP servers (without connecting to them)."""
    cfg = load_config()
    if not cfg.mcp.servers:
        console.print("No MCP servers configured.")
        raise typer.Exit()

    table = Table(title=f"MCP servers (client export {'enabled' if cfg.mcp.enabled else 'disabled'})")
    table.add_column("Name")
    table.add_column("Transport")
    table.add_column("Target")
    table.add_column("Namespace")
    table.add_column("Enabled?")
    for s in cfg.mcp.servers:
        target = s.url or " ".join([s.command or ""] + s.args).strip()
        table.add_row(
            s.name,
            s.transport.value,
            target,
            s.namespace,
            "yes" if s.enabled else "no",
        )
    console.print(table)


@mcp_app.command("enable")
def mcp_enable(
    name: Optional[str] = typer.Argument(
        None, help="Server to enable. Omit to turn MCP client export on."
    )
) -> None:
    """Turn MCP client export on, or re-enable one server."""
    cfg = load_config()
    if name is None:
        cfg.mcp.enabled = True
        save_config(cfg)
        console.print("[bold green]MCP client export enabled.[/bold green]")
        return

    server = cfg.mcp.get_server(name)
    if server is None:
        console.print(f"[bold red]No such MCP server: {name}[/bold red]")
        raise typer.Exit(1)
    server.enabled = True
    save_config(cfg)
    console.print(f"[bold green]MCP server '{name}' enabled.[/bold green]")


@mcp_app.command("disable")
def mcp_disable(
    name: Optional[str] = typer.Argument(
        None, help="Server to disable. Omit to turn MCP client export off."
    )
) -> None:
    """Turn MCP client export off, or disable one server."""
    cfg = load_config()
    if name is None:
        cfg.mcp.enabled = False
        save_config(cfg)
        console.print("[bold green]MCP client export disabled.[/bold green]")
        return

    server = cfg.mcp.get_server(name)
    if server is None:
        console.print(f"[bold red]No such MCP server: {name}[/bold red]")
        raise typer.Exit(1)
    server.enabled = False
    save_config(cfg)
    console.print(f"[bold green]MCP server '{name}' disabled.[/bold green]")


@mcp_app.command("test")
def mcp_test(
    name: Optional[str] = typer.Argument(
        None, help="Server to test. Omit to test every enabled server."
    )
) -> None:
    """Connect to MCP servers and report what each one offers.

    A server that fails is reported, not fatal. This is a setup/debug helper;
    `serve` does not connect to or execute MCP tools.
    """
    cfg = load_config()
    _require_mcp_servers(cfg)

    if name is not None:
        server = cfg.mcp.get_server(name)
        if server is None:
            console.print(f"[bold red]No such MCP server: {name}[/bold red]")
            raise typer.Exit(1)
        targets = [server]
    else:
        targets = [s for s in cfg.mcp.servers if s.enabled]
        if not targets:
            console.print("[yellow]Every configured MCP server is disabled.[/yellow]")
            raise typer.Exit()

    console.print(f"Connecting to {len(targets)} server(s)…")
    statuses, _ = _connect_servers(targets, cfg.mcp)

    table = Table(title="MCP connection test")
    table.add_column("Server")
    table.add_column("Status")
    table.add_column("Tools")
    table.add_column("Error")
    for status in statuses:
        table.add_row(
            status.name,
            "[green]ok[/green]" if status.connected else "[red]failed[/red]",
            str(status.tool_count) if status.connected else "",
            status.error or "",
        )
    console.print(table)

    if any(not s.connected for s in statuses):
        raise typer.Exit(1)


@mcp_app.command("tools")
def mcp_tools(
    server: Optional[str] = typer.Option(
        None, "--server", "-s", help="Only show tools from this server."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Also show whether this model may call each tool."
    ),
    show_schema: bool = typer.Option(
        False, "--schema", help="Print each tool's full JSON input schema."
    ),
) -> None:
    """Connect to the configured MCP servers and list their aggregated tools."""
    cfg = load_config()
    _require_mcp_servers(cfg)

    if model is not None and cfg.get_model(model) is None:
        console.print(f"[bold red]Unknown model: {model}[/bold red]")
        raise typer.Exit(1)

    targets = [s for s in cfg.mcp.servers if s.enabled]
    if server is not None:
        targets = [s for s in targets if s.name == server]
        if not targets:
            console.print(f"[bold red]No enabled MCP server named '{server}'.[/bold red]")
            raise typer.Exit(1)

    statuses, tools = _connect_servers(targets, cfg.mcp)
    for status in statuses:
        if not status.connected:
            console.print(f"[yellow]{status.name} unavailable: {status.error}[/yellow]")

    if not tools:
        console.print("No tools available.")
        raise typer.Exit()

    policy = None
    if model is not None:
        from llm_eval_router.mcp_gateway.policy import resolve_policy

        policy = resolve_policy(cfg, model)

    table = Table(title=f"MCP tools ({len(tools)})")
    table.add_column("Qualified name")
    table.add_column("Wire name")
    table.add_column("Description")
    if policy is not None:
        table.add_column(f"{model} may call?")
    for tool in tools:
        description = tool.description.strip().splitlines()[0] if tool.description else ""
        row = [tool.qualified_name, tool.wire_name, description[:80]]
        if policy is not None:
            row.append("yes" if policy.permits(tool.qualified_name) else "[red]no[/red]")
        table.add_row(*row)
    console.print(table)

    if show_schema:
        for tool in tools:
            console.print(f"\n[bold]{tool.qualified_name}[/bold]")
            console.print(json.dumps(tool.tool.input_schema or {}, indent=2))


@mcp_app.command("call")
def mcp_call(
    name: str = typer.Argument(..., help="Tool to call, as 'server.tool' or 'server__tool'."),
    arguments: Optional[str] = typer.Option(
        None, "--args", "-a", help='Arguments as a JSON object, e.g. \'{"a": 1}\'.'
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Enforce this model's tool policy, so the call can't escape a "
        "restriction the model itself has.",
    ),
) -> None:
    """Call one MCP tool directly, bypassing the model. Useful for debugging."""
    cfg = load_config()
    _require_mcp_servers(cfg)

    payload = {}
    if arguments:
        try:
            payload = json.loads(arguments)
        except json.JSONDecodeError as exc:
            console.print(f"[bold red]--args is not valid JSON: {exc}[/bold red]")
            raise typer.Exit(1)
        if not isinstance(payload, dict):
            console.print("[bold red]--args must be a JSON object.[/bold red]")
            raise typer.Exit(1)

    if model is not None and cfg.get_model(model) is None:
        console.print(f"[bold red]Unknown model: {model}[/bold red]")
        raise typer.Exit(1)

    # The owning server is identified by the tool's namespace prefix, so only
    # that one has to be connected — no need to start every server for one call.
    namespace = name.replace("__", ".").split(".", 1)[0]
    targets = [s for s in cfg.mcp.servers if s.enabled and s.namespace == namespace]
    if not targets:
        targets = [s for s in cfg.mcp.servers if s.enabled]

    from llm_eval_router.mcp_gateway.gateway import MCPGateway

    probe_cfg = cfg.mcp.model_copy(update={"servers": targets, "enabled": True})

    async def _go():
        gateway = MCPGateway(probe_cfg)
        try:
            await gateway.start()
            tool = gateway.get(name)
            if tool is None:
                return None, None
            if model is not None:
                from llm_eval_router.mcp_gateway.policy import resolve_policy

                if not resolve_policy(cfg, model).permits(tool.qualified_name):
                    return tool, False
            return tool, await gateway.call_tool(name, payload)
        finally:
            await gateway.aclose()

    tool, result = asyncio.run(_go())
    if tool is None:
        console.print(
            f"[bold red]Unknown tool '{name}'.[/bold red] "
            "Run `llm-eval-router mcp tools` to see what is available."
        )
        raise typer.Exit(1)
    if result is False:
        console.print(
            f"[bold red]Tool '{tool.qualified_name}' is not permitted for model "
            f"'{model}'.[/bold red]"
        )
        raise typer.Exit(1)

    if result.is_error:
        console.print(f"[bold red]{result.qualified_name} failed:[/bold red]\n{result.text}")
        raise typer.Exit(1)
    console.print(f"[bold green]{result.qualified_name}[/bold green]\n{result.text}")


# ---------------------------------------------------------------------------
# tools (per-model permissions)
# ---------------------------------------------------------------------------


@tools_app.command("policy")
def tools_policy(
    model: str = typer.Argument(..., help="Model name, or '*' for the default policy."),
    allow: List[str] = typer.Option(
        [],
        "--allow",
        help="Pattern granting access: '*', 'server.*' or 'server.tool'. Repeat for "
        "several. Defaults to '*' when omitted.",
    ),
    deny: List[str] = typer.Option(
        [], "--deny", help="Pattern revoking access. Deny always beats allow."
    ),
    max_iterations: int = typer.Option(
        8, "--max-iterations", min=1, help="Maximum tool-call rounds per completion."
    ),
) -> None:
    """Set which MCP tools a model may call.

    Patterns match qualified `server.tool` names. `deny` is evaluated after
    `allow`, so a deny can never be widened by a broader allow.
    """
    cfg = load_config()
    if model != "*" and cfg.get_model(model) is None:
        console.print(f"[bold red]Unknown model: {model}[/bold red]")
        raise typer.Exit(1)

    policy = ToolPolicyConfig(
        model=model,
        allow=list(allow) or ["*"],
        deny=list(deny),
        max_iterations=max_iterations,
    )
    cfg.mcp.tool_policies = [p for p in cfg.mcp.tool_policies if p.model != model] + [policy]
    save_config(cfg)
    console.print(
        f"[bold green]{model}: allow={policy.allow} deny={policy.deny} "
        f"max_iterations={policy.max_iterations}[/bold green]"
    )


@tools_app.command("show")
def tools_show(
    model: Optional[str] = typer.Argument(
        None, help="Model to show the effective policy for. Omit to list all policies."
    )
) -> None:
    """Show configured tool policies, or the effective policy for one model.

    The effective view includes the built-in default used when nothing is
    configured: local models get everything, anything reached over the network
    is denied the dangerous namespaces.
    """
    cfg = load_config()

    if model is None:
        if not cfg.mcp.tool_policies:
            console.print("No tool policies configured — every model uses the built-in default.")
            raise typer.Exit()
        table = Table(title="Tool policies")
        table.add_column("Model")
        table.add_column("Allow")
        table.add_column("Deny")
        table.add_column("Max iterations")
        for p in cfg.mcp.tool_policies:
            table.add_row(p.model, ", ".join(p.allow), ", ".join(p.deny), str(p.max_iterations))
        console.print(table)
        raise typer.Exit()

    if cfg.get_model(model) is None:
        console.print(f"[bold red]Unknown model: {model}[/bold red]")
        raise typer.Exit(1)

    from llm_eval_router.mcp_gateway.policy import resolve_policy

    policy = resolve_policy(cfg, model)
    source = "configured" if cfg.mcp.policy_for(model) is not None else "built-in default"
    console.print(f"Effective policy for [bold]{model}[/bold] ([dim]{source}[/dim]):")
    console.print(f"  allow:          {', '.join(policy.allow) or '(none)'}")
    console.print(f"  deny:           {', '.join(policy.deny) or '(none)'}")
    console.print(f"  max iterations: {policy.max_iterations}")
    if not policy.tools_enabled:
        console.print(
            "  [yellow]supports_tools is false for this model — it is never offered "
            "any tools.[/yellow]"
        )


if __name__ == "__main__":
    app()
