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
mcp_app = typer.Typer(
    help="Manage MCP servers: import them from an existing mcp.json, test them, "
    "list their tools and call one directly.",
    no_args_is_help=True,
)
tools_app = typer.Typer(
    help="Control which MCP tools each model is allowed to call.", no_args_is_help=True
)

app.add_typer(models_app, name="models")
app.add_typer(routes_app, name="routes")
app.add_typer(fallbacks_app, name="fallbacks")
app.add_typer(config_app, name="config")
app.add_typer(mcp_app, name="mcp")
app.add_typer(tools_app, name="tools")

console = Console()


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
    from llm_eval_router.router import select_model

    cfg = load_config()
    if not cfg.models:
        console.print("[bold red]No models configured yet.[/bold red] Run `llm-eval-router models add` first.")
        raise typer.Exit(1)

    try:
        model_name = model or select_model(prompt, cfg)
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
        help="Specialisation: general, tool_exec, summarize or memory. "
        "The 'summarize' model compresses oversized tool output.",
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


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------


@routes_app.command("strategy")
def routes_strategy(
    value: Optional[RoutingStrategy] = typer.Argument(
        None, help="One of: intent, keyword, manual. Omit to print the current strategy."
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
    model: str = typer.Argument(..., help="Model name to use as the default / manual-strategy model.")
) -> None:
    """Set the default model (used by the 'manual' strategy and as a last resort)."""
    cfg = load_config()
    if cfg.get_model(model) is None:
        console.print(f"[bold red]Unknown model: {model}[/bold red]")
        raise typer.Exit(1)
    cfg.default_model = model
    save_config(cfg)
    console.print(f"[bold green]Default model set to '{model}'.[/bold green]")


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
        True, "--enable/--no-enable", help="Turn the MCP gateway on after importing."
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

    def _pairs(items: List[str], sep: str, label: str) -> dict:
        out = {}
        for item in items:
            if sep not in item:
                console.print(f"[bold red]Malformed --{label} (expected K{sep}V): {item}[/bold red]")
                raise typer.Exit(1)
            key, value = item.split(sep, 1)
            out[key.strip()] = value.strip()
        return out

    cfg = load_config()
    try:
        server = MCPServerConfig(
            name=name,
            transport=transport,
            command=command,
            args=list(arg),
            env=_pairs(env, "=", "env"),
            cwd=cwd,
            url=url,
            headers=_pairs(header, ":", "header"),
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

    table = Table(title=f"MCP servers (gateway {'enabled' if cfg.mcp.enabled else 'disabled'})")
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
        None, help="Server to enable. Omit to turn the whole MCP gateway on."
    )
) -> None:
    """Turn the MCP gateway on, or re-enable one server."""
    cfg = load_config()
    if name is None:
        cfg.mcp.enabled = True
        save_config(cfg)
        console.print("[bold green]MCP gateway enabled.[/bold green]")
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
        None, help="Server to disable. Omit to turn the whole MCP gateway off."
    )
) -> None:
    """Turn the MCP gateway off, or disable one server."""
    cfg = load_config()
    if name is None:
        cfg.mcp.enabled = False
        save_config(cfg)
        console.print("[bold green]MCP gateway disabled.[/bold green]")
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

    A server that fails is reported, not fatal — the same degradation the
    running gateway applies, so this shows exactly what `serve` would see.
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
