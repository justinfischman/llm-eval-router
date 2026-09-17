"""llm-eval-router: a semantic-routing CLI proxy across multiple LLMs.

Run `llm-eval-router --help`, or `<command> --help` / `<group> <command> --help`,
for usage details on anything below.
"""
from __future__ import annotations

import asyncio
import click
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table

from llm_eval_router import __version__
from llm_eval_router.config import (
    CONFIG_FILE,
    Config,
    FallbackConfig,
    ModelConfig,
    Provider,
    RouteConfig,
    RoutingStrategy,
    Tier,
    load_config,
    save_config,
)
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

app.add_typer(models_app, name="models")
app.add_typer(routes_app, name="routes")
app.add_typer(fallbacks_app, name="fallbacks")
app.add_typer(config_app, name="config")

console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"llm-eval-router {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Optional[bool] = typer.Option(
        None, "--version", callback=_version_callback, is_eager=True, help="Print the version and exit."
    ),
) -> None:
    """llm-eval-router: semantic-routing CLI proxy across multiple LLMs."""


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
    table.add_column("Default?")
    for m in cfg.models:
        table.add_row(
            m.name,
            m.provider.value,
            m.litellm_id(),
            mask_secret(m.api_key),
            m.tier.value,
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


if __name__ == "__main__":
    app()
