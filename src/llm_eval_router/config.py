"""Configuration models and persistence for llm-eval-router.

All state lives in a single YAML file at ``~/.llm-eval-router/config.yaml``
so the tool behaves identically on macOS, Linux and Windows —
``pathlib.Path.home()`` resolves to the right per-OS user directory in all
three cases.
"""
from __future__ import annotations

import os
import stat
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

CONFIG_DIR = Path.home() / ".llm-eval-router"
CONFIG_FILE = CONFIG_DIR / "config.yaml"


class RoutingStrategy(str, Enum):
    """Supported strategies for picking a model for an incoming prompt."""

    INTENT = "intent"    # semantic similarity via `semantic-router` + embeddings
    KEYWORD = "keyword"  # fast substring/keyword match, no embeddings required
    HYBRID = "hybrid"    # route overlap narrows candidates, scoring chooses among them
    MANUAL = "manual"    # routing disabled, always use `default_model`
    SCORED = "scored"    # choose the best eligible model from config + runtime state


class Provider(str, Enum):
    """litellm provider prefixes this tool knows how to talk to."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    OPENROUTER = "openrouter"
    AZURE = "azure"
    GEMINI = "gemini"
    VERTEX_AI = "vertex_ai"
    HUGGINGFACE = "huggingface"
    COHERE = "cohere"
    MISTRAL = "mistral"


class Tier(str, Enum):
    """Free-form-in-spirit, but fixed-in-practice display label for a model."""

    CHEAP = "cheap"
    FAST = "fast"
    STANDARD = "standard"
    PREMIUM = "premium"
    LOCAL = "local"
    FREE = "free"


class Purpose(str, Enum):
    """What a model is *for*, beyond raw routing."""

    GENERAL = "general"
    TOOL_EXEC = "tool_exec"
    SUMMARIZE = "summarize"
    MEMORY = "memory"


class ToolMode(str, Enum):
    """How a model should receive caller-supplied tool schemas."""

    NATIVE = "native"
    PROMPTED = "prompted"
    DISABLED = "disabled"


class MCPTransport(str, Enum):
    """How to reach an MCP server."""

    STDIO = "stdio"  # launch a subprocess and speak MCP over its stdin/stdout
    HTTP = "http"    # streamable-http endpoint
    SSE = "sse"      # legacy server-sent-events endpoint


# HTTP status codes it actually makes sense to retry/fall back on.
RETRYABLE_STATUS = Literal[408, 425, 429, 500, 502, 503, 504]


class ModelConfig(BaseModel):
    """A single LLM backend, described in a form litellm understands."""

    name: str = Field(..., description="Unique, friendly name used to refer to this model elsewhere in config.")
    provider: Provider = Field(..., description="litellm provider prefix.")
    litellm_model: Optional[str] = Field(
        default=None,
        description=(
            "Rarely needed. The correct litellm model string is derived automatically "
            "from provider + name (e.g. Ollama models automatically resolve to the "
            "'ollama_chat/' prefix, which respects system prompts). Only set this to "
            "force something different from that automatic resolution."
        ),
    )
    api_key: Optional[str] = Field(
        default=None,
        description=(
            "A literal key, 'env:VAR_NAME' to resolve from an environment variable, or "
            "'cmd:<shell command>' to run a command and use its stdout (e.g. a keychain "
            "lookup) — all resolved at call time, never cached."
        ),
    )
    api_base: Optional[str] = Field(default=None, description="Custom API base URL, e.g. for Ollama or Azure.")
    tier: Tier = Field(default=Tier.STANDARD, description="Display classification label for routing and UI output.")
    supports_tools: bool = Field(
        default=True,
        description=(
            "Whether this model can handle caller-supplied tool/function schemas. "
            "Set False for models that error or hallucinate when handed tool schemas. "
            "This flag is authoritative; no runtime "
            "capability probing is performed."
        ),
    )
    tool_mode: ToolMode = Field(
        default=ToolMode.NATIVE,
        description=(
            "'native' forwards OpenAI-style tools to the provider; 'prompted' injects "
            "tool-call instructions and normalizes matching JSON text into tool_calls; "
            "'disabled' rejects requests that include tools."
        ),
    )
    purpose: Optional[Purpose] = Field(
        default=None,
        description=(
            "Optional specialisation label available to routing/scoring and external tooling."
        ),
    )
    escalation_tier: Optional[str] = Field(
        default=None,
        description=(
            "Free-form label (e.g. '0.6b', '14b') used only to key "
            "OrchestratorConfig.retry_before_escalate — how many failed validator "
            "attempts this model gets before the orchestrator escalates instead of "
            "retrying. Unset means a retry budget of 0 (escalate on first failure)."
        ),
    )
    extra_params: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Extra keyword arguments merged into every completion/stream call for this "
            "model, for provider-specific options litellm passes through as-is — e.g. "
            "{'think': false} to disable an Ollama reasoning model's thinking mode (a "
            "prompt-embedded '/no_think' directive is NOT reliable for this; this request "
            "parameter is). Caller-supplied kwargs on a given call win over these on conflict."
        ),
    )
    rate_limit_per_minute: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Per-model cap on requests/minute to /v1/chat/completions, keyed by "
            "client address. Unset means no per-model limit (the server-wide "
            "default in ServerConfig.default_rate_limit_per_minute still applies)."
        ),
    )
    enabled: bool = Field(default=True, description="Disabled models are skipped by automatic routing.")
    priority: float = Field(default=0.0, description="Config-driven score bonus for automatic routing.")
    cost_weight: float = Field(default=0.0, description="Config-driven score adjustment for automatic routing.")
    context_window: Optional[int] = Field(default=None, ge=1, description="Optional context window metadata for routers/evaluators.")
    tags: List[str] = Field(default_factory=list, description="Free-form model labels for external configs/evaluators.")

    def litellm_id(self) -> str:
        """The string passed to litellm.completion(model=...).

        Resolved automatically from provider + name — the user never has to
        know or type litellm's provider-specific quirks (e.g. Ollama needs
        the 'ollama_chat/' prefix, not 'ollama/', for system prompts and
        multi-turn messages to be respected correctly).
        """
        if self.litellm_model:
            return self.litellm_model
        if self.provider == Provider.OLLAMA:
            return f"ollama_chat/{self.name}"
        return f"{self.provider.value}/{self.name}"

    def effective_tool_mode(self) -> ToolMode:
        """Backward-compatible tool mode gate."""
        if not self.supports_tools:
            return ToolMode.DISABLED
        return self.tool_mode


class RouteConfig(BaseModel):
    """A named intent/topic that maps to a target model."""

    name: str
    utterances: List[str] = Field(
        default_factory=list,
        description="Example phrases (for the 'intent' strategy) or literal keywords (for 'keyword') that belong to this route.",
    )
    model: str = Field(..., description="Name of the ModelConfig this route sends matching prompts to.")


class FallbackConfig(BaseModel):
    """Fallback chain for a given primary model."""

    model: str
    fallback_models: List[str] = Field(default_factory=list, description="Tried in order after `model` fails.")
    trigger_on_status: List[RETRYABLE_STATUS] = Field(
        default_factory=lambda: [429, 500, 503],
        description="HTTP status codes from the primary model that should trigger falling back.",
    )


class MCPServerConfig(BaseModel):
    """A single MCP server this router can reach.

    Either a ``stdio`` subprocess (``command`` + ``args``) or a networked
    endpoint (``url``). Secrets in ``env``/``headers`` values support the same
    ``env:VAR`` / ``cmd:<shell command>`` pointer forms as model API keys, so
    ``config.yaml`` never has to contain a literal token.
    """

    name: str = Field(..., description="Unique, friendly name. Also the default tool namespace prefix.")
    transport: MCPTransport = Field(..., description="stdio, http or sse.")
    enabled: bool = Field(default=True, description="Disabled servers are never connected to.")

    # -- stdio transport --------------------------------------------------
    command: Optional[str] = Field(default=None, description="Executable to launch (stdio only), e.g. 'npx' or 'uvx'.")
    args: List[str] = Field(default_factory=list, description="Arguments passed to `command` (stdio only).")
    env: Dict[str, str] = Field(
        default_factory=dict,
        description="Extra environment for the subprocess (stdio only). Values may use 'env:'/'cmd:' pointers.",
    )
    cwd: Optional[str] = Field(
        default=None,
        description=(
            "Working directory for the subprocess (stdio only). Defaults to this "
            "machine's actual home directory if unset - a server never silently "
            "inherits the router process's own ambient cwd."
        ),
    )

    # -- http / sse transport ---------------------------------------------
    url: Optional[str] = Field(default=None, description="Endpoint URL (http/sse only).")
    headers: Dict[str, str] = Field(
        default_factory=dict,
        description="Extra HTTP headers (http/sse only). Values may use 'env:'/'cmd:' pointers.",
    )

    timeout: float = Field(default=30.0, description="Per-request timeout in seconds.")
    tool_prefix: Optional[str] = Field(
        default=None,
        description="Namespace for this server's tools. Defaults to `name`.",
    )

    @property
    def namespace(self) -> str:
        """The prefix qualifying this server's tool names."""
        return self.tool_prefix or self.name

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> "MCPServerConfig":
        """Each transport needs its own fields — fail loudly on a mismatch."""
        if self.transport == MCPTransport.STDIO:
            if not self.command:
                raise ValueError(f"MCP server '{self.name}' uses stdio transport and requires 'command'.")
            if self.url:
                raise ValueError(f"MCP server '{self.name}' uses stdio transport; 'url' is not applicable.")
        else:
            if not self.url:
                raise ValueError(
                    f"MCP server '{self.name}' uses {self.transport.value} transport and requires 'url'."
                )
            if self.command:
                raise ValueError(
                    f"MCP server '{self.name}' uses {self.transport.value} transport; "
                    "'command' is not applicable."
                )
        return self


class ToolPolicyConfig(BaseModel):
    """Which MCP tools a given model is allowed to call.

    Patterns are matched against qualified tool names (``server.tool``) and
    support trailing wildcards: ``*`` (everything), ``server.*`` (a whole
    server) or an exact ``server.tool``. ``deny`` always beats ``allow``.
    """

    model: str = Field(..., description="Model name this policy applies to, or '*' for the default policy.")
    allow: List[str] = Field(
        default_factory=lambda: ["*"],
        description="Patterns granting access, e.g. ['git.*', 'fetch.fetch'].",
    )
    deny: List[str] = Field(
        default_factory=list,
        description="Patterns revoking access. Evaluated after `allow` — deny always wins.",
    )
    max_iterations: int = Field(
        default=8,
        ge=1,
        description="Maximum tool-call rounds before the loop stops and returns what it has.",
    )


class MCPConfig(BaseModel):
    """Client-owned MCP server definitions.

    The HTTP router does not launch or proxy these servers during normal
    completions. They are stored here so users can import, test, and export
    one source of truth for their LLM client's own tool configuration.
    """

    enabled: bool = Field(default=False, description="Whether MCP server definitions should be exported for clients.")
    servers: List[MCPServerConfig] = Field(default_factory=list)
    tool_policies: List[ToolPolicyConfig] = Field(default_factory=list)
    expose_endpoint: bool = Field(
        default=False,
        description="Deprecated compatibility field. The router no longer exposes /mcp.",
    )
    connect_timeout: float = Field(
        default=20.0,
        description="Seconds to wait for a server to connect before skipping it at startup.",
    )
    max_tool_result_chars: int = Field(
        default=16000,
        description=(
            "Deprecated compatibility field. Tool results are handled by the client."
        ),
    )

    def get_server(self, name: str) -> Optional[MCPServerConfig]:
        return next((s for s in self.servers if s.name == name), None)

    def policy_for(self, model_name: str) -> Optional[ToolPolicyConfig]:
        """The most specific policy for a model: exact match, else '*'."""
        exact = next((p for p in self.tool_policies if p.model == model_name), None)
        if exact is not None:
            return exact
        return next((p for p in self.tool_policies if p.model == "*"), None)


class LockConfig(BaseModel):
    """Advisory-lock settings guarding the orchestrator's memory-graph writes."""

    backend: Literal["file"] = Field(
        default="file", description="Only 'file' today; kept explicit for a future backend."
    )
    path: str = Field(
        default="~/.llm-eval-router/orchestrator/locks",
        description="Directory holding one lock file per key. Created if missing.",
    )
    scope: Literal["per_root_task", "global"] = Field(
        default="per_root_task",
        description=(
            "'per_root_task' (default): only siblings inside the same recursive task "
            "tree ever contend for a lock. 'global': every orchestration run shares "
            "one lock — usually not what you want."
        ),
    )
    timeout_seconds: float = Field(default=5.0, description="How long to wait for the lock before raising.")
    stale_after_seconds: float = Field(
        default=300.0,
        description=(
            "A lock file older than this is reclaimed as presumed-abandoned (e.g. left by a "
            "crashed process). Must comfortably exceed the longest gap you expect between "
            "two lock acquisitions in a normal run — the lock is only held around brief "
            "memory-graph writes, not around slow model calls, but a slow local model between "
            "two writes still widens that gap. Too low reclaims a live, well-behaved lock; "
            "harmless here since the reclaim only fires when nothing is still waiting on the "
            "flock itself, but still worth setting generously to avoid the noise."
        ),
    )


class OrchestratorMemoryConfig(BaseModel):
    """Entity/relation type names used when writing the task-tree trace and
    file-dependency manifest to the configured memory MCP server. Nothing
    about these names is hardcoded in the orchestrator's code — change them
    freely, e.g. to align with an existing taxonomy."""

    entity_type_task: str = "task_node"
    entity_type_file: str = "file"
    relation_parent_child: str = "parent_of"
    relation_modifies: str = "modifies"
    relation_invalidates: str = "invalidates"


class OrchestratorConfig(BaseModel):
    """Settings for the recursive task orchestrator (see the `orchestrator`
    package and its MCP server). Disabled by default so an existing setup
    with no orchestrator server configured is unaffected."""

    enabled: bool = Field(default=False, description="Master switch. The orchestrator MCP server refuses to run any task while false.")
    model: Optional[str] = Field(
        default=None,
        description=(
            "Name of the configured model that does the planning/decomposition step. "
            "Its retry/fallback behaviour reuses the existing `fallbacks` mechanism — "
            "no separate fallback list here."
        ),
    )
    max_depth: int = Field(default=4, ge=1, description="Recursive escalation depth cap before the orchestrator gives up and surfaces the failure.")
    status_field: str = Field(
        default="status",
        description="Name of the structured status field every specialist prompt must return (e.g. 'ok', 'missing_input').",
    )
    retry_before_escalate: Dict[str, int] = Field(
        default_factory=dict,
        description="Retry budget per ModelConfig.escalation_tier label before escalating on a validator failure. Missing tiers default to 0.",
    )
    memory_server: str = Field(
        default="memory", description="Name of the configured MCP server (in mcp.servers) used to store the task-tree trace and manifest."
    )
    memory: OrchestratorMemoryConfig = Field(default_factory=OrchestratorMemoryConfig)
    lock: LockConfig = Field(default_factory=LockConfig)


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 4000
    default_rate_limit_per_minute: int = Field(
        default=20,
        ge=1,
        description=(
            "Requests/minute allowed on /v1/chat/completions per client address, "
            "for any model that doesn't set its own rate_limit_per_minute."
        ),
    )
    log_level: str = Field(
        default="INFO",
        description=(
            "DEBUG, INFO, WARNING, ERROR or CRITICAL. Overridden at runtime by "
            "the LLM_EVAL_ROUTER_LOG_LEVEL env var or `serve --log-level`, if set. "
            "The log file always captures DEBUG regardless of this value."
        ),
    )
    log_file: Optional[str] = Field(
        default=None,
        description=(
            "Path to the rotating log file. Defaults to ~/.llm-eval-router/router.log "
            "if unset."
        ),
    )
    event_log_file: Optional[str] = Field(
        default=None,
        description=(
            "Path to the rotating JSONL event log. Defaults to "
            "~/.llm-eval-router/router-events.jsonl if unset."
        ),
    )


class SmartRoutingConfig(BaseModel):
    """Generic runtime scoring and cooldown settings for automatic routing."""

    enabled: bool = Field(default=True)
    state_file: str = Field(default="~/.llm-eval-router/model-state.json")
    failure_cooldown_seconds: int = Field(default=60, ge=1)
    retry_after_max_seconds: int = Field(default=3600, ge=1)
    local_bonus: float = Field(default=0.2)
    free_bonus: float = Field(default=0.15)
    success_weight: float = Field(default=1.0)
    latency_weight: float = Field(default=0.05)
    failure_penalty: float = Field(default=0.4)
    disabled_model_score: float = Field(default=-1_000_000_000.0)


class CacheConfig(BaseModel):
    """Safe, provider-agnostic response cache for completed text responses."""

    enabled: bool = Field(default=False)
    path: str = Field(default="~/.llm-eval-router/cache.sqlite3")
    ttl_seconds: int = Field(default=3600, ge=1)


class ContextConfig(BaseModel):
    """Generic prompt-budget guardrails before provider calls."""

    max_prompt_tokens: Optional[int] = Field(default=None, ge=1)
    overflow_strategy: Literal["reject", "truncate"] = Field(default="truncate")
    preserve_system: bool = Field(default=True)
    preserve_recent_messages: int = Field(default=8, ge=1)


class Config(BaseModel):
    version: str = "1.0"
    models: List[ModelConfig] = Field(default_factory=list)
    routes: List[RouteConfig] = Field(default_factory=list)
    fallbacks: List[FallbackConfig] = Field(default_factory=list)
    routing_strategy: RoutingStrategy = RoutingStrategy.MANUAL
    default_model: Optional[str] = Field(
        default=None,
        description="Used by the 'manual' strategy, and as a last resort when no route matches under 'intent'/'keyword'/'hybrid'.",
    )
    encoder: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace encoder model used by the 'intent' routing strategy. Must be a full HF Hub repo id (namespace/model).",
    )
    server: ServerConfig = Field(default_factory=ServerConfig)
    smart_routing: SmartRoutingConfig = Field(default_factory=SmartRoutingConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)

    # -- convenience lookups --------------------------------------------
    def get_model(self, name: str) -> Optional[ModelConfig]:
        return next((m for m in self.models if m.name == name), None)

    def get_fallback(self, model_name: str) -> Optional[FallbackConfig]:
        return next((f for f in self.fallbacks if f.model == model_name), None)

    def get_model_by_purpose(self, purpose: Purpose) -> Optional[ModelConfig]:
        """First model declaring the given purpose, if any."""
        return next((m for m in self.models if m.purpose == purpose), None)

    # -- cross-field validation ------------------------------------------
    @model_validator(mode="after")
    def _validate_model_references(self) -> "Config":
        """Every name referenced elsewhere must point at a configured model.

        Runs at load time (and whenever a Config is constructed in-process),
        so a typo in default_model/routes/fallbacks fails loudly here instead
        of silently no-op'ing or producing a misleading error deep inside a
        request.
        """
        names = {m.name for m in self.models}

        if (
            self.default_model is not None
            and self.default_model != "auto"
            and self.default_model not in names
        ):
            raise ValueError(
                f"default_model '{self.default_model}' does not match any configured model name."
            )

        enabled_names = {m.name for m in self.models if m.enabled}
        if (
            self.default_model is not None
            and self.default_model != "auto"
            and self.default_model not in enabled_names
        ):
            raise ValueError(f"default_model '{self.default_model}' is disabled.")

        for route in self.routes:
            if route.model not in names:
                raise ValueError(
                    f"route '{route.name}' targets unknown model '{route.model}'."
                )
            if route.model not in enabled_names:
                raise ValueError(f"route '{route.name}' targets disabled model '{route.model}'.")

        for fb in self.fallbacks:
            if fb.model not in names:
                raise ValueError(
                    f"fallback entry references unknown primary model '{fb.model}'."
                )
            for fm in fb.fallback_models:
                if fm not in names:
                    raise ValueError(
                        f"fallback chain for '{fb.model}' references unknown model '{fm}'."
                    )
            if fb.model not in enabled_names:
                raise ValueError(f"fallback entry references disabled primary model '{fb.model}'.")
            disabled_fallbacks = [fm for fm in fb.fallback_models if fm not in enabled_names]
            if disabled_fallbacks:
                raise ValueError(
                    f"fallback chain for '{fb.model}' references disabled model(s): "
                    f"{', '.join(disabled_fallbacks)}."
                )

        if self.routing_strategy in {RoutingStrategy.SCORED, RoutingStrategy.HYBRID} and not enabled_names:
            raise ValueError(f"routing_strategy '{self.routing_strategy.value}' requires at least one enabled model.")

        # MCP: server names must be unique, and policies must target real models.
        server_names = [s.name for s in self.mcp.servers]
        duplicates = {n for n in server_names if server_names.count(n) > 1}
        if duplicates:
            raise ValueError(
                f"duplicate MCP server name(s): {', '.join(sorted(duplicates))}."
            )

        for policy in self.mcp.tool_policies:
            if policy.model != "*" and policy.model not in names:
                raise ValueError(
                    f"tool policy references unknown model '{policy.model}'."
                )

        # Orchestrator: only checked while enabled, so a disabled/default
        # orchestrator block never blocks loading an otherwise-valid config.
        if self.orchestrator.enabled:
            if not self.orchestrator.model:
                raise ValueError("orchestrator.enabled is true but orchestrator.model is unset.")
            if self.orchestrator.model not in names:
                raise ValueError(
                    f"orchestrator.model '{self.orchestrator.model}' does not match any configured model name."
                )
            if self.mcp.get_server(self.orchestrator.memory_server) is None:
                raise ValueError(
                    f"orchestrator.memory_server '{self.orchestrator.memory_server}' is not a configured MCP server."
                )

        return self


def load_config() -> Config:
    """Load config.yaml, or return defaults if it doesn't exist yet."""
    if not CONFIG_FILE.exists():
        return Config()
    try:
        with open(CONFIG_FILE, "r") as f:
            data = yaml.safe_load(f)
            return Config(**(data or {}))
    except Exception as e:
        raise RuntimeError(f"Failed to load config at {CONFIG_FILE}: {e}") from e


def save_config(config: Config) -> None:
    """Persist config.yaml and lock down its permissions (best-effort)."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    # Round-trip through JSON so enums / nested models serialize as plain
    # values instead of PyYAML choking on (or ugly-printing) Python objects.
    import json

    plain = json.loads(config.model_dump_json())
    with open(CONFIG_FILE, "w") as f:
        yaml.dump(plain, f, default_flow_style=False, sort_keys=False)
    _restrict_permissions(CONFIG_FILE)


def _restrict_permissions(path: Path) -> None:
    """Best-effort: make the config file readable/writable by the owner only.

    No-op on platforms where POSIX chmod semantics don't apply (Windows).
    """
    if os.name == "nt":
        return
    try:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
