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
from typing import List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

CONFIG_DIR = Path.home() / ".llm-eval-router"
CONFIG_FILE = CONFIG_DIR / "config.yaml"


class RoutingStrategy(str, Enum):
    """Supported strategies for picking a model for an incoming prompt."""

    INTENT = "intent"    # semantic similarity via `semantic-router` + embeddings
    KEYWORD = "keyword"  # fast substring/keyword match, no embeddings required
    MANUAL = "manual"    # routing disabled, always use `default_model`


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
    tier: Tier = Field(default=Tier.STANDARD, description="Display label — cheap/fast/standard/premium/local.")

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


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 4000


class Config(BaseModel):
    version: str = "1.0"
    models: List[ModelConfig] = Field(default_factory=list)
    routes: List[RouteConfig] = Field(default_factory=list)
    fallbacks: List[FallbackConfig] = Field(default_factory=list)
    routing_strategy: RoutingStrategy = RoutingStrategy.MANUAL
    default_model: Optional[str] = Field(
        default=None,
        description="Used by the 'manual' strategy, and as a last resort when no route matches under 'intent'/'keyword'.",
    )
    encoder: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace encoder model used by the 'intent' routing strategy. Must be a full HF Hub repo id (namespace/model).",
    )
    server: ServerConfig = Field(default_factory=ServerConfig)

    # -- convenience lookups --------------------------------------------
    def get_model(self, name: str) -> Optional[ModelConfig]:
        return next((m for m in self.models if m.name == name), None)

    def get_fallback(self, model_name: str) -> Optional[FallbackConfig]:
        return next((f for f in self.fallbacks if f.model == model_name), None)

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

        if self.default_model is not None and self.default_model not in names:
            raise ValueError(
                f"default_model '{self.default_model}' does not match any configured model name."
            )

        for route in self.routes:
            if route.model not in names:
                raise ValueError(
                    f"route '{route.name}' targets unknown model '{route.model}'."
                )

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
