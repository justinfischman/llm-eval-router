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
from typing import List, Optional

import yaml
from pydantic import BaseModel, Field

CONFIG_DIR = Path.home() / ".llm-eval-router"
CONFIG_FILE = CONFIG_DIR / "config.yaml"


class RoutingStrategy(str, Enum):
    """Supported strategies for picking a model for an incoming prompt."""

    INTENT = "intent"    # semantic similarity via `semantic-router` + embeddings
    KEYWORD = "keyword"  # fast substring/keyword match, no embeddings required
    MANUAL = "manual"    # routing disabled, always use `default_model`


class ModelConfig(BaseModel):
    """A single LLM backend, described in a form litellm understands."""

    name: str = Field(..., description="Unique, friendly name used to refer to this model elsewhere in config.")
    provider: str = Field(..., description="litellm provider prefix, e.g. 'openai', 'anthropic', 'ollama', 'azure'.")
    litellm_model: Optional[str] = Field(
        default=None,
        description="Override for the exact litellm model string. Defaults to '<provider>/<name>'.",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="Either a literal key, or 'env:VAR_NAME' to resolve from an environment variable at call time.",
    )
    api_base: Optional[str] = Field(default=None, description="Custom API base URL, e.g. for Ollama or Azure.")
    tier: str = Field(default="standard", description="Free-form label, e.g. 'cheap', 'fast', 'premium'.")

    def litellm_id(self) -> str:
        """The string passed to litellm.completion(model=...)."""
        return self.litellm_model or f"{self.provider}/{self.name}"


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
    trigger_on_status: List[int] = Field(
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
