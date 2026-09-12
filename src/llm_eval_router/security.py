"""Helpers for keeping API keys out of plain sight where possible.

Two things are enforced here:

1. Keys can be stored as ``env:SOME_VAR`` pointers instead of literal
   secrets, so ``config.yaml`` never has to contain a real credential.
   They're resolved from the environment only at the moment a request is
   made.
2. Anything printed back to the terminal (``models list``, etc.) is masked,
   so a raw key never ends up in shell history or a screen-share by
   accident.
"""
from __future__ import annotations

import os
from typing import Optional

from llm_eval_router.config import ModelConfig

ENV_PREFIX = "env:"


def resolve_api_key(model: ModelConfig) -> Optional[str]:
    """Resolve a model's configured API key to its real value.

    Keys stored as ``env:SOME_VAR`` are pulled from the environment at call
    time. Keys stored directly are returned as-is (allowed, but the CLI
    nudges users toward the env-var form — see `models add`).
    """
    if not model.api_key:
        return None
    if model.api_key.startswith(ENV_PREFIX):
        var_name = model.api_key[len(ENV_PREFIX):]
        value = os.environ.get(var_name)
        if not value:
            raise RuntimeError(
                f"Model '{model.name}' expects its API key in environment variable "
                f"'{var_name}', but it is not set in this shell."
            )
        return value
    return model.api_key


def mask_secret(secret: Optional[str]) -> str:
    """Mask a secret for display, e.g. 'sk-a...9f2c'."""
    if not secret:
        return "(none)"
    if secret.startswith(ENV_PREFIX):
        return secret  # a pointer, not a real secret value — safe to show
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"
