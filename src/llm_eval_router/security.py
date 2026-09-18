"""Helpers for keeping API keys out of plain sight where possible.

Three things are enforced here:

1. Keys can be stored as ``env:SOME_VAR`` pointers instead of literal
   secrets, so ``config.yaml`` never has to contain a real credential.
   They're resolved from the environment only at the moment a request is
   made.
2. Keys can also be stored as ``cmd:<shell command>`` pointers — the
   command is executed at call time and its stdout (trimmed) is used as
   the key. This is how you wire up a password manager or OS keychain
   (e.g. macOS `security find-generic-password ...`) without ever putting
   the real secret, or even an env var pointing at it, in config.yaml or
   your shell's persistent environment.
3. Anything printed back to the terminal (``models list``, etc.) is masked,
   so a raw key never ends up in shell history or a screen-share by
   accident.
"""
from __future__ import annotations

import os
import subprocess
from typing import Optional

from llm_eval_router.config import ModelConfig

ENV_PREFIX = "env:"
CMD_PREFIX = "cmd:"
CMD_TIMEOUT_SECONDS = 10


def resolve_secret(value: str, *, context: str) -> str:
    """Resolve a single ``env:``/``cmd:`` pointer (or literal) to its value.

    Shared by model API keys and MCP server headers/env values. ``context``
    is only used to build a helpful error message, e.g.
    ``"MCP server 'ctx7' header 'Authorization'"``.
    """
    if value.startswith(ENV_PREFIX):
        var_name = value[len(ENV_PREFIX):]
        resolved = os.environ.get(var_name)
        if not resolved:
            raise RuntimeError(
                f"{context} expects its value in environment variable "
                f"'{var_name}', but it is not set in this shell."
            )
        return resolved

    if value.startswith(CMD_PREFIX):
        command = value[len(CMD_PREFIX):]
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=CMD_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"{context} command timed out after {CMD_TIMEOUT_SECONDS}s: {command}"
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"{context} command failed (exit {result.returncode}): "
                f"{command}\n{result.stderr.strip()}"
            )
        resolved = result.stdout.strip()
        if not resolved:
            raise RuntimeError(f"{context} command produced no output: {command}")
        return resolved

    return value


def resolve_mapping(mapping: dict, *, context: str) -> dict:
    """Resolve every value in a str->str mapping via :func:`resolve_secret`.

    Used for MCP ``headers`` and ``env`` blocks so a token can live in the
    keychain instead of config.yaml. Nothing is cached — each call re-resolves.
    """
    return {
        key: resolve_secret(value, context=f"{context} '{key}'")
        for key, value in mapping.items()
    }


def resolve_api_key(model: ModelConfig) -> Optional[str]:
    """Resolve a model's configured API key to its real value.

    - ``env:SOME_VAR`` — pulled from the environment at call time.
    - ``cmd:<shell command>`` — the command is run (via the shell, so
      quoting/expansion/pipes all work as typed) and its stdout, trimmed,
      is used as the key. Runs fresh on every call — nothing is cached.
    - Anything else is treated as a literal key and returned as-is (allowed,
      but the CLI nudges users toward the env:/cmd: forms — see `models add`).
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

    if model.api_key.startswith(CMD_PREFIX):
        command = model.api_key[len(CMD_PREFIX):]
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=CMD_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Model '{model.name}' api_key command timed out after "
                f"{CMD_TIMEOUT_SECONDS}s: {command}"
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"Model '{model.name}' api_key command failed (exit {result.returncode}): "
                f"{command}\n{result.stderr.strip()}"
            )
        value = result.stdout.strip()
        if not value:
            raise RuntimeError(
                f"Model '{model.name}' api_key command produced no output: {command}"
            )
        return value

    return model.api_key


def mask_secret(secret: Optional[str]) -> str:
    """Mask a secret for display, e.g. 'sk-a...9f2c'."""
    if not secret:
        return "(none)"
    if secret.startswith(ENV_PREFIX) or secret.startswith(CMD_PREFIX):
        return secret  # a pointer, not a real secret value — safe to show
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"

