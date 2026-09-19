"""Deterministic, model-free validation of a specialist's output.

Keyed by tool/model name so it's a lookup, not a hardcoded per-tool
if/elif chain living inside the orchestration engine. Ships with a no-op
default for any tool without a real check registered yet - registering one
is additive, never required, and never blocks a tool from running.

Add real checks here as they're worth the effort: actually running the
generated test through pytest, dry-running a shell command, compiling a
regex, schema-checking generated JSON/SQL, etc. A couple of illustrative
ones are registered at the bottom; most of the 12 tools don't have one yet
and will validate as "passed" until one is added.
"""
from __future__ import annotations

import logging
import re
from typing import Callable, Dict

logger = logging.getLogger(__name__)

Validator = Callable[[str], bool]

_REGISTRY: Dict[str, Validator] = {}


def register(tool_name: str, validator: Validator) -> None:
    _REGISTRY[tool_name] = validator


def validate(tool_name: str, output: str) -> bool:
    validator = _REGISTRY.get(tool_name)
    if validator is None:
        return True  # no check registered yet - treat as passed
    try:
        return bool(validator(output))
    except Exception:  # noqa: BLE001 - a crashing validator fails closed, not open
        logger.exception("Validator for '%s' raised; treating as failed.", tool_name)
        return False


# -- illustrative built-in validators ---------------------------------
def _regex_builder_validates(output: str) -> bool:
    match = re.search(r"```(?:regex)?\s*(.+?)\s*```", output, re.DOTALL)
    pattern = match.group(1) if match else output.strip()
    try:
        re.compile(pattern)
        return True
    except re.error:
        return False


register("regex-builder", _regex_builder_validates)
