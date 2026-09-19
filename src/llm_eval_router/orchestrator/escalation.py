"""Deterministic escalation-trigger logic.

The core rule, from the design this implements: escalation decisions never
come from parsing a model's free prose. Every specialist response is
expected to carry a fixed status field (name given by
``OrchestratorConfig.status_field``, default ``"status"``) with value
``"ok"`` or an escalation reason string (e.g. ``"missing_input"``,
``"needs_context"``, ``"out_of_scope"``). Combined with a deterministic
validator result (see ``validators.py``) and a per-tier retry budget
(``OrchestratorConfig.retry_before_escalate``, keyed by
``ModelConfig.escalation_tier``), this decides retry vs. escalate without
ever inferring intent from a model's wording.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from llm_eval_router.config import Config

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class Decision:
    escalate: bool
    reason: Optional[str] = None  # validator_failure | missing_input | needs_context | out_of_scope | ...


def parse_status(response_text: str, status_field: str) -> str:
    """Best-effort pull of the structured status field out of a specialist's
    reply.

    A specialist is prompted to return a JSON object containing this field
    somewhere in its answer. A reply with no parseable field comes back as
    ``"unknown"`` - never trusted as ``"ok"`` on its own; callers gate
    success on validation passing too, not on this alone.
    """
    match = _JSON_OBJECT.search(response_text)
    if match:
        try:
            data = json.loads(match.group(0))
        except (TypeError, ValueError):
            return "unknown"
        value = data.get(status_field)
        if isinstance(value, str):
            return value
    return "unknown"


def decide(
    *,
    config: Config,
    escalation_tier: Optional[str],
    attempt_number: int,
    validation_passed: bool,
    status: str,
) -> Decision:
    """Whether this attempt should escalate back to the orchestrator instead
    of being retried against the same specialist again."""
    if status not in ("ok", "unknown"):
        # An explicit non-ok status always escalates immediately - the
        # specialist itself reported it's the wrong tool for this step, via
        # the fixed enum field, never inferred from prose.
        return Decision(escalate=True, reason=status)

    if validation_passed:
        return Decision(escalate=False)

    budget = config.orchestrator.retry_before_escalate.get(escalation_tier or "", 0)
    if attempt_number > budget:
        return Decision(escalate=True, reason="validator_failure")
    return Decision(escalate=False, reason="validator_failure")
