"""The orchestrator's decompose -> dispatch -> validate -> (retry |
escalate | recurse) loop.

Runs entirely in-process inside the orchestrator's own MCP server (see
``server.py``) - not the main router process - so a recursive escalation is
just a normal Python call back into ``orchestrate()``, no HTTP round trip
required. It's still reachable from any model, though: every specialist
gets this exposed as the ``orchestrator.orchestrate`` tool via the ordinary
MCP tool-calling path (see the config.yaml wiring notes), so "call the
orchestrator" and "recursively re-enter the orchestrator" are the exact
same operation from a model's point of view.
"""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Dict, List, Optional

from llm_eval_router import llm_client
from llm_eval_router.config import Config, load_config
from llm_eval_router.orchestrator import escalation, validators
from llm_eval_router.orchestrator.lock import orchestration_lock
from llm_eval_router.orchestrator.memory_store import MemoryStore

logger = logging.getLogger(__name__)

_PLANNER_SYSTEM = """You are the task-orchestrator. Given a goal and a list \
of available specialist tools, decide the single next step.

Available tools: {tools}

Respond with ONLY a JSON object, one of:
  {{"action": "dispatch", "tool": "<tool-name>", "prompt": "<precise, self-contained instruction for that tool>"}}
  {{"action": "done", "result": "<final answer to the original goal>"}}
  {{"action": "give_up", "reason": "<why no further progress is possible>"}}

The tool prompt must be fully specific - the model receiving it has no \
memory of this conversation and no context beyond what you put in the \
prompt itself."""


async def orchestrate(
    goal: str,
    *,
    root_task_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    depth: int = 0,
    config: Optional[Config] = None,
) -> Dict[str, Any]:
    """Entry point - and the recursive re-entry point for escalation.

    A fresh ``root_task_id`` is minted when this is a top-level call (no
    ``parent_task_id``). A recursive escalation from inside a failed step
    passes the *existing* ``root_task_id`` back in, so the whole tree lands
    in one trace instead of starting a new one.
    """
    cfg = config or load_config()
    if not cfg.orchestrator.enabled or not cfg.orchestrator.model:
        raise RuntimeError(
            "orchestrator.enabled is false or orchestrator.model is unset in config.yaml."
        )

    task_id = str(uuid.uuid4())
    root_task_id = root_task_id or task_id
    store = MemoryStore(cfg)
    lock_cfg = cfg.orchestrator.lock

    if depth >= cfg.orchestrator.max_depth:
        with orchestration_lock(lock_cfg, root_task_id):
            await store.create_task_node(task_id, parent_task_id=parent_task_id, depth=depth, goal=goal)
            await store.update_task(task_id, status="failed", escalation_reason="depth_exceeded")
        return {
            "status": "failed",
            "reason": "depth_exceeded",
            "task_id": task_id,
            "root_task_id": root_task_id,
        }

    with orchestration_lock(lock_cfg, root_task_id):
        await store.create_task_node(task_id, parent_task_id=parent_task_id, depth=depth, goal=goal)

    tool_names = [m.name for m in cfg.models if m.name != cfg.orchestrator.model]
    plan = await _plan(goal, tool_names, cfg)

    if plan.get("action") == "done":
        with orchestration_lock(lock_cfg, root_task_id):
            await store.update_task(task_id, status="succeeded")
        return {"status": "succeeded", "result": plan.get("result"), "task_id": task_id, "root_task_id": root_task_id}

    if plan.get("action") != "dispatch":
        reason = plan.get("reason", "planner_gave_up")
        with orchestration_lock(lock_cfg, root_task_id):
            await store.update_task(task_id, status="failed", escalation_reason=reason)
        return {"status": "failed", "reason": reason, "task_id": task_id, "root_task_id": root_task_id}

    tool = plan.get("tool")
    prompt = plan.get("prompt", "")
    model = cfg.get_model(tool) if tool else None
    if model is None:
        with orchestration_lock(lock_cfg, root_task_id):
            await store.update_task(task_id, status="failed", escalation_reason="unknown_tool")
        return {
            "status": "failed",
            "reason": f"unknown_tool:{tool}",
            "task_id": task_id,
            "root_task_id": root_task_id,
        }

    with orchestration_lock(lock_cfg, root_task_id):
        await store.update_task(task_id, status="in_progress", extra={"assigned_tool": tool, "prompt": prompt})

    attempt = 0
    while True:
        attempt += 1
        try:
            response, served_by = await llm_client.complete([{"role": "user", "content": prompt}], tool, cfg)
        except llm_client.NoModelsAvailableError as exc:
            with orchestration_lock(lock_cfg, root_task_id):
                await store.update_task(task_id, status="failed", escalation_reason="tool_unavailable")
            return {
                "status": "failed",
                "reason": f"tool_unavailable: {exc}",
                "task_id": task_id,
                "root_task_id": root_task_id,
            }

        output = response.choices[0].message.content or ""
        status = escalation.parse_status(output, cfg.orchestrator.status_field)
        passed = validators.validate(tool, output)

        decision = escalation.decide(
            config=cfg,
            escalation_tier=model.escalation_tier,
            attempt_number=attempt,
            validation_passed=passed,
            status=status,
        )

        if decision.escalate:
            with orchestration_lock(lock_cfg, root_task_id):
                await store.update_task(task_id, status="escalated", escalation_reason=decision.reason)
            follow_up_goal = (
                f"Original goal: {goal}\n"
                f"Step attempted: dispatched to '{tool}' with prompt: {prompt}\n"
                f"Result: {output}\n"
                f"Escalation reason: {decision.reason}\n"
                "Decide the next step - a different tool, a corrected prompt, or give up."
            )
            return await orchestrate(
                follow_up_goal,
                root_task_id=root_task_id,
                parent_task_id=task_id,
                depth=depth + 1,
                config=cfg,
            )

        if not passed:
            # Within this tier's retry budget - re-attempt the same
            # specialist before escalating (see escalation.decide).
            continue

        with orchestration_lock(lock_cfg, root_task_id):
            await store.update_task(task_id, status="succeeded")
        return {
            "status": "succeeded",
            "result": output,
            "served_by": served_by,
            "task_id": task_id,
            "root_task_id": root_task_id,
        }


async def _plan(goal: str, tool_names: List[str], cfg: Config) -> Dict[str, Any]:
    system = _PLANNER_SYSTEM.format(tools=", ".join(tool_names))
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": goal},
    ]
    try:
        response, _ = await llm_client.complete(messages, cfg.orchestrator.model, cfg)
    except llm_client.NoModelsAvailableError as exc:
        return {"action": "give_up", "reason": f"planner_unavailable: {exc}"}

    text = response.choices[0].message.content or ""
    parsed = _extract_json_object(text)
    if parsed is None:
        logger.warning("Planner returned non-JSON output; giving up. Raw: %s", text[:200])
        return {"action": "give_up", "reason": "planner_returned_unparseable_output"}
    return parsed


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Pull the first balanced top-level ``{...}`` object out of `text`.

    A plain ``text.index("{")`` + ``json.loads(text[start:])`` (the original
    approach) only works when the JSON object runs cleanly to the end of the
    string - it breaks the moment a model wraps its answer in a markdown
    code fence or adds any trailing prose after the object, which is common
    enough (observed live with the Gemini planner) that it isn't an edge
    case worth ignoring. This scans brace depth instead, so surrounding
    fences/prose are simply ignored.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    data = json.loads(candidate)
                except json.JSONDecodeError:
                    return None
                return data if isinstance(data, dict) else None
    return None
