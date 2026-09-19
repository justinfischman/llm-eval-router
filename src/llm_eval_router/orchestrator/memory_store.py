"""Read/write wrapper around the shared ``memory`` MCP server
(@modelcontextprotocol/server-memory) for the orchestrator's task-tree trace
and file-dependency manifest.

The orchestrator runs as its own MCP server process, so it can't reuse the
main router's live ``MCPGateway`` connections - it opens its own short-lived
connection to the same configured server (named by
``OrchestratorConfig.memory_server``, default ``"memory"``) using the
identical transport-building logic the main gateway uses, so behaviour
(secrets, cwd, env) stays consistent between the two.

Entity/relation type names all come from ``OrchestratorConfig.memory`` -
nothing here is a hardcoded taxonomy, matching the generic/content-driven
principle memory-agent was built around. Observations are written as flat
``key:value`` strings (discrete and filterable) rather than prose, per that
same convention.

A single connection to the memory server is opened lazily on first use and
kept open for the lifetime of the orchestrator process, rather than a fresh
``npx @modelcontextprotocol/server-memory`` subprocess per read/write - one
of those per call was measured to blow past a 60s tool-call timeout on its
own. It is never explicitly closed; the process exiting tears the stdio
subprocess down with it, which is fine for a short-lived MCP server host.
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional

from mcp import Client

from llm_eval_router.config import Config, OrchestratorMemoryConfig
from llm_eval_router.mcp_gateway.transports import build_transport

logger = logging.getLogger(__name__)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStoreError(RuntimeError):
    """Raised when the configured memory server can't be reached at all."""


_client: Optional[Client] = None
_client_lock: Optional[asyncio.Lock] = None


def _get_lock() -> asyncio.Lock:
    # Created lazily, inside whichever event loop is actually running, so
    # importing this module before an event loop exists never breaks.
    global _client_lock
    if _client_lock is None:
        _client_lock = asyncio.Lock()
    return _client_lock


async def _get_client(config: Config) -> Client:
    global _client
    async with _get_lock():
        if _client is None:
            server = config.mcp.get_server(config.orchestrator.memory_server)
            if server is None:
                raise MemoryStoreError(
                    f"orchestrator.memory_server '{config.orchestrator.memory_server}' "
                    "is not a configured MCP server."
                )
            transport = build_transport(server)
            client = Client(transport, read_timeout_seconds=server.timeout)
            await client.__aenter__()
            logger.info("Opened persistent connection to memory server '%s'.", server.name)
            _client = client
        return _client


@asynccontextmanager
async def memory_client(config: Config) -> AsyncIterator[Client]:
    """Yield the shared, persistent connection. Does NOT close it on exit -
    see the module docstring."""
    client = await _get_client(config)
    yield client


def _obs(**kv: Any) -> List[str]:
    """``key:value`` observation strings, skipping unset values."""
    return [f"{k}:{v}" for k, v in kv.items() if v is not None]


def _first_entity(call_tool_result: Any) -> Optional[Dict[str, Any]]:
    """``open_nodes`` returns a CallToolResult whose text content is a JSON
    graph ``{"entities": [...], "relations": [...]}``; pull the first
    entity, if any."""
    for block in getattr(call_tool_result, "content", None) or []:
        text = getattr(block, "text", None)
        if not text:
            continue
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            continue
        entities = data.get("entities") or []
        if entities:
            return entities[0]
    return None


class MemoryStore:
    """One logical session against the memory graph, scoped to one config."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._names: OrchestratorMemoryConfig = config.orchestrator.memory

    # -- task-tree nodes ---------------------------------------------
    async def create_task_node(
        self,
        task_id: str,
        *,
        parent_task_id: Optional[str],
        depth: int,
        goal: Optional[str] = None,
        assigned_tool: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> None:
        observations = _obs(
            status="planning",
            depth=depth,
            assigned_tool=assigned_tool,
            goal=goal,
            prompt=prompt,
            created_at=now_iso(),
        )
        async with memory_client(self._config) as client:
            await client.call_tool(
                "create_entities",
                {
                    "entities": [
                        {
                            "name": task_id,
                            "entityType": self._names.entity_type_task,
                            "observations": observations,
                        }
                    ]
                },
            )
            if parent_task_id is not None:
                await client.call_tool(
                    "create_relations",
                    {
                        "relations": [
                            {
                                "from": parent_task_id,
                                "to": task_id,
                                "relationType": self._names.relation_parent_child,
                            }
                        ]
                    },
                )

    async def update_task(
        self,
        task_id: str,
        *,
        status: Optional[str] = None,
        escalation_reason: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        observations = _obs(status=status, escalation_reason=escalation_reason, updated_at=now_iso())
        for k, v in (extra or {}).items():
            if v is not None:
                observations.append(f"{k}:{v}")
        if not observations:
            return
        async with memory_client(self._config) as client:
            await client.call_tool(
                "add_observations",
                {"observations": [{"entityName": task_id, "contents": observations}]},
            )

    async def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        async with memory_client(self._config) as client:
            result = await client.call_tool("open_nodes", {"names": [task_id]})
        return _first_entity(result)

    # -- manifest (file entries) --------------------------------------
    async def record_modification(self, file_path: str, task_id: str) -> None:
        """Mark ``file_path`` as touched by ``task_id``.

        Call this from wherever a specialist tool's result is accepted, so
        the manifest stays current without the orchestrator having to guess
        which files a step actually changed.
        """
        async with memory_client(self._config) as client:
            await client.call_tool(
                "create_entities",
                {
                    "entities": [
                        {"name": file_path, "entityType": self._names.entity_type_file, "observations": []}
                    ]
                },
            )
            await client.call_tool(
                "add_observations",
                {
                    "observations": [
                        {
                            "entityName": file_path,
                            "contents": _obs(last_modified_by_task=task_id, last_modified_at=now_iso()),
                        }
                    ]
                },
            )

    async def mark_stale(self, changed_file: str, dependent_file: str, task_id: str, reason: str) -> None:
        """Record that ``dependent_file`` is now stale because ``changed_file``
        changed. Real dependency resolution (which files actually depend on
        which) is intentionally not decided here - the natural source for
        that is the ``codebase-memory`` MCP server's own graph, which
        already indexes real callers/dependents for this repo; call this
        once per dependent it reports rather than guessing from filenames.
        """
        async with memory_client(self._config) as client:
            await client.call_tool(
                "create_entities",
                {
                    "entities": [
                        {"name": dependent_file, "entityType": self._names.entity_type_file, "observations": []}
                    ]
                },
            )
            await client.call_tool(
                "create_relations",
                {
                    "relations": [
                        {"from": changed_file, "to": dependent_file, "relationType": self._names.relation_invalidates}
                    ]
                },
            )
            await client.call_tool(
                "add_observations",
                {
                    "observations": [
                        {
                            "entityName": dependent_file,
                            "contents": _obs(stale_since_task=task_id, stale_reason=reason),
                        }
                    ]
                },
            )

    async def get_file(self, file_path: str) -> Optional[Dict[str, Any]]:
        async with memory_client(self._config) as client:
            result = await client.call_tool("open_nodes", {"names": [file_path]})
        return _first_entity(result)
