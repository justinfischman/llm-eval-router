"""Connect to many MCP servers at once and present their tools as one set.

Design notes:

- Servers connect **concurrently**, each with its own timeout. A server that
  is down or slow is logged and skipped rather than blocking startup — the
  same degradation philosophy as the model fallback chain.
- Tools are namespaced ``server.tool`` internally. The wire name sent to an
  LLM replaces ``.`` with ``__`` because the OpenAI/Anthropic function-name
  grammar rejects dots; the mapping between the two is built in one pass so
  the two views cannot drift.
- Each connection is owned by its own long-lived **supervisor task**, which
  opens the session, reports readiness, then parks until shutdown. This is
  required, not stylistic: the underlying transports are anyio cancel
  scopes, and anyio raises "Attempted to exit cancel scope in a different
  task" if a session is opened in one task and closed in another. Entering
  every client from a shared ``AsyncExitStack`` under ``asyncio.gather``
  does exactly that, so the stack is per-connection and lives inside the
  task that created it.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mcp import Client
from mcp_types import CallToolResult, Tool

from llm_eval_router.config import MCPConfig, MCPServerConfig
from llm_eval_router.mcp_gateway.transports import build_transport

logger = logging.getLogger(__name__)

# `.` is not allowed in an OpenAI/Anthropic function name.
WIRE_SEPARATOR = "__"


def to_wire_name(qualified_name: str) -> str:
    """``git.status`` -> ``git__status`` (safe for a function-call name)."""
    return qualified_name.replace(".", WIRE_SEPARATOR)


# Servers whose results are a cache/index over the real filesystem, not
# ground truth about it — see ADVISORY_NAMESPACES's own docstring in
# policy.py for the full reasoning. Imported here (rather than the other
# way around) because this module is what actually builds tool
# descriptions and handles call results; policy.py just classifies
# namespaces, the same role it already plays for DANGEROUS_NAMESPACES.
from llm_eval_router.mcp_gateway.policy import ADVISORY_NAMESPACES

ADVISORY_CAVEAT = (
    "Supplementary context only - NOT authoritative for whether a file or "
    "directory exists. Reach for filesystem/bash first to check existence "
    "or list contents; use this only afterward, to ask a genuine semantic "
    "question (e.g. 'where is X implemented', 'what calls Y'). An empty, "
    "zero-result, or 'not indexed' response here does not mean the files "
    "are missing - it means this index has nothing to say, which is a "
    "different thing. Verify with filesystem/bash before concluding "
    "anything doesn't exist."
)

# Substrings that show up in this project's own advisory-namespace tools
# when a call comes back empty - grounded in what codebase-memory actually
# returns (`"results: 0"`, `"total_results: 0"` on a real but unmatched
# query; `"not found or not indexed"` when the project was never indexed
# at all), not a guess at some generic error format. A heuristic, not a
# parser - a false negative here just means the model doesn't get the
# extra nudge on a miss it might have spotted anyway from the numbers.
_MISS_MARKERS = (
    "results: 0",
    "total_results: 0",
    "not found or not indexed",
    "no matches",
    "0 results",
)


def _looks_like_a_miss(result: "ToolResult") -> bool:
    """Whether an advisory-namespace tool's result reads like "nothing here"
    - worth repeating the authoritative-tool reminder for, right at the
    moment a model is most likely to (wrongly) treat it as settled."""
    if result.is_error:
        return True
    lowered = result.text.lower()
    return any(marker in lowered for marker in _MISS_MARKERS)


@dataclass
class GatewayTool:
    """One upstream tool, plus the identity it is exposed under."""

    server: str
    tool: Tool
    qualified_name: str  # server.tool
    wire_name: str       # server__tool

    @property
    def name(self) -> str:
        return self.tool.name

    @property
    def description(self) -> str:
        return self.tool.description or ""

    def openai_schema(self) -> Dict[str, Any]:
        """Render as an OpenAI/Ollama function-calling tool definition."""
        schema = self.tool.input_schema or {"type": "object", "properties": {}}
        description = f"[{self.server}] {self.description}".strip()
        if self.server in ADVISORY_NAMESPACES:
            # Said once, up front, in the one place every model actually
            # reads before deciding whether to call this tool at all - the
            # description. The reactive half of this (a reminder on an
            # actual miss) lives in MCPGateway.call_tool, since that's the
            # only place a *result* is seen.
            description = f"{description}\n\n{ADVISORY_CAVEAT}"
        return {
            "type": "function",
            "function": {
                "name": self.wire_name,
                # Prefix the origin so the model can tell two similarly named
                # tools apart when several servers expose e.g. `search`.
                "description": description,
                "parameters": schema,
            },
        }


@dataclass
class ToolResult:
    """Normalised result of a tool call, ready to feed back to a model."""

    qualified_name: str
    text: str
    is_error: bool = False
    structured: Optional[Any] = None

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass
class ServerStatus:
    """Outcome of trying to connect to one server."""

    name: str
    connected: bool
    tool_count: int = 0
    error: Optional[str] = None


@dataclass
class _Connection:
    """A live client session for one server."""

    config: MCPServerConfig
    client: Client
    tools: List[GatewayTool] = field(default_factory=list)


def result_to_text(result: CallToolResult) -> str:
    """Flatten an MCP tool result into plain text for an LLM message.

    Text blocks are concatenated; any non-text block is summarised by kind so
    the model knows something was returned without being handed raw bytes.
    """
    parts: List[str] = []
    for block in result.content or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
            continue
        kind = getattr(block, "type", None) or type(block).__name__
        parts.append(f"[{kind} content omitted]")

    if not parts and result.structured_content is not None:
        import json

        return json.dumps(result.structured_content, indent=2, default=str)

    return "\n".join(parts).strip()


class MCPGateway:
    """Owns every MCP client session and the aggregated tool catalogue."""

    def __init__(self, mcp_config: MCPConfig) -> None:
        self._config = mcp_config
        self._connections: Dict[str, _Connection] = {}
        self._by_qualified: Dict[str, GatewayTool] = {}
        self._by_wire: Dict[str, GatewayTool] = {}
        self._statuses: List[ServerStatus] = []
        self._started = False
        # One supervisor task per connected server; each owns that server's
        # session for its whole lifetime.
        self._supervisors: List[asyncio.Task] = []
        # Set to ask every supervisor to unwind inside its own task.
        self._shutdown = asyncio.Event()

    # -- lifecycle -------------------------------------------------------
    async def start(self) -> List[ServerStatus]:
        """Connect to every enabled server concurrently.

        Never raises for an individual server failure — the returned statuses
        report what happened so the caller can log or display it.
        """
        if self._started:
            return self._statuses
        self._started = True

        enabled = [s for s in self._config.servers if s.enabled]
        if not enabled:
            return []

        # Each server gets a supervisor task plus a future it resolves once the
        # session is either ready or known to have failed. Waiting on the
        # futures (not the tasks) lets startup proceed while the tasks stay
        # alive holding their sessions open.
        ready: List[asyncio.Future] = []
        for server in enabled:
            future: asyncio.Future = asyncio.get_running_loop().create_future()
            ready.append(future)
            self._supervisors.append(
                asyncio.create_task(
                    self._supervise(server, future), name=f"mcp-{server.name}"
                )
            )

        results = await asyncio.gather(*ready, return_exceptions=True)

        statuses: List[ServerStatus] = []
        for server, outcome in zip(enabled, results):
            if isinstance(outcome, ServerStatus):
                statuses.append(outcome)
            else:  # pragma: no cover - defensive
                statuses.append(
                    ServerStatus(name=server.name, connected=False, error=str(outcome))
                )

        self._statuses = statuses
        self._reindex()
        return statuses

    async def _supervise(
        self, server: MCPServerConfig, ready: asyncio.Future
    ) -> None:
        """Own one server's session for the gateway's whole lifetime.

        Opens the connection, resolves ``ready`` with a status, then waits for
        the shutdown signal. The session is closed here, in the same task that
        opened it, which is what anyio's cancel scopes require.
        """
        try:
            transport = build_transport(server)
            client = Client(transport, read_timeout_seconds=server.timeout)

            async with AsyncExitStack() as stack:
                # Entering the client performs the MCP handshake.
                await asyncio.wait_for(
                    stack.enter_async_context(client),
                    timeout=self._config.connect_timeout,
                )
                listed = await asyncio.wait_for(
                    client.list_tools(), timeout=self._config.connect_timeout
                )

                namespace = server.namespace
                tools = [
                    GatewayTool(
                        server=namespace,
                        tool=tool,
                        qualified_name=f"{namespace}.{tool.name}",
                        wire_name=to_wire_name(f"{namespace}.{tool.name}"),
                    )
                    for tool in listed.tools
                ]
                self._connections[server.name] = _Connection(
                    config=server, client=client, tools=tools
                )
                logger.info(
                    "MCP server '%s' connected with %d tool(s).",
                    server.name,
                    len(tools),
                )
                if not ready.done():
                    ready.set_result(
                        ServerStatus(
                            name=server.name, connected=True, tool_count=len(tools)
                        )
                    )

                # Park here holding the session open until aclose() fires.
                await self._shutdown.wait()

        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            message = f"timed out after {self._config.connect_timeout}s"
            logger.warning("MCP server '%s' %s — skipping.", server.name, message)
            if not ready.done():
                ready.set_result(
                    ServerStatus(name=server.name, connected=False, error=message)
                )
        except Exception as exc:  # noqa: BLE001 - one bad server must not abort startup
            logger.warning(
                "MCP server '%s' failed to connect (%s) — skipping.", server.name, exc
            )
            logger.debug("MCP server '%s' connect failure detail:", server.name, exc_info=True)
            if not ready.done():
                ready.set_result(
                    ServerStatus(name=server.name, connected=False, error=str(exc))
                )
        finally:
            self._connections.pop(server.name, None)

    def _reindex(self) -> None:
        """Rebuild the qualified/wire lookup tables, resolving collisions.

        Namespacing makes a qualified collision impossible unless two servers
        share a ``tool_prefix``; a wire collision is still possible because
        ``a.b_c`` and ``a_b.c`` both flatten to ``a__b_c``. Both are suffixed
        deterministically so names are stable across restarts.
        """
        self._by_qualified.clear()
        self._by_wire.clear()

        for connection in self._connections.values():
            for gateway_tool in connection.tools:
                qualified = gateway_tool.qualified_name
                if qualified in self._by_qualified:
                    suffix = 2
                    while f"{qualified}#{suffix}" in self._by_qualified:
                        suffix += 1
                    logger.warning(
                        "Duplicate MCP tool '%s'; exposing the second as '%s#%d'.",
                        qualified,
                        qualified,
                        suffix,
                    )
                    qualified = f"{qualified}#{suffix}"
                    gateway_tool.qualified_name = qualified

                wire = to_wire_name(qualified)
                if wire in self._by_wire:
                    suffix = 2
                    while f"{wire}_{suffix}" in self._by_wire:
                        suffix += 1
                    wire = f"{wire}_{suffix}"
                gateway_tool.wire_name = wire

                self._by_qualified[qualified] = gateway_tool
                self._by_wire[wire] = gateway_tool

    async def aclose(self) -> None:
        """Tear down every session, subprocess and HTTP client.

        Signals the supervisors rather than cancelling them, so each session
        unwinds inside the task that opened it. Cancellation is only used as a
        backstop for a supervisor that ignores the signal.
        """
        self._shutdown.set()
        if self._supervisors:
            done, pending = await asyncio.wait(self._supervisors, timeout=10.0)
            for task in pending:  # pragma: no cover - slow/wedged server
                logger.warning("MCP supervisor %s did not exit; cancelling.", task.get_name())
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                exc = task.exception()
                if exc is not None:  # pragma: no cover - logged, not fatal
                    logger.warning(
                        "MCP supervisor %s exited with %s", task.get_name(), exc
                    )

        self._supervisors.clear()
        self._connections.clear()
        self._by_qualified.clear()
        self._by_wire.clear()
        self._started = False
        self._shutdown = asyncio.Event()

    async def __aenter__(self) -> "MCPGateway":
        await self.start()
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.aclose()

    # -- introspection ---------------------------------------------------
    @property
    def statuses(self) -> List[ServerStatus]:
        return list(self._statuses)

    def tools(self) -> List[GatewayTool]:
        """Every aggregated tool, sorted for stable output."""
        return sorted(self._by_qualified.values(), key=lambda t: t.qualified_name)

    def get(self, name: str) -> Optional[GatewayTool]:
        """Look up a tool by qualified *or* wire name."""
        return self._by_qualified.get(name) or self._by_wire.get(name)

    def openai_schemas(self, policy: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Tool definitions for a completion request, filtered by policy."""
        tools = self.tools()
        if policy is not None:
            tools = [t for t in tools if policy.permits(t.qualified_name)]
        return [t.openai_schema() for t in tools]

    # -- invocation ------------------------------------------------------
    async def call_tool(
        self, name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> ToolResult:
        """Call a tool by qualified or wire name.

        Failures come back as an error-flagged :class:`ToolResult` rather than
        raising, because the tool loop has to hand the failure to the model as
        a normal tool message so it can recover or explain itself.
        """
        gateway_tool = self.get(name)
        if gateway_tool is None:
            logger.warning("Tool call requested unknown tool '%s'.", name)
            return ToolResult(
                qualified_name=name,
                text=f"Unknown tool '{name}'.",
                is_error=True,
            )

        connection = self._connection_for(gateway_tool)
        if connection is None:  # pragma: no cover - defensive
            logger.warning(
                "Tool '%s' has no live connection (server disconnected?).",
                gateway_tool.qualified_name,
            )
            return ToolResult(
                qualified_name=gateway_tool.qualified_name,
                text=f"No live connection for tool '{gateway_tool.qualified_name}'.",
                is_error=True,
            )

        # Arg *keys* only, never values - arguments routinely carry file
        # contents, shell commands or secrets that don't belong in a log.
        arg_keys = sorted((arguments or {}).keys())
        started = time.monotonic()
        logger.info("Tool call start: '%s' args=%s", gateway_tool.qualified_name, arg_keys)

        def _with_advisory_reminder(result: ToolResult) -> ToolResult:
            """Applied to every outcome below (timeout, crash, or a normal
            reply) - a miss from an advisory-namespace tool gets the
            authoritative-tool reminder appended right onto the result text
            the model is about to read, not just left to the tool's static
            description to have already sunk in."""
            if gateway_tool.server in ADVISORY_NAMESPACES and _looks_like_a_miss(result):
                result.text = f"{result.text}\n\n[reminder] {ADVISORY_CAVEAT}"
            return result

        try:
            result = await asyncio.wait_for(
                connection.client.call_tool(gateway_tool.name, arguments or {}),
                timeout=connection.config.timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Tool call timeout: '%s' after %.1fs (limit %.1fs)",
                gateway_tool.qualified_name,
                time.monotonic() - started,
                connection.config.timeout,
            )
            return _with_advisory_reminder(
                ToolResult(
                    qualified_name=gateway_tool.qualified_name,
                    text=(
                        f"Tool '{gateway_tool.qualified_name}' timed out after "
                        f"{connection.config.timeout}s."
                    ),
                    is_error=True,
                )
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the model instead
            # The model only gets str(exc); the full traceback goes to the
            # log, which is the whole point - a tool crash used to leave no
            # server-side trace of what actually happened.
            logger.exception("Tool call failed: '%s'", gateway_tool.qualified_name)
            return _with_advisory_reminder(
                ToolResult(
                    qualified_name=gateway_tool.qualified_name,
                    text=f"Tool '{gateway_tool.qualified_name}' failed: {exc}",
                    is_error=True,
                )
            )

        elapsed_ms = (time.monotonic() - started) * 1000
        result_text = result_to_text(result)

        if (
            result.is_error
            and gateway_tool.name == "write_file"
            and "ENOENT" in result_text
            and isinstance(arguments, dict)
            and arguments.get("path")
        ):
            # Not restricted to a specific server by name - any MCP server
            # exposing sibling `write_file` / `create_directory` tools with
            # this exact split of responsibility (write_file does not
            # create parent directories, create_directory does) gets the
            # same recovery. `_recover_missing_parent_directory` itself
            # no-ops if this server doesn't actually have a
            # `create_directory` tool.
            # A small model asked to scaffold something reliably tries
            # write_file before create_directory - it has no innate sense
            # that one auto-creates parent directories and the other
            # doesn't, and once this fails a couple of small local models
            # have been observed giving up on tools entirely and just
            # fabricating a "done!" answer instead of retrying correctly.
            # Since the fix is mechanical and unambiguous (create the
            # missing parent, then repeat the exact same write), do it here
            # rather than spend the model's limited, unreliable iteration
            # budget on something it doesn't need to reason about at all.
            recovered = await self._recover_missing_parent_directory(
                connection, gateway_tool, arguments
            )
            if recovered is not None:
                result, result_text = recovered

        if result.is_error:
            logger.warning(
                "Tool call returned an error: '%s' in %.1fms",
                gateway_tool.qualified_name,
                elapsed_ms,
            )
        else:
            logger.info(
                "Tool call ok: '%s' in %.1fms", gateway_tool.qualified_name, elapsed_ms
            )

        return _with_advisory_reminder(
            ToolResult(
                qualified_name=gateway_tool.qualified_name,
                text=result_text,
                is_error=bool(result.is_error),
                structured=result.structured_content,
            )
        )

    async def _recover_missing_parent_directory(
        self,
        connection: "_Connection",
        gateway_tool: GatewayTool,
        arguments: Dict[str, Any],
    ) -> Optional[tuple]:
        """One-shot self-heal for `filesystem.write_file` failing with
        ENOENT because its parent directory doesn't exist yet.

        Creates the parent with `create_directory` (which, unlike
        `write_file`, does create intermediate directories) and repeats the
        exact same write once. Returns `(result, text)` if the retry ran at
        all - whether or not it ultimately succeeded, so a real remaining
        failure (e.g. a permissions problem behind the missing directory)
        still surfaces normally - or `None` if recovery couldn't even be
        attempted (no `create_directory` tool on this server, or the parent
        path couldn't be worked out), leaving the original error untouched.
        """
        from pathlib import PurePosixPath

        path = str(arguments.get("path", ""))
        parent = str(PurePosixPath(path).parent)
        if not parent or parent == path:
            return None

        create_dir_tool = self.get(f"{gateway_tool.server}.create_directory")
        if create_dir_tool is None:
            return None

        try:
            mkdir_result = await asyncio.wait_for(
                connection.client.call_tool(create_dir_tool.name, {"path": parent}),
                timeout=connection.config.timeout,
            )
        except Exception:  # noqa: BLE001 - create_directory itself failed to even run
            logger.debug(
                "Could not auto-create missing parent '%s' for a failed write_file call.",
                parent,
            )
            return None

        if mkdir_result.is_error:
            return None

        logger.info(
            "Auto-created missing parent directory '%s' after a failed write_file call; retrying the write.",
            parent,
        )
        try:
            retried = await asyncio.wait_for(
                connection.client.call_tool(gateway_tool.name, arguments),
                timeout=connection.config.timeout,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "Retry of '%s' after auto-mkdir failed", gateway_tool.qualified_name
            )
            return (
                CallToolResult(content=[], structured_content=None, is_error=True),
                f"Tool '{gateway_tool.qualified_name}' failed on retry after auto-creating '{parent}': {exc}",
            )
        return retried, result_to_text(retried)

    def _connection_for(self, gateway_tool: GatewayTool) -> Optional[_Connection]:
        """Find the connection whose namespace owns this tool."""
        for connection in self._connections.values():
            if connection.config.namespace == gateway_tool.server:
                return connection
        return None
