"""Advisory file lock guarding read-modify-write sequences against the
orchestrator's memory-graph state (task-tree nodes, manifest entries).

Config-driven (see ``OrchestratorConfig.lock``): only a ``file`` backend
today, kept as an explicit field so a different backend can be added later
without touching call sites. Scope ``per_root_task`` (the default) means two
unrelated orchestration runs never contend for the same lock file - only
siblings inside the same recursive tree do, since a race is only possible
when two branches of the same tree touch the graph concurrently. Scope
``global`` collapses every key to one shared lock file instead.
"""
from __future__ import annotations

import contextlib
import logging
import os
import time
from pathlib import Path
from typing import Iterator

from llm_eval_router.config import LockConfig

logger = logging.getLogger(__name__)


class LockTimeoutError(RuntimeError):
    """Raised when a lock could not be acquired within its configured timeout."""


def _lock_path(config: LockConfig, key: str) -> Path:
    base = Path(config.path).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    safe_key = key.replace("/", "_").replace(os.sep, "_")
    return base / f"{safe_key}.lock"


def _reclaim_if_stale(path: Path, stale_after_seconds: float) -> None:
    """A lock file left behind by a crashed process is reclaimed once it's
    older than ``stale_after_seconds``.

    ``flock`` only blocks a *live* holder, so a crashed process's lock would
    otherwise never be released. Deleting the file while a live holder still
    has it open is safe: that holder keeps its lock on the now-unlinked
    inode, and the next acquirer opens a fresh file/inode - no live critical
    section is ever broken by this.
    """
    try:
        age = time.time() - path.stat().st_mtime
    except FileNotFoundError:
        return
    if age > stale_after_seconds:
        logger.warning("Reclaiming stale orchestrator lock: %s (age %.0fs)", path, age)
        with contextlib.suppress(OSError):
            path.unlink()


@contextlib.contextmanager
def orchestration_lock(config: LockConfig, root_task_id: str) -> Iterator[None]:
    """Serialize access to one root task's graph state for the ``with`` block."""
    key = "global" if config.scope == "global" else root_task_id
    path = _lock_path(config, key)

    if os.name == "nt":  # pragma: no cover - no POSIX flock on Windows
        logger.warning(
            "File locking is a no-op on Windows in this build; concurrent "
            "orchestrator writes are not yet serialized here."
        )
        yield
        return

    import fcntl

    _reclaim_if_stale(path, config.stale_after_seconds)

    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.monotonic() + config.timeout_seconds
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise LockTimeoutError(
                        f"Could not acquire orchestrator lock '{key}' within "
                        f"{config.timeout_seconds}s."
                    )
                time.sleep(0.05)
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
