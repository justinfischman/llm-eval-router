"""SQLite response cache for safe completed chat responses."""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional

from llm_eval_router.config import Config
from llm_eval_router.logging_config import structured_event

logger = logging.getLogger(__name__)


class ResponseCache:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._path = Path(config.cache.path).expanduser()

    def get(self, key: str) -> Optional[dict[str, object]]:
        if not self._config.cache.enabled:
            structured_event(logger, "response_cache.get.skipped", key=key, reason="disabled")
            return None
        self._init()
        expires_after = time.time() - self._config.cache.ttl_seconds
        with sqlite3.connect(self._path) as conn:
            row = conn.execute(
                "select payload, created_at from responses where key = ?",
                (key,),
            ).fetchone()
        if row is None or float(row[1]) < expires_after:
            structured_event(
                logger,
                "response_cache.get.miss",
                key=key,
                expired=row is not None,
            )
            return None
        payload = json.loads(str(row[0]))
        structured_event(logger, "response_cache.get.hit", key=key)
        return payload if isinstance(payload, dict) else None

    def set(self, key: str, payload: dict[str, object]) -> None:
        if not self._config.cache.enabled:
            structured_event(logger, "response_cache.set.skipped", key=key, reason="disabled")
            return
        self._init()
        with sqlite3.connect(self._path) as conn:
            conn.execute(
                "insert or replace into responses(key, created_at, payload) values (?, ?, ?)",
                (key, time.time(), json.dumps(payload, sort_keys=True)),
            )
        structured_event(logger, "response_cache.set", key=key)

    def clear(self) -> int:
        if not self._config.cache.enabled:
            structured_event(logger, "response_cache.clear.skipped", reason="disabled")
            return 0
        self._init()
        with sqlite3.connect(self._path) as conn:
            row = conn.execute("select count(*) from responses").fetchone()
            conn.execute("delete from responses")
        removed = int(row[0]) if row else 0
        structured_event(logger, "response_cache.clear", removed=removed)
        return removed

    def delete_expired(self) -> int:
        if not self._config.cache.enabled:
            structured_event(logger, "response_cache.delete_expired.skipped", reason="disabled")
            return 0
        self._init()
        expires_after = time.time() - self._config.cache.ttl_seconds
        with sqlite3.connect(self._path) as conn:
            before = conn.total_changes
            conn.execute("delete from responses where created_at < ?", (expires_after,))
            removed = conn.total_changes - before
        structured_event(logger, "response_cache.delete_expired", removed=removed)
        return removed

    def stats(self) -> dict[str, object]:
        if not self._config.cache.enabled:
            structured_event(logger, "response_cache.stats", enabled=False, entries=0, path=str(self._path))
            return {"enabled": False, "entries": 0, "path": str(self._path)}
        self._init()
        with sqlite3.connect(self._path) as conn:
            row = conn.execute("select count(*), min(created_at), max(created_at) from responses").fetchone()
        stats = {
            "enabled": True,
            "entries": int(row[0]) if row else 0,
            "oldest": row[1] if row else None,
            "newest": row[2] if row else None,
            "path": str(self._path),
        }
        structured_event(logger, "response_cache.stats", stats=stats)
        return stats

    def _init(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._path) as conn:
            conn.execute(
                "create table if not exists responses("
                "key text primary key, created_at real not null, payload text not null)"
            )


def cache_key(messages: list[dict[str, object]], model_name: str, kwargs: dict[str, object]) -> str:
    data = {
        "messages": messages,
        "model": model_name,
        "kwargs": kwargs,
    }
    raw = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
