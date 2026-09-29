"""Runtime model health used by generic automatic routing."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from llm_eval_router.config import Config, ModelConfig, Provider, Tier


_RETRY_AFTER = re.compile(r"retry(?:\s|-)?(?:after|in)[^\d]*(\d+)", re.IGNORECASE)


def _int_field(raw: dict[str, object], key: str, default: int = 0) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float, str)):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _float_field(raw: dict[str, object], key: str, default: float = 0.0) -> float:
    value = raw.get(key, default)
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float, str)):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _str_field(raw: dict[str, object], key: str) -> str | None:
    value = raw.get(key)
    return value if isinstance(value, str) else None


@dataclass(frozen=True)
class ModelRuntimeState:
    successes: int = 0
    failures: int = 0
    total_latency_ms: float = 0.0
    total_tokens: int = 0
    cooldown_until: float = 0.0
    last_error: str | None = None

    @property
    def attempts(self) -> int:
        return self.successes + self.failures

    @property
    def success_rate(self) -> float:
        if self.attempts == 0:
            return 1.0
        return self.successes / self.attempts

    @property
    def average_latency_ms(self) -> float:
        if self.successes == 0:
            return 0.0
        return self.total_latency_ms / self.successes

    def is_cooled_down(self, now: float | None = None) -> bool:
        return self.cooldown_until > (now or time.time())


class ModelStateStore:
    """Small JSON-backed state store; absence/corruption means empty state."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._path = Path(config.smart_routing.state_file).expanduser()

    def get(self, model_name: str) -> ModelRuntimeState:
        raw = self._read().get(model_name, {})
        return ModelRuntimeState(
            successes=_int_field(raw, "successes"),
            failures=_int_field(raw, "failures"),
            total_latency_ms=_float_field(raw, "total_latency_ms"),
            total_tokens=_int_field(raw, "total_tokens"),
            cooldown_until=_float_field(raw, "cooldown_until"),
            last_error=_str_field(raw, "last_error"),
        )

    def available(self, model_name: str) -> bool:
        return not self.get(model_name).is_cooled_down()

    def all(self) -> dict[str, ModelRuntimeState]:
        return {name: self.get(name) for name in self._read()}

    def score(self, model: ModelConfig) -> float:
        state = self.get(model.name)
        if not model.enabled or state.is_cooled_down():
            return float("-inf")
        cfg = self._config.smart_routing
        latency_penalty = (state.average_latency_ms / 1000.0) * cfg.latency_weight
        score = state.success_rate * cfg.success_weight - state.failures * cfg.failure_penalty
        score -= latency_penalty
        if model.provider == Provider.OLLAMA:
            score += cfg.local_bonus
        if model.tier == Tier.FREE:
            score += cfg.free_bonus
        score += model.priority + model.cost_weight
        return score

    def record_success(
        self,
        model_name: str,
        latency_ms: float,
        total_tokens: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        data = self._read()
        state = self.get(model_name)
        data[model_name] = {
            "successes": state.successes + 1,
            "failures": state.failures,
            "total_latency_ms": state.total_latency_ms + latency_ms,
            "total_tokens": state.total_tokens + total_tokens,
            "prompt_tokens": _int_field(data.get(model_name, {}), "prompt_tokens") + prompt_tokens,
            "completion_tokens": _int_field(data.get(model_name, {}), "completion_tokens") + completion_tokens,
            "cooldown_until": 0.0,
            "last_error": None,
        }
        self._write(data)

    def record_usage(
        self,
        model_name: str,
        total_tokens: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        data = self._read()
        state = self.get(model_name)
        raw = data.get(model_name, {})
        data[model_name] = {
            "successes": state.successes,
            "failures": state.failures,
            "total_latency_ms": state.total_latency_ms,
            "total_tokens": state.total_tokens + total_tokens,
            "prompt_tokens": _int_field(raw, "prompt_tokens") + prompt_tokens,
            "completion_tokens": _int_field(raw, "completion_tokens") + completion_tokens,
            "cooldown_until": state.cooldown_until,
            "last_error": state.last_error,
        }
        self._write(data)

    def record_failure(self, model_name: str, exc: Exception) -> None:
        data = self._read()
        state = self.get(model_name)
        cooldown = self._cooldown_until(exc)
        data[model_name] = {
            "successes": state.successes,
            "failures": state.failures + 1,
            "total_latency_ms": state.total_latency_ms,
            "total_tokens": state.total_tokens,
            "cooldown_until": cooldown,
            "last_error": str(exc)[:1000],
        }
        self._write(data)

    def cooldown(self, model_name: str, seconds: int, reason: str) -> None:
        data = self._read()
        state = self.get(model_name)
        data[model_name] = {
            "successes": state.successes,
            "failures": state.failures,
            "total_latency_ms": state.total_latency_ms,
            "total_tokens": state.total_tokens,
            "cooldown_until": time.time() + max(1, seconds),
            "last_error": reason,
        }
        self._write(data)

    def reset(self, model_name: str | None = None) -> None:
        if model_name is None:
            self._write({})
            return
        data = self._read()
        data.pop(model_name, None)
        self._write(data)

    def _cooldown_until(self, exc: Exception) -> float:
        retry_after = _retry_after_seconds(exc)
        seconds = retry_after or self._config.smart_routing.failure_cooldown_seconds
        return time.time() + min(seconds, self._config.smart_routing.retry_after_max_seconds)

    def _read(self) -> dict[str, dict[str, object]]:
        try:
            if not self._path.exists():
                return {}
            raw = json.loads(self._path.read_text())
            if isinstance(raw, dict):
                return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
        except (OSError, json.JSONDecodeError):
            return {}
        return {}

    def _write(self, data: dict[str, dict[str, object]]) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(f"{self._path.suffix}.tmp")
            tmp.write_text(json.dumps(data, sort_keys=True))
            os.replace(tmp, self._path)
        except OSError:
            return


def _retry_after_seconds(exc: Exception) -> Optional[int]:
    value = getattr(exc, "retry_after", None)
    if isinstance(value, (int, float)):
        return max(1, int(value))
    match = _RETRY_AFTER.search(str(exc))
    if match is None:
        return None
    return max(1, int(match.group(1)))
