"""Unit tests for the logging setup: level resolution, idempotency, the
request-id filter, and that the file handler is actually a file we can read
back (the whole point of having one alongside the console handler).
"""
from __future__ import annotations

import json
import logging

import pytest

from llm_eval_router import logging_config, request_context
from llm_eval_router.logging_config import configure_logging


@pytest.fixture(autouse=True)
def _reset_logging_state():
    """Every test gets a clean root logger and a fresh `_configured` flag,
    so tests can't see each other's handlers or short-circuit on the
    idempotency guard."""
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    was_configured = logging_config._configured
    logging_config._configured = False
    yield
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in original_handlers:
        root.addHandler(h)
    root.setLevel(original_level)
    logging_config._configured = was_configured


def test_configure_logging_creates_console_and_file_handlers(tmp_path):
    log_file = tmp_path / "router.log"
    event_log_file = tmp_path / "router-events.jsonl"
    configure_logging(level="INFO", log_file=log_file, event_log_file=event_log_file)

    root = logging.getLogger()
    kinds = {type(h).__name__ for h in root.handlers}
    assert "StreamHandler" in kinds
    assert "RotatingFileHandler" in kinds
    assert log_file.exists()
    assert event_log_file.exists()


def test_configure_logging_is_idempotent_by_default(tmp_path):
    """A second call without force=True must not double up handlers - this
    is what keeps repeated `create_app()` calls (every test, every `serve`)
    from accumulating duplicate log lines."""
    log_file = tmp_path / "router.log"
    configure_logging(level="INFO", log_file=log_file)
    handler_count = len(logging.getLogger().handlers)

    configure_logging(level="DEBUG", log_file=tmp_path / "other.log")

    assert len(logging.getLogger().handlers) == handler_count


def test_configure_logging_force_reconfigures(tmp_path):
    """force=True is how `serve` applies config.yaml's log_level after the
    CLI callback already configured logging once with a default. It clears
    whatever handlers configure_logging previously attached and replaces
    them with exactly one console + one file handler - not additive."""
    log_file_a = tmp_path / "a.log"
    log_file_b = tmp_path / "b.log"
    configure_logging(level="INFO", log_file=log_file_a)

    configure_logging(level="DEBUG", log_file=log_file_b, force=True)

    root = logging.getLogger()
    kinds = [type(h).__name__ for h in root.handlers]
    assert kinds.count("StreamHandler") == 1
    assert kinds.count("RotatingFileHandler") == 2

    logger = logging.getLogger("llm_eval_router.test")
    logger.debug("should land in b.log, not a.log")
    for h in root.handlers:
        if hasattr(h, "flush"):
            h.flush()
    assert "should land in b.log" in log_file_b.read_text()
    assert not log_file_a.read_text() or "should land in b.log" not in log_file_a.read_text()


def test_unknown_level_raises_instead_of_silently_defaulting(tmp_path):
    with pytest.raises(ValueError):
        configure_logging(level="NOT_A_LEVEL", log_file=tmp_path / "router.log")


def test_console_handler_respects_requested_level_file_handler_always_debug(tmp_path):
    log_file = tmp_path / "router.log"
    configure_logging(level="WARNING", log_file=log_file)

    root = logging.getLogger()
    console = next(h for h in root.handlers if type(h).__name__ == "StreamHandler")
    file_handler = next(h for h in root.handlers if type(h).__name__ == "RotatingFileHandler")

    assert console.level == logging.WARNING
    assert file_handler.level == logging.DEBUG

    logger = logging.getLogger("llm_eval_router.test")
    logger.info("info line - file only, console is above INFO")
    for h in root.handlers:
        if hasattr(h, "flush"):
            h.flush()
    assert "info line" in log_file.read_text()


def test_event_log_writes_parseable_json_lines(tmp_path):
    log_file = tmp_path / "router.log"
    event_log_file = tmp_path / "router-events.jsonl"
    configure_logging(level="INFO", log_file=log_file, event_log_file=event_log_file)

    logger = logging.getLogger("llm_eval_router.test")
    with request_context.bind("req-json"):
        logging_config.structured_event(logger, "test.event", answer=42)
    for handler in logging.getLogger().handlers:
        if hasattr(handler, "flush"):
            handler.flush()

    records = [json.loads(line) for line in event_log_file.read_text().splitlines()]
    assert records[-1]["request_id"] == "req-json"
    assert records[-1]["event"] == "test.event"
    assert records[-1]["data"]["answer"] == 42


def test_env_var_sets_level_when_no_explicit_level(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_EVAL_ROUTER_LOG_LEVEL", "DEBUG")
    configure_logging(log_file=tmp_path / "router.log")
    root = logging.getLogger()
    console = next(h for h in root.handlers if type(h).__name__ == "StreamHandler")
    assert console.level == logging.DEBUG


def test_explicit_level_wins_over_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_EVAL_ROUTER_LOG_LEVEL", "DEBUG")
    configure_logging(level="ERROR", log_file=tmp_path / "router.log")
    root = logging.getLogger()
    console = next(h for h in root.handlers if type(h).__name__ == "StreamHandler")
    assert console.level == logging.ERROR


# -- request_context -------------------------------------------------------


def test_current_id_defaults_to_placeholder():
    assert request_context.current_id() == "-"


def test_bind_sets_and_restores_id():
    assert request_context.current_id() == "-"
    with request_context.bind("req-abc123") as rid:
        assert rid == "req-abc123"
        assert request_context.current_id() == "req-abc123"
    assert request_context.current_id() == "-"


def test_bind_generates_an_id_when_none_given():
    with request_context.bind() as rid:
        assert rid.startswith("req-")
        assert request_context.current_id() == rid


def test_nested_bind_restores_outer_id():
    with request_context.bind("outer") as outer:
        with request_context.bind("inner") as inner:
            assert request_context.current_id() == inner
        assert request_context.current_id() == outer


def test_request_id_filter_stamps_records(caplog):
    filt = request_context.RequestIdFilter()
    with request_context.bind("req-xyz"):
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "msg", None, None)
        filt.filter(record)
        assert record.request_id == "req-xyz"
