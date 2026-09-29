"""HTTP-level tests for the per-request logging middleware in server.py."""
from __future__ import annotations

from fastapi.testclient import TestClient

from llm_eval_router.config import Config, ModelConfig
from llm_eval_router.request_context import RequestIdFilter
from llm_eval_router.server import create_app


def _app():
    cfg = Config(models=[ModelConfig(name="dummy", provider="openai", api_key="sk-fake")], default_model="dummy")
    return create_app(cfg)


def test_response_carries_a_request_id_header():
    with TestClient(_app()) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.headers["x-request-id"].startswith("req-")


def test_each_request_gets_a_distinct_request_id():
    with TestClient(_app()) as client:
        first = client.get("/health").headers["x-request-id"]
        second = client.get("/health").headers["x-request-id"]
    assert first != second


def test_request_start_and_end_are_logged(caplog):
    with caplog.at_level("INFO", logger="llm_eval_router.server"), TestClient(_app()) as client:
        client.get("/health")

    messages = [record.message for record in caplog.records]
    assert any("GET /health - start" in m for m in messages)
    assert any("GET /health - 200" in m for m in messages)


def test_log_lines_for_one_request_share_its_request_id(caplog):
    # caplog's own handler doesn't go through configure_logging(), so the
    # request-id filter has to be attached directly here to observe what it
    # stamps onto records - in the real app it's attached to the console/
    # file handlers instead (see logging_config.py).
    caplog.handler.addFilter(RequestIdFilter())
    with caplog.at_level("INFO", logger="llm_eval_router.server"), TestClient(_app()) as client:
        response = client.get("/health")

    request_id = response.headers["x-request-id"]
    relevant = [r for r in caplog.records if r.name == "llm_eval_router.server"]
    assert relevant, "expected at least one log record from the middleware"
    assert all(getattr(r, "request_id", None) == request_id for r in relevant)


def test_http_requests_emit_structured_workflow_events(caplog):
    caplog.handler.addFilter(RequestIdFilter())
    with caplog.at_level("INFO", logger="llm_eval_router.server"), TestClient(_app()) as client:
        response = client.get("/health")

    request_id = response.headers["x-request-id"]
    events = [
        record
        for record in caplog.records
        if getattr(record, "request_id", None) == request_id
        and getattr(record, "event_name", None) is not None
    ]
    assert [record.event_name for record in events] == [
        "http.request.start",
        "health.check",
        "http.request.end",
    ]
    assert events[-1].event_fields["status_code"] == 200
