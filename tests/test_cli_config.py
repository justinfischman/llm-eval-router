"""CLI coverage for non-interactive configuration commands."""
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

import llm_eval_router.config as config_module
import llm_eval_router.main as main_module
from llm_eval_router.config import (
    CacheConfig,
    Config,
    ContextConfig,
    MCPConfig,
    MCPServerConfig,
    MCPTransport,
    ModelConfig,
    Provider,
    Purpose,
    load_config,
    save_config,
)


runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_logging_handlers() -> Iterator[None]:
    yield
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()


def _use_temp_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    config_file = tmp_path / "config.yaml"
    monkeypatch.setattr(config_module, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_module, "CONFIG_FILE", config_file)
    monkeypatch.setattr(main_module, "CONFIG_FILE", config_file)
    return config_file


def test_config_server_and_encoder_commands_update_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_temp_config(monkeypatch, tmp_path)
    save_config(Config())

    server_result = runner.invoke(
        main_module.app,
        [
            "config",
            "server",
            "--host",
            "0.0.0.0",
            "--port",
            "4010",
            "--default-rate-limit-per-minute",
            "60",
            "--log-level",
            "debug",
            "--log-file",
            str(tmp_path / "router.log"),
            "--event-log-file",
            str(tmp_path / "router-events.jsonl"),
        ],
    )
    assert server_result.exit_code == 0, server_result.output

    encoder_result = runner.invoke(
        main_module.app,
        ["config", "encoder", "sentence-transformers/test-encoder"],
    )
    assert encoder_result.exit_code == 0, encoder_result.output

    cfg = load_config()
    assert cfg.server.host == "0.0.0.0"
    assert cfg.server.port == 4010
    assert cfg.server.default_rate_limit_per_minute == 60
    assert cfg.server.log_level == "DEBUG"
    assert cfg.server.log_file == str(tmp_path / "router.log")
    assert cfg.server.event_log_file == str(tmp_path / "router-events.jsonl")
    assert cfg.encoder == "sentence-transformers/test-encoder"


def test_models_configure_updates_every_runtime_model_field(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_temp_config(monkeypatch, tmp_path)
    save_config(Config(models=[ModelConfig(name="coder", provider=Provider.OPENAI)]))

    result = runner.invoke(
        main_module.app,
        [
            "models",
            "configure",
            "coder",
            "--provider",
            "ollama",
            "--litellm-model",
            "ollama_chat/coder:latest",
            "--api-base",
            "http://localhost:11434",
            "--tier",
            "local",
            "--no-supports-tools",
            "--purpose",
            "summarize",
            "--escalation-tier",
            "14b",
            "--extra-params",
            '{"temperature": 0.2}',
            "--rate-limit-per-minute",
            "12",
        ],
    )
    assert result.exit_code == 0, result.output

    model = load_config().get_model("coder")
    assert model is not None
    assert model.provider is Provider.OLLAMA
    assert model.litellm_model == "ollama_chat/coder:latest"
    assert model.api_base == "http://localhost:11434"
    assert model.tier.value == "local"
    assert model.supports_tools is False
    assert model.purpose is not None
    assert model.purpose.value == "summarize"
    assert model.escalation_tier == "14b"
    assert model.extra_params == {"temperature": 0.2}
    assert model.rate_limit_per_minute == 12


def test_mcp_command_updates_client_config_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_temp_config(monkeypatch, tmp_path)
    save_config(
        Config(
            models=[ModelConfig(name="planner", provider=Provider.OPENAI)],
            mcp=MCPConfig(
                servers=[
                    MCPServerConfig(
                        name="memory",
                        transport=MCPTransport.STDIO,
                        command="echo",
                    )
                ]
            ),
        )
    )

    mcp_result = runner.invoke(
        main_module.app,
        [
            "mcp",
            "configure",
            "--enabled",
            "--hide-endpoint",
            "--connect-timeout",
            "3.5",
            "--max-tool-result-chars",
            "2048",
        ],
    )
    assert mcp_result.exit_code == 0, mcp_result.output

    cfg = load_config()
    assert cfg.mcp.enabled is True
    assert cfg.mcp.expose_endpoint is False
    assert cfg.mcp.connect_timeout == 3.5
    assert cfg.mcp.max_tool_result_chars == 2048


def test_help_lists_new_configuration_groups(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _use_temp_config(monkeypatch, tmp_path)

    result = runner.invoke(main_module.app, ["--help"])

    assert result.exit_code == 0, result.output
    assert "orchestrator" not in result.output
    assert "config" in result.output
    assert "mcp" in result.output


def test_mcp_export_prints_generic_client_snippets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_temp_config(monkeypatch, tmp_path)
    save_config(
        Config(
            mcp=MCPConfig(
                enabled=True,
                servers=[
                    MCPServerConfig(
                        name="filesystem",
                        transport=MCPTransport.STDIO,
                        command="npx",
                        args=["-y", "@modelcontextprotocol/server-filesystem", str(tmp_path)],
                    ),
                    MCPServerConfig(
                        name="search",
                        transport=MCPTransport.HTTP,
                        url="https://mcp.example.test/mcp",
                    ),
                ],
            )
        )
    )

    http_result = runner.invoke(
        main_module.app,
        ["mcp", "export", "--style", "streamable-http", "--name", "router"],
    )
    assert http_result.exit_code == 0, http_result.output
    assert '"filesystem"' in http_result.output
    assert '"command": "npx"' in http_result.output
    assert '"@modelcontextprotocol/server-filesystem"' in http_result.output
    assert '"search"' in http_result.output
    assert '"url": "https://mcp.example.test/mcp"' in http_result.output

    proxy_result = runner.invoke(
        main_module.app,
        [
            "mcp",
            "export",
            "--style",
            "stdio-proxy",
            "--public-host",
            "router.internal",
        ],
    )
    assert proxy_result.exit_code == 0, proxy_result.output
    assert '"command": "npx"' in proxy_result.output
    assert "router.internal" not in proxy_result.output


def test_doctor_reports_readiness_without_runtime_connections(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_temp_config(monkeypatch, tmp_path)
    save_config(
        Config(
            default_model="auto",
            models=[
                ModelConfig(name="general", provider=Provider.OPENAI, purpose=Purpose.GENERAL),
                ModelConfig(name="summarizer", provider=Provider.OPENAI, purpose=Purpose.SUMMARIZE),
            ],
            mcp=MCPConfig(
                enabled=True,
                expose_endpoint=True,
                servers=[
                    MCPServerConfig(
                        name="memory",
                        transport=MCPTransport.STDIO,
                        command="echo",
                    )
                ],
            ),
            cache=CacheConfig(enabled=True, ttl_seconds=30),
            context=ContextConfig(max_prompt_tokens=1000),
        )
    )

    result = runner.invoke(main_module.app, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    assert '"status": "ok"' in result.output
    assert "client endpoints" in result.output
    assert "mcp client config" in result.output


def test_doctor_exits_nonzero_for_missing_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_temp_config(monkeypatch, tmp_path)
    save_config(Config())

    result = runner.invoke(main_module.app, ["doctor", "--json"])

    assert result.exit_code == 1, result.output
    assert "no models configured" in result.output


def test_smart_routing_and_cache_commands_update_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_temp_config(monkeypatch, tmp_path)
    save_config(Config())

    smart_result = runner.invoke(
        main_module.app,
        [
            "config",
            "smart-routing",
            "--disabled",
            "--state-file",
            str(tmp_path / "state.json"),
            "--failure-cooldown-seconds",
            "5",
            "--free-bonus",
            "0.7",
        ],
    )
    assert smart_result.exit_code == 0, smart_result.output

    cache_result = runner.invoke(
        main_module.app,
        [
            "config",
            "cache",
            "--enabled",
            "--path",
            str(tmp_path / "cache.sqlite3"),
            "--ttl-seconds",
            "9",
        ],
    )
    assert cache_result.exit_code == 0, cache_result.output

    context_result = runner.invoke(
        main_module.app,
        [
            "config",
            "context",
            "--max-prompt-tokens",
            "1000",
            "--overflow-strategy",
            "reject",
            "--drop-system",
            "--preserve-recent-messages",
            "3",
        ],
    )
    assert context_result.exit_code == 0, context_result.output

    cfg = load_config()
    assert cfg.smart_routing.enabled is False
    assert cfg.smart_routing.state_file == str(tmp_path / "state.json")
    assert cfg.smart_routing.failure_cooldown_seconds == 5
    assert cfg.smart_routing.free_bonus == 0.7
    assert cfg.cache.enabled is True
    assert cfg.cache.path == str(tmp_path / "cache.sqlite3")
    assert cfg.cache.ttl_seconds == 9
    assert cfg.context.max_prompt_tokens == 1000
    assert cfg.context.overflow_strategy == "reject"
    assert cfg.context.preserve_system is False
    assert cfg.context.preserve_recent_messages == 3


def test_models_configure_updates_scoring_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_temp_config(monkeypatch, tmp_path)
    save_config(Config(models=[ModelConfig(name="coder", provider=Provider.OPENAI)]))

    result = runner.invoke(
        main_module.app,
        [
            "models",
            "configure",
            "coder",
            "--disabled",
            "--priority",
            "2.5",
            "--cost-weight",
            "1.5",
            "--context-window",
            "8192",
            "--tags",
            "code,fast",
        ],
    )

    assert result.exit_code == 0, result.output
    model = load_config().get_model("coder")
    assert model is not None
    assert model.enabled is False
    assert model.priority == 2.5
    assert model.cost_weight == 1.5
    assert model.context_window == 8192
    assert model.tags == ["code", "fast"]
