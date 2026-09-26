"""Server-side tool-execution loop.

`llm_client.complete` is stubbed with a scripted sequence of replies so the
loop's control flow can be tested without a live model, but the *tools* are
real MCP tools served by the probe subprocess — the interesting failure modes
are in how results are marshalled back into messages.
"""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

from llm_eval_router import llm_client
from llm_eval_router.config import (
    Config,
    MCPConfig,
    MCPServerConfig,
    MCPTransport,
    ModelConfig,
)
from llm_eval_router.mcp_gateway.gateway import MCPGateway
from llm_eval_router.mcp_gateway.loop import ToolLoop
from llm_eval_router.mcp_gateway.policy import ToolPolicy

PROBE = str(Path(__file__).parent / "mcp_probe_server.py")


def _mcp_config(**kwargs) -> MCPConfig:
    return MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="probe",
                transport=MCPTransport.STDIO,
                command=sys.executable,
                args=[PROBE],
            )
        ],
        **kwargs,
    )


def _config(**mcp_kwargs) -> Config:
    return Config(
        models=[ModelConfig(name="m", provider="ollama")],
        default_model="m",
        mcp=_mcp_config(**mcp_kwargs),
    )


def _tool_call(name: str, arguments: str, call_id: str = "call_1"):
    """Shape litellm gives us for a tool call (attribute access, not dict)."""
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _reply(content=None, tool_calls=None):
    """A minimal stand-in for a litellm ModelResponse."""
    message = SimpleNamespace(
        role="assistant", content=content, tool_calls=tool_calls
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


class _ScriptedModel:
    """Returns queued replies in order and records what it was asked."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.calls = []

    async def __call__(self, messages, model_name, config, **kwargs):
        self.calls.append(
            {"messages": list(messages), "model": model_name, "kwargs": kwargs}
        )
        reply = self._replies.pop(0) if self._replies else _reply("done")
        return reply, model_name


def _run(factory):
    return asyncio.run(factory())


def _policy(allow=("*",), deny=(), max_iterations=8) -> ToolPolicy:
    return ToolPolicy("m", list(allow), list(deny), max_iterations, True)


def _loop_test(monkeypatch, model, *, policy=None, extra_tools=None, cfg=None):
    """Boot a real gateway, run the loop against `model`, return the outcome."""
    monkeypatch.setattr(llm_client, "complete", model)
    config = cfg or _config()

    async def body():
        async with MCPGateway(config.mcp) as gw:
            return await ToolLoop(gw, config).run(
                [{"role": "user", "content": "hi"}],
                "m",
                policy or _policy(),
                extra_tools=extra_tools,
            )

    return _run(body)


# -- no tool calls --------------------------------------------------------
def test_plain_reply_returns_immediately(monkeypatch):
    model = _ScriptedModel(_reply("just an answer"))
    outcome = _loop_test(monkeypatch, model)

    assert outcome.response.choices[0].message.content == "just an answer"
    assert outcome.calls == []
    assert outcome.iterations == 1
    assert len(model.calls) == 1


def test_tools_are_offered_to_the_model(monkeypatch):
    model = _ScriptedModel(_reply("hi"))
    _loop_test(monkeypatch, model)

    offered = {t["function"]["name"] for t in model.calls[0]["kwargs"]["tools"]}
    assert "probe__add" in offered


def test_policy_filters_the_offered_tools(monkeypatch):
    model = _ScriptedModel(_reply("hi"))
    _loop_test(monkeypatch, model, policy=_policy(allow=["probe.add"]))

    offered = {t["function"]["name"] for t in model.calls[0]["kwargs"]["tools"]}
    assert offered == {"probe__add"}


def test_no_tools_offered_means_a_single_plain_completion(monkeypatch):
    """A fully-denied model must not be sent an empty `tools` array — some
    providers reject that outright."""
    model = _ScriptedModel(_reply("hi"))
    _loop_test(monkeypatch, model, policy=_policy(allow=[]))

    assert "tools" not in model.calls[0]["kwargs"]


# -- executing tool calls -------------------------------------------------
def test_tool_call_is_executed_and_fed_back(monkeypatch):
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__add", '{"a": 2, "b": 3}')]),
        _reply("the answer is 5"),
    )
    outcome = _loop_test(monkeypatch, model)

    assert outcome.response.choices[0].message.content == "the answer is 5"
    assert outcome.iterations == 2
    assert len(outcome.calls) == 1

    record = outcome.calls[0]
    assert record.qualified_name == "probe.add"
    assert record.arguments == {"a": 2, "b": 3}
    assert record.is_error is False

    # The second round must carry the assistant turn plus a matching tool turn.
    second_round = model.calls[1]["messages"]
    tool_messages = [m for m in second_round if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert "5" in tool_messages[0]["content"]


def test_multiple_tool_calls_in_one_round_keep_their_order(monkeypatch):
    """Tool messages must line up with the assistant's tool_calls array even
    though the calls are executed concurrently."""
    model = _ScriptedModel(
        _reply(
            tool_calls=[
                _tool_call("probe__shout", '{"text": "first"}', "call_a"),
                _tool_call("probe__shout", '{"text": "second"}', "call_b"),
                _tool_call("probe__shout", '{"text": "third"}', "call_c"),
            ]
        ),
        _reply("all done"),
    )
    outcome = _loop_test(monkeypatch, model)

    assert len(outcome.calls) == 3
    tool_messages = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_a", "call_b", "call_c"]
    assert "FIRST" in tool_messages[0]["content"]
    assert "THIRD" in tool_messages[2]["content"]


def test_several_sequential_rounds(monkeypatch):
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__add", '{"a": 1, "b": 1}', "c1")]),
        _reply(tool_calls=[_tool_call("probe__add", '{"a": 2, "b": 2}', "c2")]),
        _reply("finished"),
    )
    outcome = _loop_test(monkeypatch, model)

    assert outcome.iterations == 3
    assert len(outcome.calls) == 2
    assert outcome.hit_iteration_cap is False


# -- error handling -------------------------------------------------------
def test_failing_tool_is_reported_to_the_model_not_raised(monkeypatch):
    """A tool error has to come back as a tool message so the model can
    explain or recover, rather than 500-ing the request."""
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__boom", "{}")]),
        _reply("that tool failed"),
    )
    outcome = _loop_test(monkeypatch, model)

    assert outcome.calls[0].is_error is True
    tool_messages = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"]
    assert tool_messages[0]["content"]


def test_hallucinated_tool_name_is_reported_to_the_model(monkeypatch):
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__does_not_exist", "{}")]),
        _reply("no such tool"),
    )
    outcome = _loop_test(monkeypatch, model)

    assert outcome.calls[0].is_error is True
    tool_messages = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"]
    assert "Unknown tool" in tool_messages[0]["content"]


def test_unparseable_arguments_become_an_empty_dict(monkeypatch):
    """Small models routinely emit malformed JSON; that shouldn't crash us."""
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__add", "{not json at all")]),
        _reply("recovered"),
    )
    outcome = _loop_test(monkeypatch, model)

    assert outcome.calls[0].arguments == {}
    # add() requires args, so the call fails — but in-band, as a tool message.
    assert outcome.calls[0].is_error is True


# -- policy enforcement at call time --------------------------------------
def test_denied_tool_is_refused_even_if_the_model_asks_for_it(monkeypatch):
    """The schemas were already filtered, but a model can name a tool it was
    never offered — so permission is re-checked at invocation."""
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__shout", '{"text": "x"}')]),
        _reply("not allowed"),
    )
    outcome = _loop_test(
        monkeypatch, model, policy=_policy(allow=["*"], deny=["probe.shout"])
    )

    record = outcome.calls[0]
    assert record.is_error is True
    assert record.qualified_name == "probe.shout"

    tool_messages = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"]
    assert "not permitted" in tool_messages[0]["content"]
    # The refusal must be synthetic — the real tool uppercases its input, so
    # seeing 'X' would mean it actually ran.
    assert "X" not in tool_messages[0]["content"]


# -- iteration cap --------------------------------------------------------
def test_iteration_cap_stops_a_runaway_loop(monkeypatch):
    """A runaway tool loop must end with a final no-tools synthesis turn."""
    always_calls = [
        _reply(tool_calls=[_tool_call("probe__add", '{"a": 1, "b": 1}', f"c{i}")])
        for i in range(3)
    ]
    model = _ScriptedModel(*always_calls, _reply("final answer"))
    outcome = _loop_test(monkeypatch, model, policy=_policy(max_iterations=3))

    assert outcome.hit_iteration_cap is True
    assert outcome.iterations == 3
    assert outcome.response.choices[0].message.content == "final answer"
    assert len(model.calls) == 4
    assert "Do not call more tools" in model.calls[-1]["messages"][-1]["content"]
    assert "tools" not in model.calls[-1]["kwargs"]


# -- caller-supplied tools ------------------------------------------------
def test_caller_tools_are_offered_alongside_mcp_tools(monkeypatch):
    model = _ScriptedModel(_reply("hi"))
    caller_tool = {
        "type": "function",
        "function": {"name": "client_side_thing", "parameters": {}},
    }
    _loop_test(monkeypatch, model, extra_tools=[caller_tool])

    offered = {t["function"]["name"] for t in model.calls[0]["kwargs"]["tools"]}
    assert "client_side_thing" in offered
    assert "probe__add" in offered


def test_call_to_a_caller_tool_ends_the_loop(monkeypatch):
    """We can't execute a tool the client owns, so that response is handed
    straight back for the client to run itself."""
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("client_side_thing", "{}")]),
        _reply("should never be reached"),
    )
    caller_tool = {
        "type": "function",
        "function": {"name": "client_side_thing", "parameters": {}},
    }
    outcome = _loop_test(monkeypatch, model, extra_tools=[caller_tool])

    assert len(model.calls) == 1
    assert outcome.calls == []
    assert outcome.response.choices[0].message.tool_calls is not None


# -- oversized result handling --------------------------------------------
def test_oversized_result_is_truncated_without_a_summarizer(monkeypatch):
    """One big file read must not blow a small model's context window."""
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__bulk", '{"size": 5000}')]),
        _reply("that was long"),
    )
    outcome = _loop_test(
        monkeypatch, model, cfg=_config(max_tool_result_chars=500)
    )

    record = outcome.calls[0]
    assert record.summarized is False

    content = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"][0][
        "content"
    ]
    assert "truncated" in content
    assert len(content) < 5000


def test_undersized_result_is_passed_through_untouched(monkeypatch):
    model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__bulk", '{"size": 10}')]),
        _reply("short"),
    )
    outcome = _loop_test(
        monkeypatch, model, cfg=_config(max_tool_result_chars=500)
    )

    assert outcome.calls[0].summarized is False
    content = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"][0][
        "content"
    ]
    assert "truncated" not in content


def test_oversized_result_is_summarized_when_a_summarizer_exists(monkeypatch):
    """The summarize-purpose model compresses the result instead of it being
    bluntly truncated."""
    from llm_eval_router.config import Purpose

    cfg = Config(
        models=[
            ModelConfig(name="m", provider="ollama"),
            ModelConfig(
                name="tiny", provider="ollama", purpose=Purpose.SUMMARIZE
            ),
        ],
        default_model="m",
        mcp=_mcp_config(max_tool_result_chars=500),
    )

    main_model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__bulk", '{"size": 5000}')]),
        _reply("done"),
    )

    async def dispatch(messages, model_name, config, **kwargs):
        if model_name == "tiny":
            return _reply("a very short summary"), "tiny"
        return await main_model(messages, model_name, config, **kwargs)

    monkeypatch.setattr(llm_client, "complete", dispatch)

    async def body():
        async with MCPGateway(cfg.mcp) as gw:
            return await ToolLoop(gw, cfg).run(
                [{"role": "user", "content": "hi"}], "m", _policy()
            )

    outcome = _run(body)

    assert outcome.calls[0].summarized is True
    content = [
        m for m in main_model.calls[1]["messages"] if m.get("role") == "tool"
    ][0]["content"]
    assert "a very short summary" in content
    assert "compressed from 5000 chars" in content


def test_summarizer_failure_falls_back_to_truncation(monkeypatch):
    """A broken summarizer must not fail the whole request."""
    from llm_eval_router.config import Purpose

    cfg = Config(
        models=[
            ModelConfig(name="m", provider="ollama"),
            ModelConfig(name="tiny", provider="ollama", purpose=Purpose.SUMMARIZE),
        ],
        default_model="m",
        mcp=_mcp_config(max_tool_result_chars=500),
    )

    main_model = _ScriptedModel(
        _reply(tool_calls=[_tool_call("probe__bulk", '{"size": 5000}')]),
        _reply("done"),
    )

    async def dispatch(messages, model_name, config, **kwargs):
        if model_name == "tiny":
            raise RuntimeError("summarizer is down")
        return await main_model(messages, model_name, config, **kwargs)

    monkeypatch.setattr(llm_client, "complete", dispatch)

    async def body():
        async with MCPGateway(cfg.mcp) as gw:
            return await ToolLoop(gw, cfg).run(
                [{"role": "user", "content": "hi"}], "m", _policy()
            )

    outcome = _run(body)

    assert outcome.calls[0].summarized is False
    content = [
        m for m in main_model.calls[1]["messages"] if m.get("role") == "tool"
    ][0]["content"]
    assert "truncated" in content
