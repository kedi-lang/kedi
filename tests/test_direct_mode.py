"""Direct mode (#172): ``> adapter:``, the default, makes each model call one request."""

from __future__ import annotations

import json
from typing import Any

import pytest
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

import kedi.cli as cli_module
from kedi.agent_adapter import PydanticAdapter
from kedi.agent_adapter.approvals.policy import ApprovalPolicy
from kedi.agent_adapter.direct import OUTPUT_NAME, TOOL_CALLS_KEY
from kedi.agent_profile import AgentProfile
from kedi.core.runtime import KediRuntime
from kedi.engine import SequentialEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from tests.test_streams import STORY, STORY_SOURCE, _langchain_story, _pydantic_story


class Model:
    """A FunctionModel that records each request and answers from a list of replies: a dict
    fills the requested object, a string is text."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[list[ModelMessage], AgentInfo]] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append((messages, info))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            return reply(messages, info)
        if isinstance(reply, str):
            return ModelResponse(parts=[TextPart(reply)])
        assert info.output_tools, "a typed call asks for its object through one output tool"
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, reply)])

    def adapter(self) -> PydanticAdapter:
        return PydanticAdapter(FunctionModel(self))


def run(source: str, model: Model, **kwargs: Any) -> Any:
    runtime = compile_program(parse_program(source), adapter=model.adapter(), **kwargs)
    return runtime.run_main()


def schema(info: AgentInfo) -> dict[str, Any]:
    return info.output_tools[0].parameters_json_schema


def test_a_template_is_one_request_with_only_its_own_instructions() -> None:
    model = Model({"capital": "Paris"})
    assert run(">> The capital of France is [capital].\n= <capital>\n", model) == "Paris"
    [(messages, info)] = model.requests
    assert info.function_tools == []
    assert [tool.name for tool in info.output_tools] == [OUTPUT_NAME]
    assert tuple(schema(info)["properties"]) == ("capital",)
    instructions = messages[-1].instructions or ""
    assert "<TemplateInstructions>" in instructions
    assert "ToolCallInstructions" not in instructions


def test_raw_typed_invokes_and_claims_are_one_request_each() -> None:
    model = Model("hello", {"response": 3}, {"response": True})
    source = (
        "[greeting] << Say hello.\n"
        "[count: int] << How many?\n"
        "[kind: str] = `'other'`\n"
        "> if: <greeting> is a greeting\n"
        "  [kind] := greeting\n"
        "= `(greeting, count, kind)`\n"
    )
    # One call after another, so each request meets its reply.
    assert run(source, model, engine=SequentialEngine()) == ("hello", 3, "greeting")
    text, typed, claim = (info for _, info in model.requests)
    assert (text.output_tools, text.allow_text_output) == ([], True)
    assert tuple(schema(typed)["properties"]) == ("response",)
    assert tuple(schema(claim)["properties"]) == ("response",)


def test_agent_mode_runs_the_agent_loop() -> None:
    looked_up: list[str] = []

    def lookup(term: str) -> str:
        looked_up.append(term)
        return "Paris"

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for m in messages for part in m.parts):
            assert "lookup" in [tool.name for tool in info.function_tools]
            return ModelResponse(parts=[ToolCallPart("lookup", {"term": "France"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"capital": "Paris"})])

    model = Model(answer)
    source = (
        "> agent: pydantic\n> approval: allow\n> use: lookup\n"
        ">> The capital of France is [capital].\n= <capital>\n"
    )
    assert run(source, model, runtime_globals={"lookup": lookup}) == "Paris"
    assert looked_up == ["France"] and len(model.requests) == 2


def test_tool_calls_are_part_of_the_answer_and_run_after_it() -> None:
    recorded: list[str] = []

    def record(note: str) -> str:
        recorded.append(note)
        return "recorded"

    model = Model(
        {"summary": "A blue sky.", TOOL_CALLS_KEY: [{"tool": "record", "args": {"note": "sky"}}]}
    )
    source = "> approval: allow\n> use: record\n>> Summarize the sky: [summary].\n= <summary>\n"
    assert run(source, model, runtime_globals={"record": record}) == "A blue sky."
    assert recorded == ["sky"]
    [(_, info)] = model.requests
    assert info.function_tools == []
    calls = schema(info)["properties"][TOOL_CALLS_KEY]
    assert calls["anyOf"][0]["items"]["properties"]["tool"] == {
        "type": "string",
        "const": "record",
    }


def recorder(recorded: list[str]) -> Any:
    def record(note: str) -> None:
        recorded.append(note)

    return record


def test_an_answer_that_asks_for_no_call_runs_none() -> None:
    recorded: list[str] = []
    model = Model({"summary": "A blue sky.", TOOL_CALLS_KEY: None})
    source = "> use: record\n>> Summarize the sky: [summary].\n= <summary>\n"
    assert run(source, model, runtime_globals={"record": recorder(recorded)}) == "A blue sky."
    assert recorded == []


def test_a_call_of_an_unknown_tool_fails_before_any_tool_runs() -> None:
    recorded: list[str] = []
    model = Model(
        {
            "summary": "x",
            TOOL_CALLS_KEY: [
                {"tool": "record", "args": {"note": "first"}},
                {"tool": "erase", "args": {}},
            ],
        }
    )
    source = "> approval: allow\n> use: record\n>> Summarize: [summary].\n= <summary>\n"
    with pytest.raises(KediExecutionError, match="names no available tool"):
        run(source, model, runtime_globals={"record": recorder(recorded)})
    assert recorded == []


def test_a_denied_call_fails_the_statement() -> None:
    recorded: list[str] = []
    model = Model({"summary": "x", TOOL_CALLS_KEY: [{"tool": "record", "args": {"note": "n"}}]})
    source = "> approval: deny\n> use: record\n>> Summarize: [summary].\n= <summary>\n"
    with pytest.raises(KediExecutionError):
        run(source, model, runtime_globals={"record": recorder(recorded)})
    assert recorded == []


def test_an_invalid_answer_fails_without_retries() -> None:
    model = Model({"count": "many"})
    with pytest.raises(KediExecutionError, match="did not validate after 1 attempt"):
        run(">> Count them: [count: int].\n= <count>\n", model)
    assert len(model.requests) == 1


def test_retry_replies_to_every_output_call() -> None:
    def invalid(messages, info):
        return ModelResponse(
            parts=[
                ToolCallPart(OUTPUT_NAME, {"count": "many"}, tool_call_id=key)
                for key in ("first", "second")
            ]
        )

    model = Model(invalid, {"count": 3})
    source = ">> Count them: [count: int].\n= `count`\n"
    assert run(source, model, default_agent_profile=AgentProfile(retries=1)) == 3
    retry = model.requests[1][0][-1]
    assert [part.tool_call_id for part in retry.parts] == ["first", "second"]


def test_retries_send_the_validation_error_back() -> None:
    model = Model({"count": "many"}, {"count": 3})
    source = ">> Count them: [count: int].\n= `count`\n"
    assert run(source, model, default_agent_profile=AgentProfile(retries=1)) == 3
    retry = model.requests[1][0][-1]
    assert isinstance(retry, ModelRequest)
    [part] = retry.parts
    assert isinstance(part, ToolReturnPart) and part.outcome == "retried"
    assert "did not validate" in str(part.content)


def test_history_keeps_each_prompt_and_its_answer_as_plain_text() -> None:
    model = Model({"name": "Kedi"}, {"tagline": "Typed prompts."})
    source = (
        "> history: enabled\n"
        ">> Remember the name [name].\n"
        ">> Using the name, write [tagline].\n"
        "= <tagline>\n"
    )
    assert run(source, model) == "Typed prompts."
    second = model.requests[1][0]
    answer = second[1]
    assert isinstance(answer, ModelResponse)
    assert [type(part) for part in answer.parts] == [TextPart]
    assert json.loads(answer.parts[0].content) == {"name": "Kedi"}


@pytest.mark.parametrize(
    ("directive", "name"),
    [("> skills: enabled", "> skills:"), ("> codemode: enabled", "> codemode:")],
)
def test_agent_mode_settings_are_refused(directive: str, name: str) -> None:
    model = Model({"x": "y"})
    with pytest.raises(KediExecutionError, match=f"{name} is an agent-mode feature"):
        run(f"{directive}\n>> Fill [x].\n= <x>\n", model)
    assert model.requests == []


def test_commentary_streams_need_agent_mode() -> None:
    with pytest.raises(KediExecutionError, match="Stream\\[Commentary\\].*direct mode"):
        run("[a: Stream[Commentary]] << Go.\n= <a>\n", Model("x"))


@pytest.mark.parametrize("kind", ["pydantic", "langchain"])
def test_raw_text_streams_from_one_direct_request(kind: str) -> None:
    calls: dict[str, int] = {}
    adapter = _pydantic_story(calls) if kind == "pydantic" else _langchain_story(calls)
    pieces: list[str] = []
    result = compile_program(
        parse_program(STORY_SOURCE), adapter=adapter, runtime_globals={"pieces": pieces}
    ).run_main()
    assert pieces == STORY
    assert result == {"story": "Once upon a time.", "greeting": "Hello."}
    assert calls == {"stream": 1, "plain": 1}


def test_a_harness_runs_in_agent_mode_only() -> None:
    class Harness:
        kind = "agent-harness"
        shortname = "harness"

    with pytest.raises(TypeError, match="pass it as agent=, not adapter="):
        KediRuntime(adapter=Harness())  # type: ignore[arg-type]
    with pytest.raises(KediExecutionError, match="cannot select 'claude': it is an agent harness"):
        run("> adapter: claude\n>> Fill [x].\n= <x>\n", Model({"x": "y"}))


def test_the_cli_selects_direct_or_agent_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []

    def fake_run_source_cli(source: str, *, adapter: str, mode: str, **_: Any) -> tuple[int, str]:
        seen.append((adapter, mode))
        return 0, ""

    monkeypatch.setattr(cli_module, "run_source_cli", fake_run_source_cli)
    monkeypatch.delenv("KEDI_ADAPTER", raising=False)
    monkeypatch.delenv("KEDI_AGENT", raising=False)
    runner = CliRunner()
    assert runner.invoke(cli_module.main, ["-c", ">> Hi [x]."]).exit_code == 0
    assert runner.invoke(cli_module.main, ["--agent", "claude", "-c", ">> Hi [x]."]).exit_code == 0
    assert seen == [("pydantic", "direct"), ("claude", "agent")]
    refused = runner.invoke(cli_module.main, ["--adapter", "claude", "-c", ">> Hi [x]."])
    assert refused.exit_code != 0 and "Use --agent claude" in refused.output
    # The help offers --adapter only the frameworks, and --agent every name.
    help_text = " ".join(runner.invoke(cli_module.main, ["--help"]).output.split())
    assert "--adapter [pydantic|langchain] " in help_text
    assert "--agent [pydantic|langchain|claude|codex|acp]" in help_text
    both = runner.invoke(
        cli_module.main, ["--adapter", "langchain", "--agent", "pydantic", "-c", ">> Hi [x]."]
    )
    assert both.exit_code != 0 and "mutually exclusive" in both.output


def test_a_cli_flag_wins_over_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # KEDI_ADAPTER and KEDI_AGENT are defaults; an explicit flag wins, and help never fails (#359).
    seen: list[tuple[str, str]] = []

    def fake_run_source_cli(source: str, *, adapter: str, mode: str, **_: Any) -> tuple[int, str]:
        seen.append((adapter, mode))
        return 0, ""

    monkeypatch.setattr(cli_module, "run_source_cli", fake_run_source_cli)
    runner = CliRunner()
    source = ["-c", ">> Hi [x]."]
    for name in ("KEDI_ADAPTER", "KEDI_AGENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KEDI_AGENT", "claude")
    assert runner.invoke(cli_module.main, ["--adapter", "pydantic", *source]).exit_code == 0
    monkeypatch.delenv("KEDI_AGENT")
    monkeypatch.setenv("KEDI_ADAPTER", "langchain")
    assert runner.invoke(cli_module.main, ["--agent", "codex", *source]).exit_code == 0
    assert seen == [("pydantic", "direct"), ("codex", "agent")]
    monkeypatch.setenv("KEDI_ADAPTER", "claude")
    assert runner.invoke(cli_module.main, ["--help"]).exit_code == 0
    refused = runner.invoke(cli_module.main, source)
    assert refused.exit_code != 0 and "KEDI_ADAPTER=claude" in refused.output
    monkeypatch.setenv("KEDI_AGENT", "codex")
    both = runner.invoke(cli_module.main, source)
    assert both.exit_code != 0 and "KEDI_ADAPTER and KEDI_AGENT" in both.output


def test_tool_calls_fire_adapter_hooks_and_count_against_the_budget() -> None:
    recorded: list[str] = []
    hooked: list[tuple[str, dict[str, Any]]] = []
    model = Model({"summary": "x", TOOL_CALLS_KEY: [{"tool": "record", "args": {"note": "n"}}]})
    adapter = model.adapter()
    adapter.on("pre_tool_use")(
        lambda event: hooked.append((event.tool_name, dict(event.arguments)))
    )
    source = "> approval: allow\n> use: record\n>> Summarize: [summary].\n= <summary>\n"
    runtime = compile_program(
        parse_program(source), adapter=adapter, runtime_globals={"record": recorder(recorded)}
    )
    assert runtime.run_main() == "x"
    assert hooked == [("record", {"note": "n"})] and recorded == ["n"]

    limited = "> budget:\n    tool_attempt_limit: 0\n" + source
    with pytest.raises(KediExecutionError, match="tool_attempt"):
        run(limited, model, runtime_globals={"record": recorder(recorded)})
    assert recorded == ["n"]


def test_an_approval_ceiling_applies_to_direct_tool_calls() -> None:
    recorded: list[str] = []
    model = Model({"summary": "x", TOOL_CALLS_KEY: [{"tool": "record", "args": {"note": "n"}}]})
    adapter = model.adapter()
    source = "> approval: allow\n> use: record\n>> Summarize: [summary].\n= <summary>\n"
    runtime = compile_program(
        parse_program(source), adapter=adapter, runtime_globals={"record": recorder(recorded)}
    )
    ceiling = adapter._approval_ceiling_for_current_adapter()
    token = ceiling.set((ApprovalPolicy.deny(),))
    try:
        with pytest.raises(KediExecutionError):
            runtime.run_main()
    finally:
        ceiling.reset(token)
    assert recorded == []


def test_a_request_reports_its_provider_cost() -> None:
    from decimal import Decimal

    from pydantic_ai.usage import RequestUsage

    from kedi.agent_adapter.invocation import InvocationUsage, observe_invocations

    def priced(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("hi")], usage=RequestUsage(cost=Decimal("0.25")))

    seen: list[InvocationUsage] = []
    with observe_invocations(seen.append):
        assert run("[greeting] << Say hi.\n= <greeting>\n", Model(priced)) == "hi"
    assert [usage.cost_usd for usage in seen] == [Decimal("0.25")]


def test_a_nested_direct_call_never_writes_into_the_callers_stream() -> None:
    from pydantic_ai.models.function import DeltaToolCall

    async def stream(messages: list[ModelMessage], info: AgentInfo):
        if not any(isinstance(part, ToolReturnPart) for m in messages for part in m.parts):
            yield "Asking. "
            yield {0: DeltaToolCall(name="helper", json_args="{}")}
        else:
            yield "Done."

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # The helper's own direct request: an ordinary request, never the caller's stream.
        return ModelResponse(parts=[TextPart("inner text")])

    source = (
        "@helper() -> str:\n"
        "  [inner] << Say something.\n"
        "  = <inner>\n"
        "> agent: pydantic\n> approval: allow\n> use: helper\n"
        "[answer: Stream[str]] << Use the helper.\n"
        "> loop [piece]: `answer`:\n    `pieces.append(piece)`\n"
        "= <answer>\n"
    )
    pieces: list[str] = []
    result = compile_program(
        parse_program(source),
        adapter=PydanticAdapter(FunctionModel(respond, stream_function=stream)),
        runtime_globals={"pieces": pieces},
    ).run_main()
    assert result == "Done."
    # The answer after the tool call is another message, so it starts on a new line.
    assert pieces == ["Asking. ", "\n", "Done."]


@pytest.mark.parametrize(
    ("source", "codes"),
    [
        ("> hooks:\n    pre_tool_use: `print`\n>> Fill [x].\n>> Fill [y].\n", ["K-AGENT-ONLY"]),
        ("> agent: pydantic\n> hooks:\n    pre_tool_use: `print`\n>> Fill [x].\n", []),
        ("> hooks:\n    pre_tool_use: `print`\n", []),
        (
            "> profile: w:\n    > instructions: x\n> profile: m:\n    > subagent: w\n"
            "> use: m\n>> Fill [x].\n",
            ["K-AGENT-ONLY"],
        ),
        (
            "> capability: c:\n    > instructions: Brief.\n> use: c\n>> Fill [x].\n",
            ["K-AGENT-ONLY"],
        ),
        ("> artifacts:\n    threshold: 2kb\n>> Fill [x].\n", ["K-ARTIFACTS-AGENT"]),
        ("> artifacts:\n    enabled: false\n>> Fill [x].\n", []),
        (
            "> profile: p:\n    > artifacts:\n        enabled: false\n> use: p\n>> Fill [x].\n",
            [],
        ),
        (
            "> profile: p:\n    > artifacts:\n        threshold: 2kb\n> use: p\n>> Fill [x].\n",
            ["K-ARTIFACTS-AGENT"],
        ),
        (
            "@lookup(q: str) -> str:\n    = `q`\n> use: lookup\n>> The answer is [x].\n",
            ["K-DIRECT-TOOL-RESULT"],
        ),
        ("@log(q: str) -> None:\n    = `None`\n> use: log\n>> The answer is [x].\n", []),
        ("@lookup(q: str) -> str:\n    = `q`\n> use: lookup\n[t] << Say hi.\n", []),
        (
            "> agent: pydantic\n@lookup(q: str) -> str:\n    = `q`\n> use: lookup\n"
            ">> The answer is [x].\n",
            [],
        ),
        # `> agent:` wins over `> adapter:` in one scope, whichever comes first.
        (
            "> adapter: pydantic\n> agent: pydantic\n> hooks:\n    pre_tool_use: `print`\n>> [x].\n",
            [],
        ),
        (
            "> agent: pydantic\n> adapter: pydantic\n> hooks:\n    pre_tool_use: `print`\n>> [x].\n",
            [],
        ),
        ("> agent: pydantic\n> adapter: langchain\n>> Fill [x].\n", ["K-ADAPTER-KIND"]),
        (
            "> agent: pydantic\n~Note(text: str)\n> adapter: pydantic\n> hooks:\n"
            "    pre_tool_use: `print`\n>> [x].\n",
            [],
        ),
        # A call between them: the later selection is for the later calls.
        ("> agent: pydantic\n>> Fill [y].\n> adapter: langchain\n>> Fill [x].\n", []),
        # What the runtime refuses in direct mode, the editor reports (#359).
        ("> history:\n    enabled: true\n    processor: `keep`\n>> Fill [x].\n", ["K-AGENT-ONLY"]),
        (
            "> history:\n    enabled: true\n    compaction_mode: native\n>> Fill [x].\n",
            ["K-AGENT-ONLY"],
        ),
        (
            "> history:\n    enabled: true\n    compaction_threshold: 9000\n>> Fill [x].\n",
            ["K-AGENT-ONLY"],
        ),
        ("> history:\n    enabled: true\n    compaction_mode: disabled\n>> Fill [x].\n", []),
        (
            "> agent: pydantic\n> history:\n    enabled: true\n    processor: `keep`\n>> Fill [x].\n",
            [],
        ),
    ],
)
def test_the_editor_reports_what_direct_mode_cannot_do(source: str, codes: list[str]) -> None:
    from kedi.lsp.features.diagnostics import compute_diagnostics

    found = [
        diagnostic.code
        for diagnostic in compute_diagnostics(source, None)
        if diagnostic.code
        in ("K-AGENT-ONLY", "K-ARTIFACTS-AGENT", "K-DIRECT-TOOL-RESULT", "K-ADAPTER-KIND")
    ]
    assert found == codes


def test_a_profile_with_skills_is_agent_only_and_entries_are_kept_once() -> None:
    from kedi.lang.ast import Span
    from kedi.lsp.features.capability_state import _AdapterDiagnosticState, with_agent_only
    from kedi.lsp.features.diagnostics import compute_diagnostics

    source = "> profile: p:\n    > skills: enabled\n> use: p\n>> Fill [x].\n"
    assert "K-AGENT-ONLY" in {d.code for d in compute_diagnostics(source, None)}
    disabled = source.replace("enabled", "disabled")
    assert "K-AGENT-ONLY" not in {d.code for d in compute_diagnostics(disabled, None)}
    state = with_agent_only(_AdapterDiagnosticState(), "> mcp:", Span(0, 1, 1, 1, 1, 2))
    assert with_agent_only(state, "> mcp:", Span(0, 1, 1, 1, 1, 2)) is state
    assert with_agent_only(state, "> hooks:", None) is state
