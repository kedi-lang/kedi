"""`[x @tool]` captures (#172 part 2): the model writes a tool's arguments, Kedi calls it, and the
capture holds the result. The model never sees the result."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter import PydanticAdapter
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.lang.parser.diagnostics import KediParseError

TOOLS = """~Forecast(summary: str, rain: bool)

@get_weather(city: str, day: str) -> Forecast:
  > tool:
      risk: read_only
  = `Forecast(summary=f"{city} {day}: showers", rain=True)`

@get_time(city: str) -> str:
  > tool:
      risk: read_only
  = `f"09:00 in {city}"`

"""


def _model(answer: dict[str, Any], seen: list[Any] | None = None) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if seen is not None:
            seen.append((messages, info.output_tools[0].parameters_json_schema))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    return FunctionModel(respond)


def _run(source: str, model: FunctionModel, **kwargs: Any) -> Any:
    return compile_program(
        parse_program(TOOLS + source), adapter=PydanticAdapter(model), **kwargs
    ).run_main()


def test_a_capture_holds_the_tools_result_and_its_field_asks_for_the_arguments() -> None:
    seen: list[Any] = []
    model = _model({"weather": {"city": "Ankara", "day": "Friday"}, "plan": "Umbrella"}, seen)
    source = (
        "> use: get_weather\n"
        ">> Ada lands in Ankara on Friday. The forecast is [weather @get_weather]; plan [plan].\n"
        "= `(weather.summary, weather.rain, plan)`\n"
    )
    assert _run(source, model) == ("Ankara Friday: showers", True, "Umbrella")
    schema = seen[0][1]
    assert schema["properties"]["weather"]["required"] == ["city", "day"]
    assert set(schema["required"]) == {"plan", "weather"}
    # A captured tool is not offered again under the reserved key.
    assert "kedi_tool_calls" not in schema["properties"]


def test_a_choice_capture_holds_the_result_of_the_tool_the_model_picked() -> None:
    model = _model({"answer": {"tool": "get_time", "args": {"city": "Ankara"}}})
    source = (
        "> use: get_weather\n> use: get_time\n"
        ">> What does Ada need in Ankara? [answer @get_weather | @get_time]\n= `answer`\n"
    )
    assert _run(source, model) == "09:00 in Ankara"


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ({"weather": "Ankara"}, "must hold the arguments of 'get_weather'"),
        ({"weather": {"city": "Ankara"}}, "Invalid arguments for 'get_weather'"),
        ({}, "must hold the arguments of 'get_weather'"),
    ],
)
def test_invalid_arguments_are_an_answer_that_does_not_validate(
    answer: dict[str, Any], message: str
) -> None:
    source = "> use: get_weather\n>> The forecast is [weather @get_weather].\n= `weather`\n"
    with pytest.raises(KediExecutionError, match=message):
        _run(source, _model(answer))


def test_a_capture_needs_its_tool_offered_with_use() -> None:
    source = ">> The forecast is [weather @get_weather].\n= `weather`\n"
    with pytest.raises(KediExecutionError, match="needs > use: get_weather in its scope"):
        _run(source, _model({}))


def test_nothing_is_bound_when_a_call_fails() -> None:
    source = (
        "@broken(city: str) -> str:\n  > tool:\n      risk: read_only\n  = `1 / 0`\n"
        "> use: broken\n[before] = kept\n>> Look it up: [value @broken].\n= `value`\n"
    )
    with pytest.raises(KediExecutionError, match="division by zero"):
        _run(source, _model({"value": {"city": "Ankara"}}))


def test_history_keeps_the_models_answer_not_the_result() -> None:
    seen: list[Any] = []
    replies = iter(
        [
            {"weather": {"city": "Ankara", "day": "Friday"}},
            {"plan": "Umbrella"},
        ]
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, next(replies))])

    source = (
        "> history: enabled\n> use: get_weather\n"
        ">> The forecast is [weather @get_weather].\n"
        ">> Plan the day: [plan].\n= `plan`\n"
    )
    assert _run(source, FunctionModel(respond)) == "Umbrella"
    replayed = json.dumps([str(message) for message in seen[1]])
    assert "showers" not in replayed
    # What the model wrote stays: the call's arguments, not an empty answer.
    answers = [
        part.content
        for message in seen[1]
        for part in getattr(message, "parts", [])
        if type(part).__name__ == "TextPart"
    ]
    assert answers == ['{"weather": {"city": "Ankara", "day": "Friday"}}']


def test_history_keeps_a_written_choice_next_to_the_fields() -> None:
    seen: list[Any] = []
    replies = iter(
        [
            {"answer": {"tool": "get_time", "args": {"city": "Van"}}, "note": "early"},
            {"plan": "Go"},
        ]
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, next(replies))])

    source = (
        "> history: enabled\n> use: get_weather\n> use: get_time\n"
        ">> Answer [answer @get_weather | @get_time] with a [note].\n"
        ">> Plan the day: [plan].\n= `plan`\n"
    )
    assert _run(source, FunctionModel(respond)) == "Go"
    [answer] = [
        json.loads(part.content)
        for message in seen[1]
        for part in getattr(message, "parts", [])
        if type(part).__name__ == "TextPart"
    ]
    assert answer == {"note": "early", "answer": {"tool": "get_time", "args": {"city": "Van"}}}


def test_history_keeps_an_uncaptured_call_as_the_model_chose_it() -> None:
    seen: list[Any] = []
    call = {"tool": "get_time", "args": {"city": "Van"}}
    replies = iter([{"summary": "Sky.", "kedi_tool_calls": [call]}, {"plan": "Go"}])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, next(replies))])

    source = (
        "> history: enabled\n> use: get_time\n"
        ">> Describe the sky in a [summary].\n>> Plan the day: [plan].\n= `plan`\n"
    )
    assert _run(source, FunctionModel(respond)) == "Go"
    [answer] = [
        json.loads(part.content)
        for message in seen[1]
        for part in getattr(message, "parts", [])
        if type(part).__name__ == "TextPart"
    ]
    assert answer == {"summary": "Sky.", "kedi_tool_calls": [call]}


def test_an_at_capture_is_refused_in_initializations_and_claims() -> None:
    for source in ("[x @get_time] = text\n", "> if: [x @get_time] holds\n  = `1`\n= `2`\n"):
        with pytest.raises(KediParseError):
            parse_program(TOOLS + source)


def _langchain_direct(answer: dict[str, Any]) -> Any:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from kedi.agent_adapter.adapters import LangChainAdapter

    class Scripted(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any):
            call = {"name": "final_result", "args": answer, "id": "c1"}
            message = AIMessage(content="", tool_calls=[call])
            return ChatResult(generations=[ChatGeneration(message=message)])

    return LangChainAdapter(Scripted())


def test_langchain_binds_a_capture_the_same_way() -> None:
    source = "> use: get_time\n>> The time is [now @get_time].\n= `now`\n"
    adapter = _langchain_direct({"now": {"city": "Ankara"}})
    assert compile_program(parse_program(TOOLS + source), adapter=adapter).run_main() == (
        "09:00 in Ankara"
    )
    source = "> use: get_time\n[now @get_time] << What time is it?\n= `now`\n"
    adapter = _langchain_direct({"city": "Bolu"})
    assert compile_program(parse_program(TOOLS + source), adapter=adapter).run_main() == (
        "09:00 in Bolu"
    )


def test_a_raw_invoke_answers_with_the_tools_call() -> None:
    # The whole answer is the call: the arguments, or one {tool, args} choice.
    seen: list[Any] = []
    model = _model({"city": "Ordu"}, seen)
    source = "> use: get_time\n[now @get_time] << What time is it where Ada lands?\n= `now`\n"
    assert _run(source, model) == "09:00 in Ordu"
    messages, schema = seen[0]
    assert schema["required"] == ["city"] and "get_time" in schema["description"]
    assert str(messages[0].parts[-1].content) == "What time is it where Ada lands?"

    seen.clear()
    model = _model({"response": {"tool": "get_time", "args": {"city": "Izmir"}}}, seen)
    source = (
        "> use: get_weather\n> use: get_time\n"
        "[now @get_weather | @get_time] << What time is it where Ada lands?\n= `now`\n"
    )
    assert _run(source, model) == "09:00 in Izmir"
    assert len(seen[0][1]["properties"]["response"]["anyOf"]) == 2


def test_the_editor_requires_use_and_does_not_warn_for_a_captured_tool() -> None:
    from kedi.lsp.features.diagnostics import compute_diagnostics

    def codes(source: str) -> set[tuple[str, int]]:
        return {
            (str(d.code), d.range.start.line)
            for d in compute_diagnostics(TOOLS + source, None)
            if d.code in ("K-CAPTURE-TOOL", "K-DIRECT-TOOL-RESULT")
        }

    first = TOOLS.count("\n")
    assert codes(">> The forecast is [weather @get_weather].\n") == {("K-CAPTURE-TOOL", first)}
    assert codes("> use: get_weather\n>> The forecast is [weather @get_weather] [plan].\n") == set()
    # An uncaptured tool that returns a value still warns next to ordinary fields.
    source = "> use: get_weather\n> use: get_time\n>> Weather [weather @get_weather], [plan].\n"
    assert codes(source) == {("K-DIRECT-TOOL-RESULT", first + 2)}
    source = "> profile: p:\n    > use: get_time\n> use: p\n[now @get_time] << What time is it?\n"
    assert codes(source) == set()
    assert codes("[now @get_time] << What time is it?\n") == {("K-CAPTURE-TOOL", first)}
    # A profile merged through another profile offers its tools too.
    nested = "> profile: inner:\n    > use: get_time\n> profile: outer:\n    > use: inner\n"
    assert codes(nested + "> use: outer\n[now @get_time] << What time is it?\n") == set()
    # A name the editor cannot resolve (a profile from Python) may offer anything.
    assert codes("> use: from_python\n[now @get_time] << What time is it?\n") == set()
    # A procedure reached twice, and `skills`, which offers no procedure.
    twice = nested.replace("> use: inner\n", "> use: inner\n    > use: get_time\n")
    assert codes(twice + "> use: outer\n[now @get_time] << What time is it?\n") == set()
    assert codes("> use: skills\n[now @get_time] << What time is it?\n") == {
        ("K-CAPTURE-TOOL", first + 1)
    }


def _agent_model(calls: list[tuple[str, dict[str, Any]]], final: dict[str, Any]) -> FunctionModel:
    """An agent that calls each tool in ``calls``, one per turn, then answers ``final``."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn = sum(1 for message in messages if type(message).__name__ == "ModelResponse")
        if turn < len(calls):
            name, args = calls[turn]
            return ModelResponse(parts=[ToolCallPart(name, args)])
        if info.output_tools:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, final)])
        return ModelResponse(parts=[TextPart(str(final))])

    return FunctionModel(respond)


def test_a_tool_offered_through_nested_profiles_can_be_captured() -> None:
    model = _model({"city": "Ordu"}, [])
    source = (
        "> profile: inner:\n    > use: get_time\n> profile: outer:\n    > use: inner\n"
        "> use: outer\n[now @get_time] << What time is it?\n= `now`\n"
    )
    assert _run(source, model) == "09:00 in Ordu"


def test_agent_mode_binds_the_last_call_of_the_captured_tool() -> None:
    calls = [
        ("get_time", {"city": "Ankara"}),
        ("get_weather", {"city": "Izmir", "day": "Friday"}),
        ("get_time", {"city": "Izmir"}),
    ]
    model = _agent_model(calls, {"plan": "Go"})
    source = (
        "> agent: pydantic\n> use: get_time\n> use: get_weather\n"
        ">> When should Ada leave? [now @get_time], [plan]\n= `(now, plan)`\n"
    )
    assert _run_agent(source, model) == ("09:00 in Izmir", "Go")


def test_agent_mode_corrects_then_fails_when_the_captured_tool_was_not_called() -> None:
    seen: list[list[ModelMessage]] = []
    inner = _agent_model([], {"plan": "Go"})

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return (
            await inner.function(messages, info)
            if inspect.iscoroutinefunction(inner.function)
            else inner.function(messages, info)
        )

    source = "> agent: pydantic\n> use: get_time\n>> Plan: [now @get_time], [plan]\n= `plan`\n"
    with pytest.raises(KediExecutionError, match="Required tool get_time was not called"):
        _run_agent(source, FunctionModel(respond))
    assert len(seen) == 2
    assert "Call required tool get_time" in str(seen[-1][-1])


def test_agent_mode_correction_gets_the_tool_called() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        text = str(messages[-1])
        if "Call required tool get_time" in text:
            return ModelResponse(parts=[ToolCallPart("get_time", {"city": "Kars"})])
        if "09:00 in Kars" in text:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"plan": "Go"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"plan": "Wait"})])

    source = (
        "> agent: pydantic\n> use: get_time\n>> Plan: [now @get_time], [plan]\n= `(now, plan)`\n"
    )
    assert _run_agent(source, FunctionModel(respond)) == ("09:00 in Kars", "Go")


def test_a_choice_capture_needs_only_one_of_its_tools() -> None:
    model = _agent_model([("get_time", {"city": "Rize"})], "done")
    source = (
        "> agent: pydantic\n> use: get_time\n> use: get_weather\n"
        "[answer @get_weather | @get_time] << Weather or time?\n= `answer`\n"
    )
    assert _run_agent(source, model) == "09:00 in Rize"


def test_agent_mode_raw_invoke_binds_the_tools_result() -> None:
    model = _agent_model([("get_time", {"city": "Bursa"})], "done")
    source = "> agent: pydantic\n> use: get_time\n[now @get_time] << What time is it?\n= `now`\n"
    assert _run_agent(source, model) == "09:00 in Bursa"


def _run_agent(source: str, model: FunctionModel) -> Any:
    return compile_program(parse_program(TOOLS + source), agent=PydanticAdapter(model)).run_main()


def test_a_tool_with_nested_parameter_types_keeps_their_definitions() -> None:
    seen: list[Any] = []
    model = _model({"booking": {"place": {"city": "Ankara", "nights": 2}}}, seen)
    source = (
        "~Stay(city: str, nights: int)\n"
        "@book(place: Stay) -> str:\n  > tool:\n      risk: read_only\n"
        "  = `f'{place.city} x{place.nights}'`\n"
        "> use: book\n>> Book Ada's stay: [booking @book].\n= `booking`\n"
    )
    assert _run(source, model) == "Ankara x2"
    schema = seen[0][1]
    assert schema["$defs"] and "$ref" in json.dumps(schema["properties"]["booking"])


def test_submitted_outputs_leave_the_capture_to_the_call() -> None:
    from tests.test_codemode_submit_outputs import SUBMIT, _prompt, _scripted

    seen: list[Any] = []
    model = _scripted(
        "t = await get_time(city='Izmir')\nawait submit_output_field('plan', 'Go')\n"
        "await finalize()",
        seen=seen,
    )
    source = (
        "> agent: pydantic\n" + SUBMIT + "    preload_tools: get_time\n> use: get_time\n"
        ">> When should Ada leave? [now @get_time], [plan: str]\n= `(now, plan)`\n"
    )
    assert _run_agent(source, model) == ("09:00 in Izmir", "Go")
    prompt = _prompt(seen[0][0])
    assert "- plan: str (required)" in prompt and "- now" not in prompt


def _langchain_agent(*messages: Any) -> Any:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class ToolLoopModel(GenericFakeChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

    from kedi.agent_adapter import LangChainAdapter

    return LangChainAdapter(ToolLoopModel(messages=iter(messages)))


def test_langchain_agent_binds_the_last_call() -> None:
    from langchain_core.messages import AIMessage

    def call(city: str, index: int) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[{"name": "get_time", "args": {"city": city}, "id": f"call_{index}"}],
        )

    source = "> agent: langchain\n> use: get_time\n[now @get_time] << What time is it?\n= `now`\n"
    adapter = _langchain_agent(call("Bursa", 1), call("Van", 2), AIMessage(content="done"))
    program = compile_program(parse_program(TOOLS + source), agent=adapter)
    assert program.run_main() == "09:00 in Van"

    source = "> agent: langchain\n> use: get_time\n>> Time there: [now @get_time].\n= `now`\n"
    adapter = _langchain_agent(call("Kars", 1), AIMessage(content="done"))
    program = compile_program(parse_program(TOOLS + source), agent=adapter)
    assert program.run_main() == "09:00 in Kars"


def test_the_editor_reads_a_profile_from_an_imported_file(tmp_path: Path) -> None:
    from kedi.lsp.features.diagnostics import compute_diagnostics

    (tmp_path / "shared.kedi").write_text(
        TOOLS + "> profile: clock:\n    > use: get_time\n> export:\n  get_time\n  clock\n"
    )
    ask = "[now @get_time] << What time is it?\n= `now`\n"

    def codes(source: str) -> list[str]:
        path = tmp_path / "main.kedi"
        path.write_text(source)
        return [
            str(d.code)
            for d in compute_diagnostics(source, str(path))
            if d.code == "K-CAPTURE-TOOL"
        ]

    assert codes("> import: shared\n> use: clock\n" + ask) == []
    assert codes("> import: shared\n" + ask) == ["K-CAPTURE-TOOL"]


def test_recorded_tools_note_sync_and_async_results() -> None:
    import asyncio

    from kedi.agent_adapter.tools.capture_results import ToolResults, recorded_tools
    from kedi.agent_adapter.tools.scope import required_groups
    from kedi.agent_adapter.tools.specs import ToolSpec

    async def fetch(city: str) -> str:
        return f"fetched {city}"

    def read(city: str) -> str:
        return f"read {city}"

    other = ToolSpec(fn=read, name="other", description="", json_schema={})
    tools = (
        ToolSpec(fn=fetch, name="fetch", description="", json_schema={}),
        ToolSpec(fn=read, name="read", description="", json_schema={}),
        other,
    )
    results = ToolResults()
    fetch_tool, read_tool, other_tool = recorded_tools(
        tools, {"x": ["read", "fetch"], "y": ["read"]}, results
    )
    assert other_tool is other
    assert fetch_tool.metadata["required_groups"] == ("capture:x",)
    assert read_tool.metadata["required_before_output"] is True
    # `read` is required on its own (by y) and as one choice of x: two groups, not one.
    assert set(required_groups([fetch_tool, read_tool, other_tool])) == {
        frozenset({"read"}),
        frozenset({"read", "fetch"}),
    }
    assert read_tool.fn(city="Mus") == "read Mus"
    assert asyncio.run(fetch_tool.fn(city="Tokat")) == "fetched Tokat"
    assert results.result(["read", "fetch"]) == "fetched Tokat"
    assert results.result(["read"]) == "read Mus"


RENAMED = """@clock(city: str) -> str:
  > tool:
      name: lookup_time
      risk: read_only
  = `f"09:00 in {city}"`

"""


def test_a_renamed_tool_is_captured_by_its_procedure_name() -> None:
    seen: list[Any] = []
    model = _model({"city": "Sinop"}, seen)
    source = RENAMED + "> use: clock\n[now @clock] << What time is it?\n= `now`\n"
    assert _run(source, model) == "09:00 in Sinop"
    assert "lookup_time" in json.dumps(seen[0][1])

    model = _model({"answer": {"tool": "lookup_time", "args": {"city": "Mus"}}}, [])
    source = (
        RENAMED + "> use: clock\n> use: get_weather\n"
        ">> Answer: [answer @clock | @get_weather].\n= `answer`\n"
    )
    assert _run(source, model) == "09:00 in Mus"

    model = _agent_model([("lookup_time", {"city": "Bolu"})], "done")
    source = RENAMED + "> agent: pydantic\n> use: clock\n[now @clock] << Time?\n= `now`\n"
    assert _run_agent(source, model) == "09:00 in Bolu"


def test_langchain_agent_corrects_a_turn_without_the_captured_tool() -> None:
    from langchain_core.messages import AIMessage

    call = AIMessage(
        content="", tool_calls=[{"name": "get_time", "args": {"city": "Mus"}, "id": "call_1"}]
    )
    # A text answer first: the correction asks for the tool, which the model then calls.
    adapter = _langchain_agent(AIMessage(content="It is morning."), call, AIMessage(content="ok"))
    source = "> agent: langchain\n> use: get_time\n[now @get_time] << What time is it?\n= `now`\n"
    program = compile_program(parse_program(TOOLS + source), agent=adapter)
    assert program.run_main() == "09:00 in Mus"

    adapter = _langchain_agent(AIMessage(content="no"), AIMessage(content="still no"))
    program = compile_program(parse_program(TOOLS + source), agent=adapter)
    with pytest.raises(KediExecutionError, match="Required tool get_time was not called"):
        program.run_main()


HARNESS_ASK = "> use: get_time\n[now @get_time] << What time is it?\n= `now`\n"


def test_codex_follows_up_until_the_captured_tool_returned() -> None:
    from typing import cast

    from kedi.agent_adapter.adapters import CodexAdapter
    from kedi.agent_adapter.adapters.codex.app_server import CodexAppServerClient, CodexTurnResult

    class Client:
        corrections: list[str] = []

        def run_stateless_turn_sync(self, **kwargs: Any) -> CodexTurnResult:
            self.corrections.append(kwargs["follow_up"](""))
            result = kwargs["tools"]["get_time"](city="Van")
            if inspect.isawaitable(result):
                asyncio.run(result)
            assert kwargs["follow_up"]("") is None
            return CodexTurnResult(text="done", turn={})

        def close(self) -> None:
            pass

        async def aclose(self) -> None:
            pass

    client = Client()
    adapter = CodexAdapter(model="gpt-test", client=cast(CodexAppServerClient, client))
    program = compile_program(parse_program(TOOLS + HARNESS_ASK), agent=adapter)
    assert program.run_main() == "09:00 in Van"
    assert client.corrections == [
        "Call required tool get_time and use its result before you answer."
    ]


def test_claude_stop_hook_asks_for_the_captured_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from kedi.agent_adapter.adapters import ClaudeAdapter
    from tests.test_agent_adapters import _install_fake_claude_sdk

    _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]
    reasons: list[str] = []

    async def stop(hooks: Any) -> list[dict[str, Any]]:
        return [
            await hook({"hook_event_name": "Stop"}, None, None)
            for matcher in hooks.get("Stop", [])
            for hook in matcher.hooks
        ]

    async def query(*, prompt: Any, options: Any) -> Any:
        tools = {tool.name: tool for tool in options.kwargs["mcp_servers"]["kedi"]["tools"]}
        hooks = options.kwargs["hooks"]
        reasons.extend(d["reason"] for d in await stop(hooks) if d.get("decision") == "block")
        await tools["get_time"]({"city": "Van"})
        assert not any(d.get("decision") == "block" for d in await stop(hooks))
        yield sdk.ResultMessage(result="done")

    monkeypatch.setattr(sdk, "query", query)
    program = compile_program(parse_program(TOOLS + HARNESS_ASK), agent=ClaudeAdapter())
    assert program.run_main() == "09:00 in Van"
    assert reasons == ["Call required tool get_time and use its result before you answer."]


@pytest.mark.parametrize("capture", ["[now @get_time]", "[now @get_weather | @get_time]"])
def test_a_jsonrpc_bridge_gets_the_correction_and_binds_the_call(capture: str) -> None:
    from tests.test_jsonrpc_adapter import peer

    # The bridge skips the tool in its first turn; a choice is satisfied by one of its tools.
    adapter = peer("capture")
    try:
        source = f"> use: get_time\n> use: get_weather\n{capture} << What time is it?\n= `now`\n"
        program = compile_program(parse_program(TOOLS + source), agent=adapter)
        assert program.run_main() == "09:00 in Van"
    finally:
        adapter.close()


def test_rendering_a_non_text_result_into_text_is_a_type_error() -> None:
    # #171: a capture rendered back into text follows the text rule.
    model = _model({"weather": {"city": "Van", "day": "Friday"}})
    with pytest.raises(Exception, match="renders text, but the value is of type Forecast"):
        _run("> use: get_weather\n= Forecast: [weather @get_weather]\n", model)
    model = _model({"now": {"city": "Van"}})
    assert _run("> use: get_time\n= Time: [now @get_time]\n", model) == "Time: 09:00 in Van"


def _editor(source: str, codes: tuple[str, ...]) -> list[Any]:
    from kedi.lsp.features.diagnostics import compute_diagnostics

    return [d for d in compute_diagnostics(TOOLS + source, None) if d.code in codes]


def _fixed(source: str, diagnostics: list[Any]) -> str:
    from kedi.lsp.features import compute_code_actions

    [action] = compute_code_actions(TOOLS + source, "file:///a.kedi", diagnostics)
    [edit] = action.edit.changes["file:///a.kedi"]
    lines = (TOOLS + source).split("\n")
    line = lines[edit.range.start.line]
    start, end = edit.range.start.character, edit.range.end.character
    lines[edit.range.start.line] = line[:start] + edit.new_text + line[end:]
    return "\n".join(lines)[len(TOOLS) :]


def test_the_editor_offers_quick_fixes_for_use_and_a_spaced_at() -> None:
    source = "@p() -> str:\n  >> Forecast: [w @get_weather].\n  = ok\n"
    fixed = _fixed(source, _editor(source, ("K-CAPTURE-TOOL",)))
    assert fixed == "@p() -> str:\n  > use: get_weather\n  >> Forecast: [w @get_weather].\n  = ok\n"
    assert _editor(fixed, ("K-CAPTURE-TOOL",)) == []

    source = "> use: get_weather\n>> Forecast: [w @ get_weather].\n"
    [spaced] = _editor(source, ("K-CAPTURE-SPACE",))
    assert "no space: @get_weather" in spaced.message
    assert _fixed(source, [spaced]) == "> use: get_weather\n>> Forecast: [w @get_weather].\n"


def test_the_editor_names_an_unknown_procedure_and_the_reserved_key() -> None:
    # Tools are tools (Q7): a name the editor cannot see, such as a Python function, gets the
    # same diagnostic and quick fix as a procedure.
    [unknown] = _editor(">> F [w @nope].\n", ("K-CAPTURE-UNKNOWN", "K-CAPTURE-TOOL"))
    assert unknown.code == "K-CAPTURE-TOOL"
    assert _fixed(">> F [w @nope].\n", [unknown]) == "> use: nope\n>> F [w @nope].\n"
    reserved = _editor(">> F [kedi_tool_calls].\n", ("K-RESERVED-FIELD",))
    assert [d.code for d in reserved] == ["K-RESERVED-FIELD"]
    with pytest.raises(Exception, match="kedi_tool_calls is reserved"):
        _run(">> F [kedi_tool_calls].\n", _model({"kedi_tool_calls": "x"}))


def test_the_editor_types_a_capture_as_its_procedures_result() -> None:
    from lsprotocol import types as lsp

    from kedi.lsp.features.hover import compute_hover
    from kedi.lsp.features.signatures import compute_inlay_hints
    from kedi.lsp.python_virtual.document import compute_python_virtual_document

    source = (
        "> use: get_weather\n> use: get_time\n>> F [weather @get_weather].\n"
        "[t @get_weather | @get_time] << Which?\n= `weather.summary`\n"
    )
    text = compute_python_virtual_document(TOOLS + source)["text"]
    assert "weather: Forecast = cast(Forecast" in text and "t: Forecast | str" in text
    line = TOOLS.count("\n") + 2
    hover = compute_hover(TOOLS + source, None, lsp.Position(line=line, character=7))
    assert hover is not None and "`weather: Forecast`" in hover.contents.value
    assert "the result is not shown to the model" in hover.contents.value
    whole = lsp.Range(
        start=lsp.Position(line=0, character=0), end=lsp.Position(line=99, character=0)
    )
    hints = compute_inlay_hints(TOOLS + source, None, whole)
    assert not any(h.position.line == line for h in hints)


def test_the_editor_flags_a_result_without_text_rendered_as_text() -> None:
    codes = ("K-SUBSTITUTION-TYPE",)
    assert len(_editor("> use: get_weather\n= Forecast: [weather @get_weather]\n", codes)) == 1
    assert _editor("> use: get_time\n= Time: [now @get_time]\n", codes) == []
    source = "> use: get_weather\n>> F [weather @get_weather].\n= Summary <weather>\n"
    assert len(_editor(source, codes)) == 1


def test_the_server_answers_code_actions_with_the_quick_fixes() -> None:
    from typing import cast

    from lsprotocol import types as lsp

    from kedi.lsp import server as server_module

    uri = "file:///tmp/a.kedi"
    source = TOOLS + ">> Forecast: [w @get_weather].\n"

    class Document:
        def __init__(self, text: str) -> None:
            self.source = text

    class Workspace:
        def get_text_document(self, requested_uri: str) -> Document:
            return Document(source)

    server = server_module.make_server()
    cast(Any, server.protocol)._workspace = Workspace()
    handler = server.protocol.fm.features[lsp.TEXT_DOCUMENT_CODE_ACTION]
    diagnostics = _editor(">> Forecast: [w @get_weather].\n", ("K-CAPTURE-TOOL",))
    params = lsp.CodeActionParams(
        text_document=lsp.TextDocumentIdentifier(uri=uri),
        range=diagnostics[0].range,
        context=lsp.CodeActionContext(diagnostics=diagnostics),
    )
    [action] = handler(params)
    assert action.title == "Add > use: get_weather"
    params.text_document = lsp.TextDocumentIdentifier(uri="file:///tmp/a.py")
    assert handler(params) == []


def test_langchain_accepts_a_structured_answer_once_the_required_tool_returned() -> None:
    from kedi.agent_adapter.adapters.langchain.runtime import LangChainOutputCorrectionMiddleware
    from kedi.agent_adapter.output_schema import OutputCorrection
    from kedi.agent_adapter.tools.scope import RequiredToolCalls

    required = RequiredToolCalls((frozenset({"get_time"}),))
    middleware = LangChainOutputCorrectionMiddleware(retries=1, required=required)
    with pytest.raises(OutputCorrection, match="Call required tool get_time"):
        middleware._accept({"plan": "Go"})
    required.returned.add("get_time")
    assert middleware._accept({"plan": "Go"}) == {"plan": "Go"}
    middleware.accept = lambda value: {**value, "seen": True}
    assert middleware._accept({"plan": "Go"}) == {"plan": "Go", "seen": True}


def test_a_raw_invoke_of_a_tool_with_nested_types_keeps_their_definitions() -> None:
    seen: list[Any] = []
    model = _model({"place": {"city": "Ankara", "nights": 2}}, seen)
    source = (
        "~Stay(city: str, nights: int)\n"
        "@book(place: Stay) -> str:\n  > tool:\n      risk: read_only\n"
        "  = `f'{place.city} x{place.nights}'`\n"
        "> use: book\n[booking @book] << Book Ada's stay.\n= `booking`\n"
    )
    assert _run(source, model) == "Ankara x2"
    assert seen[0][1]["$defs"]


def test_quick_fixes_skip_diagnostics_they_cannot_fix() -> None:
    from lsprotocol import types as lsp

    from kedi.lsp.features import compute_code_actions

    here = lsp.Range(start=lsp.Position(line=0, character=0), end=lsp.Position(line=0, character=1))
    other = lsp.Diagnostic(range=here, message="x", code="K-OTHER")
    stale = lsp.Diagnostic(
        range=here, message="x", code="K-CAPTURE-TOOL", data={"use": "get_time", "line": 99}
    )
    assert compute_code_actions("= ok\n", "file:///a.kedi", [other, stale]) == []


def test_hover_explains_a_raw_invoke_capture_and_its_tool_reference() -> None:
    from lsprotocol import types as lsp

    from kedi.lsp.features.hover import compute_hover

    source = TOOLS + "> use: get_time\n[now @get_time] << What time is it?\n>> T [t @get_time].\n"
    lines = source.split("\n")
    raw, template = len(lines) - 3, len(lines) - 2
    for line, column in ((raw, 1), (template, lines[template].index("@get_time") + 2)):
        hover = compute_hover(source, None, lsp.Position(line=line, character=column))
        assert hover is not None and "Holds the result of `get_time`" in hover.contents.value


def test_a_direct_pydantic_run_without_its_required_tool_still_fails() -> None:
    from kedi.agent_adapter.tools.errors import RequiredToolCallError
    from kedi.agent_adapter.tools.specs import ToolSpec

    adapter = PydanticAdapter(FunctionModel(lambda m, i: ModelResponse(parts=[TextPart("skip")])))
    lookup = ToolSpec(
        fn=lambda: "found",
        name="lookup",
        description="",
        json_schema={"type": "object", "properties": {}},
        metadata={"required_before_output": True},
    )
    with adapter.tool_scope((lookup,)):
        with pytest.raises(RequiredToolCallError, match="lookup was not called"):
            adapter.invoke_sync(prompt="Use lookup.")


CODEMODE_ASK = (
    "> codemode:\n    enabled: true\n    preload_tools: get_time\n"
    "> use: get_time\n[now @get_time] << What time is it?\n= `now`\n"
)
CODE = "t = await get_time(city='Van')"


def test_codex_in_codemode_follows_up_until_code_called_the_tool() -> None:
    from typing import cast

    from kedi.agent_adapter.adapters import CodexAdapter
    from kedi.agent_adapter.adapters.codex.app_server import CodexAppServerClient, CodexTurnResult

    class Client:
        corrections: list[str] = []

        async def run_stateless_turn(self, **kwargs: Any) -> CodexTurnResult:
            self.corrections.append(kwargs["follow_up"](""))
            await kwargs["tools"]["execute_code"](code=CODE)
            assert kwargs["follow_up"]("") is None
            return CodexTurnResult(text="done", turn={})

        def close(self) -> None:
            pass

        async def aclose(self) -> None:
            pass

    client = Client()
    adapter = CodexAdapter(model="gpt-test", client=cast(CodexAppServerClient, client))
    assert compile_program(parse_program(TOOLS + CODEMODE_ASK), agent=adapter).run_main() == (
        "09:00 in Van"
    )
    assert client.corrections[0] is not None and "get_time" in client.corrections[0]


def test_langchain_in_codemode_corrects_until_code_called_the_tool() -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    from kedi.agent_adapter.adapters import LangChainAdapter
    from tests.test_codemode_submit_outputs_adapters import _call, _Chat

    chat = _Chat(responses=[AIMessage("It is morning."), _call(CODE, "c1"), AIMessage("done")])
    program = compile_program(parse_program(TOOLS + CODEMODE_ASK), agent=LangChainAdapter(chat))
    assert program.run_main() == "09:00 in Van"
    corrections = [m for m in chat.seen[1] if isinstance(m, HumanMessage)]
    assert "Call required tool get_time" in str(corrections[-1].content)


def test_langchain_agent_fills_a_field_next_to_a_capture() -> None:
    from langchain_core.messages import AIMessage

    def output(plan: str, index: int) -> AIMessage:
        call = {"name": "final_result", "args": {"plan": plan}, "id": f"out_{index}"}
        return AIMessage(content="", tool_calls=[call])

    time = AIMessage(
        content="", tool_calls=[{"name": "get_time", "args": {"city": "Van"}, "id": "c1"}]
    )
    source = (
        "> agent: langchain\n> use: get_time\n>> Plan: [now @get_time], [plan]\n= `(now, plan)`\n"
    )
    # The structured answer comes before the tool: a correction, then the call, then the answer.
    adapter = _langchain_agent(output("Wait", 1), time, output("Go", 2))
    program = compile_program(parse_program(TOOLS + source), agent=adapter)
    assert program.run_main() == ("09:00 in Van", "Go")


def moon_phase(city: str) -> str:
    """Moon phase over a city."""
    return f"full over {city}"


def test_a_python_function_given_with_use_is_captured_in_direct_mode() -> None:
    import kedi

    model = FunctionModel(
        lambda messages, info: ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"city": "Rize"})]
        )
    )

    def ask() -> str:
        """kedi
        > use: moon_phase
        [m @moon_phase] << What is the moon like?
        = `m`
        """

    ask = kedi.query(
        adapter=PydanticAdapter(model), env={"moon_phase": moon_phase}, approval="allow"
    )(ask)
    assert ask() == "full over Rize"


def test_a_capability_tool_is_captured_in_agent_mode() -> None:
    from dataclasses import replace

    import kedi

    class CapabilityAdapter(PydanticAdapter):
        capabilities = replace(PydanticAdapter.capabilities, supports_capabilities=True)

    astro = kedi.Capability(name="astro", tools=[moon_phase])
    model = _agent_model([("moon_phase", {"city": "Rize"})], "done")

    def ask() -> str:
        """kedi
        > use: astro
        [m @moon_phase] << What is the moon like?
        = `m`
        """

    ask = kedi.query(agent=CapabilityAdapter(model), env={"astro": astro}, approval="allow")(ask)
    assert ask() == "full over Rize"


def test_a_sync_tool_returning_an_awaitable_is_captured_with_its_value() -> None:
    from kedi.agent_adapter.tools.capture_results import ToolResults, recorded_tools
    from kedi.agent_adapter.tools.specs import ToolSpec

    async def later(city: str) -> str:
        return f"later in {city}"

    def schedule(city: str) -> Any:
        return later(city)

    results = ToolResults()
    (tool,) = recorded_tools(
        (ToolSpec(fn=schedule, name="schedule", description="", json_schema={}),),
        {"x": ["schedule"]},
        results,
    )
    assert asyncio.run(tool.fn(city="Van")) == "later in Van"
    assert results.result(["schedule"]) == "later in Van"


BIG = """@big_report(city: str) -> Forecast:
  > tool:
      risk: read_only
  = `Forecast(summary=city * 60_000, rain=False)`

"""


def test_a_large_result_is_captured_as_the_tools_value_not_its_artifact_reference() -> None:
    # Agent mode keeps a result over the artifact threshold out of the model's context; the
    # capture still holds what the procedure returned (#359).
    model = _agent_model([("big_report", {"city": "Van"})], "done")
    source = (
        BIG + "> agent: pydantic\n> use: big_report\n[r @big_report] << Report.\n= `r.summary`\n"
    )
    assert _run_agent(source, model) == "Van" * 60_000


def test_a_tool_in_two_captures_satisfies_both_and_each_capture_is_its_own_group() -> None:
    extra = """@get_tide(city: str) -> str:
  > tool:
      risk: read_only
  = `f"low tide in {city}"`

"""
    # x is one of weather or time, y is time on its own: weather alone is not enough.
    asked: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        text = str(messages[-1])
        turn = sum(1 for message in messages if type(message).__name__ == "ModelResponse")
        if turn == 0:
            return ModelResponse(
                parts=[ToolCallPart("get_weather", {"city": "Rize", "day": "Mon"})]
            )
        if "Call required tool" in text:
            asked.append(text)
            return ModelResponse(parts=[ToolCallPart("get_time", {"city": "Rize"})])
        if info.output_tools:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {})])
        return ModelResponse(parts=[TextPart("done")])

    source = (
        "> agent: pydantic\n> use: get_time\n> use: get_weather\n"
        ">> Plan: [x @get_weather | @get_time], [y @get_time]\n= `y`\n"
    )
    assert _run_agent(source, FunctionModel(respond)) == "09:00 in Rize"
    assert len(asked) == 1 and "get_time" in asked[0]

    # x is a or b, y is b or c: one call to b satisfies both, with no correction.
    calls = [("get_time", {"city": "Bolu"})]
    source = (
        extra + "> agent: pydantic\n> use: get_time\n> use: get_weather\n> use: get_tide\n"
        ">> Plan: [x @get_weather | @get_time], [y @get_time | @get_tide]\n= `(x, y)`\n"
    )
    assert _run_agent(source, _agent_model(calls, {})) == ("09:00 in Bolu", "09:00 in Bolu")


def test_a_subagent_child_offering_the_captured_tool_is_not_bound_by_the_capture() -> None:
    # The capture belongs to the parent's call: a child whose profile offers the same tool ends
    # its own run without a correction (#359).
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from kedi.agent_adapter import LangChainAdapter

    child_task = "say hi please"
    child_turns: list[list[str]] = []

    class Model(GenericFakeChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
            asked = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
            done = {m.name for m in messages if isinstance(m, ToolMessage)}
            if any(child_task in text for text in asked):
                child_turns.append([text for text in asked if "required tool" in text.lower()])
                reply = AIMessage(content="child done")
            elif "delegate_task" not in done:
                call = {"subagent": "helper", "task": child_task}
                reply = AIMessage(
                    content="", tool_calls=[{"name": "delegate_task", "args": call, "id": "d1"}]
                )
            elif "get_time" not in done:
                call = {"city": "Van"}
                reply = AIMessage(
                    content="", tool_calls=[{"name": "get_time", "args": call, "id": "c1"}]
                )
            else:
                reply = AIMessage(content="done")
            return ChatResult(generations=[ChatGeneration(message=reply)])

    source = TOOLS + (
        "> profile: helper:\n  > use: get_time\n"
        "> profile: boss:\n  > subagent: helper\n  > use: get_time\n"
        "> agent: langchain\n> approval: allow\n> use: boss\n"
        "[now @get_time] << What time is it?\n= `now`\n"
    )
    adapter = LangChainAdapter(Model(messages=iter([])))
    assert compile_program(parse_program(source), agent=adapter).run_main() == "09:00 in Van"
    assert child_turns == [[]]


def test_claude_in_codemode_asks_until_code_called_the_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from kedi.agent_adapter.adapters import ClaudeAdapter
    from tests.test_agent_adapters import _install_fake_claude_sdk

    _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]
    reasons: list[str] = []

    async def stop(hooks: Any) -> list[dict[str, Any]]:
        return [
            await hook({"hook_event_name": "Stop"}, None, None)
            for matcher in hooks.get("Stop", [])
            for hook in matcher.hooks
        ]

    async def query(*, prompt: Any, options: Any) -> Any:
        tools = {tool.name: tool for tool in options.kwargs["mcp_servers"]["kedi"]["tools"]}
        hooks = options.kwargs["hooks"]
        reasons.extend(d["reason"] for d in await stop(hooks) if d.get("decision") == "block")
        await tools["execute_code"]({"code": CODE})
        assert not any(d.get("decision") == "block" for d in await stop(hooks))
        yield sdk.ResultMessage(result="done")

    monkeypatch.setattr(sdk, "query", query)
    program = compile_program(parse_program(TOOLS + CODEMODE_ASK), agent=ClaudeAdapter())
    assert program.run_main() == "09:00 in Van"
    assert len(reasons) == 1 and "get_time" in reasons[0]


def test_finalize_waits_for_the_captured_tool_on_every_adapter() -> None:
    # finalize() before the captured tool returned is refused like a missing field, so the run
    # goes on and the model calls the tool (#359).
    from langchain_core.messages import AIMessage, ToolMessage

    from kedi.agent_adapter.adapters import LangChainAdapter
    from tests.test_codemode_submit_outputs import SUBMIT
    from tests.test_codemode_submit_outputs_adapters import _call, _Chat

    early = "await submit_output_field('plan', 'Go')\nawait finalize()"
    later = "t = await get_time(city='Van')\nawait finalize()"
    chat = _Chat(responses=[_call(early, "c1"), _call(later, "c2"), AIMessage("done")])
    source = (
        "> agent: langchain\n" + SUBMIT + "    preload_tools: get_time\n> use: get_time\n"
        ">> When should Ada leave? [now @get_time], [plan: str]\n= `(now, plan)`\n"
    )
    program = compile_program(parse_program(TOOLS + source), agent=LangChainAdapter(chat))
    assert program.run_main() == ("09:00 in Van", "Go")
    first_cell = next(m for m in chat.seen[1] if isinstance(m, ToolMessage))
    assert "Required tool get_time has not returned" in str(first_cell.content)


def test_a_captured_tool_that_failed_ends_the_call_with_its_error() -> None:
    from langchain_core.messages import AIMessage

    broken = TOOLS + (
        "@get_tide(city: str) -> str:\n  > tool:\n      risk: read_only\n"
        "  = `int('no tide in ' + city)`\n\n"
    )
    call = AIMessage(
        content="", tool_calls=[{"name": "get_tide", "args": {"city": "Mus"}, "id": "call_1"}]
    )
    adapter = _langchain_agent(call, AIMessage(content="no"), AIMessage(content="still no"))
    source = "> agent: langchain\n> use: get_tide\n[t @get_tide] << When is low tide?\n= `t`\n"
    program = compile_program(parse_program(broken + source), agent=adapter)
    with pytest.raises(KediExecutionError, match="get_tide did not complete successfully"):
        program.run_main()


def test_a_template_of_captures_only_lists_no_fields_to_fill() -> None:
    prompts: list[str] = []
    inner = _agent_model([("get_time", {"city": "Rize"})], "done")

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts.append(str(messages[0]))
        return inner.function(messages, info)  # type: ignore[misc, return-value]

    source = "> agent: pydantic\n> use: get_time\n>> Plan around [now @get_time].\n= `now`\n"
    assert _run_agent(source, FunctionModel(respond)) == "09:00 in Rize"
    assert "Fields to be substituted" not in prompts[0]
    assert "The template string:" in prompts[0]


def test_a_required_tool_that_fails_later_is_named_with_its_error() -> None:
    from kedi.agent_adapter.tools.errors import RequiredToolCallError
    from kedi.agent_adapter.tools.execution import with_required_before_output
    from kedi.agent_adapter.tools.scope import (
        required_tool_call_scope,
        validate_required_tool_calls,
    )
    from kedi.agent_adapter.tools.specs import ToolSpec

    async def failing() -> str:
        raise ValueError("no tide today")

    def lookup() -> Any:
        return failing()

    tool = with_required_before_output(
        ToolSpec(fn=lookup, name="lookup", metadata={"required_before_output": True})
    )
    with required_tool_call_scope((tool,)):
        with pytest.raises(ValueError, match="no tide today"):
            asyncio.run(tool.fn())
        with pytest.raises(
            RequiredToolCallError,
            match=r"lookup did not complete successfully \(lookup: ValueError: no tide today\)",
        ):
            validate_required_tool_calls()


def test_history_keeps_the_calls_next_to_a_typed_value() -> None:
    seen: list[Any] = []
    call = {"tool": "get_time", "args": {"city": "Van"}}
    replies = iter([{"response": 3, "kedi_tool_calls": [call]}, {"plan": "Go"}])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, next(replies))])

    source = (
        "> history: enabled\n> use: get_time\n"
        "[n: int] << How many?\n>> Plan the day: [plan].\n= `plan`\n"
    )
    assert _run(source, FunctionModel(respond)) == "Go"
    [answer] = [
        json.loads(part.content)
        for message in seen[1]
        for part in getattr(message, "parts", [])
        if type(part).__name__ == "TextPart"
    ]
    assert answer == {"response": 3, "kedi_tool_calls": [call]}


def test_the_capture_holds_the_last_call_issued_not_the_last_to_finish() -> None:
    # Two calls in one turn: the later call is the capture's, however long it takes (Q10).
    from kedi.agent_adapter.tools.capture_results import ToolResults, recorded_tools
    from kedi.agent_adapter.tools.specs import ToolSpec

    async def fetch(city: str, delay: float) -> str:
        await asyncio.sleep(delay)
        return city

    results = ToolResults()
    (tool,) = recorded_tools(
        (ToolSpec(fn=fetch, name="fetch", description="", json_schema={}),),
        {"x": ["fetch"]},
        results,
    )

    async def turn() -> None:
        first = asyncio.ensure_future(tool.fn(city="Van", delay=0.05))
        await asyncio.sleep(0)
        await asyncio.gather(first, tool.fn(city="Kars", delay=0))

    asyncio.run(turn())
    assert results.result(["fetch"]) == "Kars"


def test_a_run_started_inside_a_captured_tool_is_not_bound_by_the_capture() -> None:
    # The captured tool's body runs another agent: that run did not register the tool, so
    # the capture's requirement is not its own (#359).
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    import kedi
    from kedi.agent_adapter import LangChainAdapter

    inner_turns: list[list[str]] = []

    class Inner(GenericFakeChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
            inner_turns.append([str(m.content) for m in messages if isinstance(m, HumanMessage)])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="hi"))])

    class Outer(GenericFakeChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
            if any(isinstance(m, ToolMessage) for m in messages):
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="done"))])
            call = {"name": "ask_inner", "args": {"q": "hi"}, "id": "c1"}
            reply = AIMessage(content="", tool_calls=[call])
            return ChatResult(generations=[ChatGeneration(message=reply)])

    inner = LangChainAdapter(Inner(messages=iter([])))

    def ask_inner(q: str) -> str:
        """Ask the inner agent."""
        return inner.invoke_sync(prompt=q)

    def ask() -> str:
        """kedi
        > approval: allow
        > use: ask_inner
        [r @ask_inner] << Ask the inner agent.
        = `r`
        """

    outer = LangChainAdapter(Outer(messages=iter([])))
    assert kedi.query(agent=outer, env={"ask_inner": ask_inner})(ask)() == "hi"
    assert len(inner_turns) == 1


def test_an_at_capture_is_refused_in_a_task_prompt() -> None:
    # The child fills a task's fields itself; the tool would never run (Q8).
    source = (
        "> profile: helper:\n  > instructions: Help.\n> profile: boss:\n  > subagent: helper\n"
        "> use: boss\n> task[h]: helper:\n  >> Find [t @get_time].\n= `1`\n"
    )
    with pytest.raises(KediParseError, match="write \\[x\\] in a task prompt"):
        parse_program(TOOLS + source)


@pytest.mark.parametrize("scope", ["top", "procedure"])
def test_the_editor_checks_captures_in_a_return(scope: str) -> None:
    # `= Time: [now @get_time]` is a model call; the editor checks it as the runtime does (#359).
    body = ["= Time: [now @get_time]", "= Time: [kedi_tool_calls]"]
    if scope == "procedure":
        body = [f"@ask() -> str:\n  {line}\n" for line in body]
    else:
        body = [f"{line}\n" for line in body]
    [missing] = _editor(body[0], ("K-CAPTURE-TOOL",))
    assert "needs > use: get_time" in missing.message
    assert [d.code for d in _editor(body[1], ("K-RESERVED-FIELD",))] == ["K-RESERVED-FIELD"]


def test_hover_explains_a_capture_in_a_top_level_return() -> None:
    from lsprotocol import types as lsp

    from kedi.lsp.features.hover import compute_hover

    source = TOOLS + "> use: get_time\n= Time: [now @get_time]\n"
    line = len(source.split("\n")) - 2
    column = source.split("\n")[line].index("now") + 1
    hover = compute_hover(source, None, lsp.Position(line=line, character=column))
    assert hover is not None and "Holds the result of `get_time`" in hover.contents.value


def test_the_use_quick_fix_keeps_the_files_line_endings() -> None:
    from kedi.lsp.features import compute_code_actions
    from kedi.lsp.features.diagnostics import compute_diagnostics

    source = "@get_weather(city: str) -> str:\r\n  = sunny\r\n\r\n>> Forecast [w @get_weather].\r\n"
    diagnostics = [d for d in compute_diagnostics(source, None) if d.code == "K-CAPTURE-TOOL"]
    [action] = compute_code_actions(source, "file:///a.kedi", diagnostics)
    [edit] = action.edit.changes["file:///a.kedi"]
    assert edit.new_text == "> use: get_weather\r\n"


def test_a_denied_captured_tool_ends_the_call_saying_so() -> None:
    # The final error names the denial, not a tool the model never called (#359 item 30).
    import kedi
    from kedi.agent_adapter.approvals.policy import ApprovalDecision

    def lookup(city: str) -> str:
        """Look a city up."""
        return city

    def approve(request: Any) -> ApprovalDecision:
        return ApprovalDecision.deny(reason="not today")

    def ask() -> str:
        """kedi
        > approval: `approve`
        > use: lookup
        [r @lookup] << Look up Van.
        = `r`
        """

    model = _agent_model([("lookup", {"city": "Van"})] * 3, "done")
    query = kedi.query(agent=PydanticAdapter(model), env={"approve": approve, "lookup": lookup})(
        ask
    )
    with pytest.raises(
        KediExecutionError, match="Required tool lookup was denied \\(lookup: not today\\)"
    ):
        query()


def test_a_denial_without_a_reason_is_named_too() -> None:
    from kedi.agent_adapter.tools.scope import required_tool_error

    error = required_tool_error(
        (frozenset({"lookup"}),), returned=set(), attempted=set(), denied={"lookup": ""}
    )
    assert error is not None
    assert str(error).startswith("Required tool lookup was denied; ")
