"""`[x @tool]` captures (#172 part 2): the model writes a tool's arguments, Kedi calls it, and the
capture holds the result. The model never sees the result."""

from __future__ import annotations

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


def test_an_at_capture_is_refused_in_initializations_and_claims() -> None:
    for source in ("[x @get_time] = text\n", "> if: [x @get_time] holds\n  = `1`\n= `2`\n"):
        with pytest.raises(KediParseError):
            parse_program(TOOLS + source)


def test_langchain_binds_a_capture_the_same_way() -> None:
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
            call = {"name": "final_result", "args": {"now": {"city": "Ankara"}}, "id": "c1"}
            message = AIMessage(content="", tool_calls=[call])
            return ChatResult(generations=[ChatGeneration(message=message)])

    source = "> use: get_time\n>> The time is [now @get_time].\n= `now`\n"
    runtime = compile_program(parse_program(TOOLS + source), adapter=LangChainAdapter(Scripted()))
    assert runtime.run_main() == "09:00 in Ankara"


def test_a_raw_invoke_answers_with_the_tools_call() -> None:
    model = _model({"now": {"tool": "get_time", "args": {"city": "Izmir"}}})
    source = (
        "> use: get_weather\n> use: get_time\n"
        "[now @get_weather | @get_time] << What time is it where Ada lands?\n= `now`\n"
    )
    assert _run(source, model) == "09:00 in Izmir"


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
    model = _model({"now": {"city": "Ordu"}}, [])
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


def test_agent_mode_fails_when_the_captured_tool_was_not_called() -> None:
    model = _agent_model([], {"plan": "Go"})
    source = "> agent: pydantic\n> use: get_time\n>> Plan: [now @get_time], [plan]\n= `plan`\n"
    with pytest.raises(KediExecutionError, match="the agent did not call get_time"):
        _run_agent(source, model)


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

    (tmp_path / "shared.kedi").write_text(TOOLS + "> profile: clock:\n    > use: get_time\n")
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
    fetch_tool, read_tool, other_tool = recorded_tools(tools, {"fetch", "read"}, results)
    assert other_tool is other
    assert read_tool.fn(city="Mus") == "read Mus"
    assert asyncio.run(fetch_tool.fn(city="Tokat")) == "fetched Tokat"
    assert results.result("x", ["read", "fetch"]) == "fetched Tokat"
    assert results.result("y", ["read"]) == "read Mus"


RENAMED = """@clock(city: str) -> str:
  > tool:
      name: lookup_time
      risk: read_only
  = `f"09:00 in {city}"`

"""


def test_a_renamed_tool_is_captured_by_its_procedure_name() -> None:
    seen: list[Any] = []
    model = _model({"now": {"city": "Sinop"}}, seen)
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
