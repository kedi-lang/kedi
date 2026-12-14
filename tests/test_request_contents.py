"""What a model receives, as the course research (#383) read it: each request carries the text
that tells the model something, and nothing that only Kedi's internals need."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.agent_adapter.request import InstructionPart, call_request
from kedi.agent_adapter.request.context import (
    observe_requests,
    take_task_instructions,
    task_instructions_scope,
)
from kedi.agent_adapter.request.models import RenderedRequest, TextOutput
from kedi.agent_adapter.subagents.workflow import _workflow_description
from kedi.agent_profile import AgentProfile
from kedi.lang import compile_program, parse_program
from kedi.lsp.features.diagnostics import compute_diagnostics
from kedi.realtime.streams import DeltaSink, StreamBuffer


def _run(source: str, answers: list[Any]) -> tuple[Any, list[RenderedRequest], list[AgentInfo]]:
    """Run ``source`` with a scripted model: the program's value, every request as Kedi rendered
    it, and what the model was offered with each request."""

    queue = list(answers)
    offered: list[AgentInfo] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        offered.append(info)
        answer = queue.pop(0)
        if isinstance(answer, dict) and "tool" in answer:
            return ModelResponse(parts=[ToolCallPart(answer["tool"], answer["args"])])
        if isinstance(answer, dict):
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])
        if info.output_tools:  # A typed answer that is not an object travels as `response`.
            return ModelResponse(
                parts=[ToolCallPart(info.output_tools[0].name, {"response": answer})]
            )
        return ModelResponse(parts=[TextPart(answer)])

    runtime = compile_program(
        parse_program(source), adapter=PydanticAdapter(FunctionModel(respond))
    )
    rendered: list[RenderedRequest] = []
    try:
        with observe_requests(rendered.append):
            value = runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())
    return value, rendered, offered


def _codes(source: str, code: str) -> list[Any]:
    return [d for d in compute_diagnostics(source, None) if d.code == code]


LOOKUP = """@lookup(city: str) -> str:
  > tool:
    risk: read_only
    description: Look up facts about a city.
  = facts about <city>
"""


def test_a_record_type_reaches_the_model_without_a_stub_description() -> None:
    value, rendered, _ = _run(
        "~Report(title, score: int)\n[report: Report] << Review the parser change.\n= `report.score`\n",
        [{"title": "t", "score": 3}],
    )

    assert value == 3
    schema = rendered[0].output_json_schema
    assert schema is not None and "description" not in schema
    assert "introspection" not in json.dumps(schema)


def test_a_procedure_tool_is_described_as_a_python_function_tool_is() -> None:
    _, _, offered = _run(
        "> agent: pydantic\n"
        + LOOKUP
        + "> use: lookup\n>> The capital of France is [city].\n= <city>\n",
        [{"tool": "lookup", "args": {"city": "Paris"}}, {"city": "Paris"}],
    )
    (tool,) = [tool for tool in offered[0].function_tools if tool.name == "lookup"]

    assert tool.description == "Look up facts about a city."
    assert "description" not in tool.parameters_json_schema


def test_a_procedure_without_a_description_gets_none() -> None:
    _, _, offered = _run(
        "> agent: pydantic\n@note(text: str) -> None:\n  > tool:\n    risk: read_only\n"
        "  `print(text)`\n> use: note\n[answer] << Say hi.\n= <answer>\n",
        ["hi"],
    )

    (tool,) = [tool for tool in offered[0].function_tools if tool.name == "note"]

    assert not tool.description


def test_a_renamed_tool_is_named_alike_everywhere_the_model_reads() -> None:
    renamed = LOOKUP.replace("  > tool:\n", "  > tool:\n    name: city_facts\n")
    source = renamed + "> use: lookup\n>> The capital of France is [city].\n= <city>\n"
    _, _, offered = _run(source, [{"city": "Paris"}])
    schema = json.dumps(offered[0].output_tools[0].parameters_json_schema)

    assert '"title": "city_facts"' in schema
    assert '"title": "lookup"' not in schema
    (warning,) = _codes(source, "K-DIRECT-TOOL-RESULT")
    assert "before city_facts runs" in warning.message


def test_a_python_tool_declared_none_raises_no_direct_result_warning() -> None:
    prelude = '```\ndef note(text: str) -> None:\n    """Write a note."""\n    print(text)\n```\n'
    quiet = prelude + "> use: note\n>> Say hi as [greeting].\n= <greeting>\n"
    loud = quiet.replace("-> None", "-> str")

    assert not _codes(quiet, "K-DIRECT-TOOL-RESULT")
    assert _codes(loud, "K-DIRECT-TOOL-RESULT")


def test_a_python_block_that_does_not_parse_declares_no_tool_none() -> None:
    source = (
        "```\ndef note(text: str) -> None:\n    return (\n```\n> use: note\n>> Hi [x].\n= <x>\n"
    )

    assert _codes(source, "K-DIRECT-TOOL-RESULT")


def test_a_typed_ask_keeps_its_annotated_description() -> None:
    value, rendered, _ = _run(
        '[score: Annotated[float, "Evaluation score"]] << Rate the change.\n= `score`\n', [0.8]
    )

    assert value == 0.8
    # Direct mode wraps a scalar answer; the observed request shows the schema it sends.
    assert rendered[0].output_json_schema == {
        "type": "object",
        "properties": {"response": {"description": "Evaluation score", "type": "number"}},
        "required": ["response"],
    }


def test_a_capture_only_template_reports_the_tool_arguments_it_sends() -> None:
    source = (
        "~Forecast(summary: str, rain: bool)\n"
        "@get_weather(city: str, day: str) -> Forecast:\n"
        "  > tool:\n"
        "    risk: read_only\n"
        '  = `Forecast(summary=f"showers in {city} on {day}", rain=True)`\n'
        "> use: get_weather\n"
        ">> Ada lands in Ankara on Friday. The forecast is [weather @get_weather].\n"
        "= `weather.summary`\n"
    )
    value, rendered, _ = _run(source, [{"weather": {"city": "Ankara", "day": "Friday"}}])

    assert value == "showers in Ankara on Friday"
    weather = rendered[0].output_json_schema["properties"]["weather"]
    assert weather["properties"].keys() == {"city", "day"}
    assert weather["required"] == ["city", "day"]


def test_the_workflow_tool_description_does_not_change_between_requests() -> None:
    description = _workflow_description({"worker": None})

    assert "remaining" not in description
    assert description == _workflow_description({"worker": None})


TASK = """> profile: reviewer:
    > agent: pydantic
INSTRUCTIONS> profile: coordinator:
    > agent: pydantic
    > subagent: reviewer
> use: coordinator
[change] = Add an export endpoint
> task [job]: reviewer:
    >> The main issue in <change> is [issue: str].
> await [review]: job
= `review.output`
"""


def test_a_task_with_captures_reaches_its_child_as_a_template() -> None:
    value, rendered, _ = _run(
        TASK.replace("INSTRUCTIONS", "    > instructions: Review only the supplied change.\n"),
        [{"task_summary": "Found it.", "final_result": {"issue": "no integration tests"}}],
    )
    (child,) = rendered

    assert value.issue == "no integration tests"
    assert child.user == (
        "Fields to be substituted into the template string for final construction: (issue).\n\n"
        "The template string:\nThe main issue in Add an export endpoint is [issue]."
    )
    # The template's rules, then the child's own parts: its instructions and the artifact
    # contract each in a part of their own.
    assert [part.identity for part in child.instruction_parts] == [
        "template.instructions",
        "profile.instructions",
        "artifacts.instructions",
    ]
    assert child.instruction_parts[1].content == "Review only the supplied change."


def test_a_child_without_instructions_gets_no_profile_part() -> None:
    _, rendered, _ = _run(
        TASK.replace("INSTRUCTIONS", ""),
        [{"task_summary": "Found it.", "final_result": {"issue": "no integration tests"}}],
    )

    assert [part.identity for part in rendered[0].instruction_parts] == [
        "template.instructions",
        "artifacts.instructions",
    ]


def test_task_instructions_go_to_one_child_only() -> None:
    part = InstructionPart(identity="template.instructions", source="runtime", content="rules")

    with task_instructions_scope((part,)):
        assert take_task_instructions() == (part,)
        # The children that child starts in turn get none.
        assert take_task_instructions() == ()
    assert take_task_instructions() == ()


def test_call_request_takes_ready_parts() -> None:
    part = InstructionPart(identity="profile.instructions", source="profile", content="Be brief.")

    request = call_request(
        prompt="Hi.",
        output=TextOutput(),
        instructions=(part,),
        profile=AgentProfile(system="ignored"),
        capabilities=None,
    )

    assert request.instructions == (part,)


def test_text_after_a_tool_call_starts_on_a_new_line() -> None:
    buffer = StreamBuffer()
    sink = DeltaSink(buffer, {"run"}, "text")

    sink.end_message("run")  # A boundary before any text adds nothing.
    sink.publish("run", "Checking.")
    sink.end_message("other")  # Another run's boundary is not this stream's.
    sink.publish("run", " Still checking.")
    sink.end_message("run")
    sink.publish("run", "Done.")
    buffer.end()

    assert list(buffer.read()) == ["Checking.", " Still checking.", "\n", "Done."]
