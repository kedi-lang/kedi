"""A template's output schema holds its fields only: how to fill them is in the instructions."""

import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.tools import ToolDefinition

from kedi.agent_adapter import PydanticAdapter
from kedi.lang import compile_program, parse_program

# What Pydantic AI writes on an output tool whose type has no description.
PYDANTIC_AI_DEFAULT = "The final response which ends this conversation"


@pytest.mark.parametrize("mode", ["agent", "adapter"])
def test_a_template_states_its_rules_in_the_instructions_not_the_schema(mode: str) -> None:
    seen: list[tuple[ToolDefinition, str]] = []

    def respond(messages, info):
        tool = info.output_tools[0]
        seen.append((tool, info.instructions or ""))
        return ModelResponse([ToolCallPart(tool.name, {"message": "The message is a sentence."})])

    adapter = PydanticAdapter(FunctionModel(respond))
    runtime = compile_program(
        parse_program(">> The message is [message: str].\n= `message`\n"), **{mode: adapter}
    )
    try:
        # A value that is a full sentence is kept as the model returned it.
        assert runtime.run_main() == "The message is a sentence."
    finally:
        runtime.artifacts.close()
    tool, instructions = seen[0]
    assert "<TemplateInstructions>" in instructions
    assert "description" not in tool.parameters_json_schema
    # Kedi describes no output tool; an agent run's carries Pydantic AI's own default.
    assert tool.description == (PYDANTIC_AI_DEFAULT if mode == "agent" else None)


def test_direct_python_produce_keeps_native_output_description():
    class Result(BaseModel):
        """An ordinary application result."""

        message: str

    def respond(messages, info):
        assert info.output_tools[0].description == "An ordinary application result."
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {"message": "ready"})])

    result = PydanticAdapter(FunctionModel(respond)).produce_sync(
        "Write a report.", output_type=Result
    )
    assert result.message == "ready"


def test_decision_template_does_not_receive_completion_instructions():
    class DecisionModel(FunctionModel):
        kedi_prompt_mode = "decision"

    def respond(messages, info):
        assert "TemplateInstructions" not in (info.instructions or "")
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {"approved": True})])

    runtime = compile_program(
        parse_program(
            ">> Two plus two equals four, so approval is [approved: bool].\n= `approved`\n"
        ),
        agent=PydanticAdapter(DecisionModel(respond)),
    )
    try:
        assert runtime.run_main() is True
    finally:
        runtime.artifacts.close()
