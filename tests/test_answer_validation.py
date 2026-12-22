"""A model's answer is JSON: a `~Type` field takes its JSON form on every path (#460).

A `~Type` is a strict model. Strict validation reads a date from its ISO string only when it
validates JSON; a path that decoded the answer first and validated the object refused it.
"""

from __future__ import annotations

import json
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import kedi.agent_adapter.adapters.claude.messages as claude_messages
import kedi.agent_adapter.adapters.codex.adapter as codex_adapter
from kedi.agent_adapter import PydanticAdapter
from kedi.agent_adapter.adapters.codex.app_server import CodexTurnResult
from kedi.agent_adapter.output_schema import validate_answer
from kedi.engine import SequentialEngine
from kedi.lang import compile_program, parse_program

UUID_TEXT = "0b8f2a52-7c1e-4d3a-9e61-2f6a1c3d4e5f"
# A field type, its JSON form, and the value it stands for.
JSON_FORMS = [
    ("date", "2026-11-03", date(2026, 11, 3)),
    ("datetime", "2026-11-03T09:30:00", datetime(2026, 11, 3, 9, 30)),
    ("time", "09:30:00", time(9, 30)),
    ("UUID", UUID_TEXT, UUID(UUID_TEXT)),
    ("Decimal", "12.50", Decimal("12.50")),
    ("set[int]", [1, 2], {1, 2}),
    ("int", 7, 7),
    ("list[int]", [1, 2], [1, 2]),
]
PRELUDE = (
    "```\nfrom datetime import date, datetime, time\n"
    "from decimal import Decimal\nfrom uuid import UUID\n```\n"
)


class Launch(BaseModel):
    """What a `~Launch(name: str, when: date)` builds."""

    model_config = ConfigDict(strict=True, extra="forbid")

    name: str
    when: date


def _answering(answer: Any) -> PydanticAdapter:
    """A Pydantic AI adapter whose model answers one typed request with ``answer``, as JSON."""

    def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        if info.output_tools:
            return ModelResponse(
                parts=[ToolCallPart(info.output_tools[0].name, json.dumps(answer))]
            )
        return ModelResponse(parts=[TextPart(json.dumps(answer))])

    return PydanticAdapter(model=FunctionModel(respond))


@pytest.mark.parametrize(("kind", "wire", "value"), JSON_FORMS, ids=[row[0] for row in JSON_FORMS])
@pytest.mark.parametrize("lane", ["adapter", "agent"], ids=["direct", "agent"])
def test_a_typed_field_inside_a_type_takes_its_json_form(
    kind: str, wire: Any, value: Any, lane: str
) -> None:
    source = f"{PRELUDE}~Box(value: {kind})\n[box: Box] << Fill the box.\n= `box.value`\n"
    runtime = compile_program(
        parse_program(source), **{lane: _answering({"value": wire})}, engine=SequentialEngine()
    )

    assert runtime.run_main() == value


def test_a_direct_answer_is_still_validated_strictly() -> None:
    source = "~Box(value: int)\n[box: Box] << Fill the box.\n= `box.value`\n"
    runtime = compile_program(
        parse_program(source), adapter=_answering({"value": "7"}), engine=SequentialEngine()
    )

    with pytest.raises(Exception, match="Input should be a valid integer"):
        runtime.run_main()


def test_validate_answer_reads_json_forms_and_keeps_strictness() -> None:
    validator = TypeAdapter(Launch)

    launch = validate_answer(validator, {"name": "Apollo", "when": "2026-11-03"})

    assert launch == Launch(name="Apollo", when=date(2026, 11, 3))
    with pytest.raises(ValidationError, match="valid date"):
        validator.validate_python({"name": "Apollo", "when": "2026-11-03"})
    with pytest.raises(ValidationError, match="valid string"):
        validate_answer(validator, {"name": 7, "when": "2026-11-03"})
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        validate_answer(validator, {"name": "Apollo", "when": "2026-11-03", "crew": 3})


def test_the_claude_harness_reads_a_date_inside_a_type() -> None:
    answer = {"name": "Apollo", "when": "2026-11-03"}

    assert claude_messages._structured_output_value(answer, Launch) == Launch(
        name="Apollo", when=date(2026, 11, 3)
    )
    assert claude_messages._structured_output_value({"value": ["2026-11-03"]}, list[date]) == [
        date(2026, 11, 3)
    ]


def test_the_codex_harness_reads_a_date_inside_a_type() -> None:
    result = CodexTurnResult(text='{"name":"Apollo","when":"2026-11-03"}', turn={})

    assert codex_adapter._parse_structured_result(result, Launch) == Launch(
        name="Apollo", when=date(2026, 11, 3)
    )
