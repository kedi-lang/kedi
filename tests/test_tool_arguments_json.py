"""A model's tool arguments are JSON: a procedure's typed parameter takes its JSON form.

Strict validation reads a date, a UUID, an enum or a set from its JSON form only when it
validates JSON. A procedure used as a tool validated the decoded arguments as Python objects, so
a model could not call a tool with a `date` parameter at all, nor with a `~Type` that has one.
A Python function did the same with a strict model of its own.
"""

from __future__ import annotations

import json
from datetime import date
from enum import Enum
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter import PydanticAdapter
from kedi.agent_adapter.tools.validation import (
    _annotated_argument,
    _model_argument,
    _python_callable_argument_validator,
)
from kedi.engine import SequentialEngine
from kedi.lang import compile_program, parse_program
from kedi.lang.ast import TypeRef
from kedi.lang.compiler.type_system import KediType, json_form

UUID_TEXT = "0b8f2a52-7c1e-4d3a-9e61-2f6a1c3d4e5f"
# A parameter, the arguments a model writes for it, and the expression the tool returns.
CALLS = [
    ("launch: Launch", {"launch": {"name": "Apollo", "when": "2026-11-03"}}, "launch.when", "date"),
    ("when: date", {"when": "2026-11-03"}, "when", "date"),
    (
        "launches: list[Launch]",
        {"launches": [{"name": "Apollo", "when": "2026-11-03"}]},
        "launches[0].when",
        "date",
    ),
    ("ref: UUID", {"ref": UUID_TEXT}, "ref", "UUID"),
    ("ids: set[int]", {"ids": [1, 2]}, "ids", "set"),
    ("price: Decimal", {"price": "1.50"}, "price", "Decimal"),
    ("level: Level", {"level": "high"}, "level", "Level"),
    ("count: int", {"count": 7}, "count", "int"),
    ("name: str", {"name": "Apollo"}, "name", "str"),
]


class Level(str, Enum):
    HIGH = "high"


class Flight(BaseModel):
    """A strict model of a Python tool's own."""

    model_config = ConfigDict(strict=True)

    when: date


def log(flight: Flight, level: Level, day: date, note: str = "none") -> str:
    """Log a flight."""
    return note


class Launch(BaseModel):
    """What a `~Launch(name: str, when: date)` builds."""

    model_config = ConfigDict(strict=True, extra="forbid")

    name: str
    when: date


def _tool_result(parameter: str, arguments: dict[str, Any], expression: str) -> str:
    """What the tool `record` returns to a model that calls it with ``arguments``."""

    source = f"""```
from datetime import date
from decimal import Decimal
from enum import Enum
from uuid import UUID

class Level(str, Enum):
    HIGH = "high"
```
~Launch(name: str, when: date)

@record({parameter}) -> str:
    = `type({expression}).__name__`

> approval: allow
> use: record
[answer] << Record it and repeat what the tool returned.
= <answer>
"""

    def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        last = messages[-1].parts[-1]
        if isinstance(last, ToolReturnPart):
            return ModelResponse(parts=[TextPart(str(last.content))])
        return ModelResponse(parts=[ToolCallPart("record", json.dumps(arguments))])

    runtime = compile_program(
        parse_program(source),
        agent=PydanticAdapter(model=FunctionModel(respond)),
        engine=SequentialEngine(),
    )
    return str(runtime.run_main())


@pytest.mark.parametrize(
    ("parameter", "arguments", "expression", "kind"), CALLS, ids=[row[0] for row in CALLS]
)
def test_a_model_fills_a_typed_tool_parameter_from_json(
    parameter: str, arguments: dict[str, Any], expression: str, kind: str
) -> None:
    assert _tool_result(parameter, arguments, expression) == kind


def test_a_python_function_takes_its_arguments_from_json_too() -> None:
    validate = _python_callable_argument_validator(log)
    filled = {
        "flight": Flight(when=date(2026, 11, 3)),
        "level": Level.HIGH,
        "day": date(2026, 11, 4),
        "note": "none",
    }

    # As a model writes them: the strict model of the function's own takes its date.
    wire = {"flight": {"when": "2026-11-03"}, "level": "high", "day": "2026-11-04"}
    assert validate(wire) == filled
    assert log(**validate(wire)) == "none"
    # As code hands them over, in code mode.
    assert validate({key: value for key, value in filled.items() if key != "note"}) == filled


def test_a_python_functions_own_value_is_validated_as_the_object_it_is() -> None:
    assert _annotated_argument(date, date(2026, 11, 3), None) == date(2026, 11, 3)
    assert _annotated_argument(date, "2026-11-03", None) == date(2026, 11, 3)
    with pytest.raises(ValidationError, match="valid date"):
        _annotated_argument(date, {1, 2}, None)


def test_a_tool_argument_is_still_validated_strictly() -> None:
    refused = _tool_result("count: int", {"count": "7"}, "count")

    assert "Parameter 'count' does not match annotated type: Input should be a valid" in refused


def test_a_refused_argument_says_where_it_does_not_fit_and_why() -> None:
    """A model corrects what it is told of, as with a Python function's arguments."""
    plans = [{"name": "Apollo", "when": "2026-11-03"}, {"name": "Gemini", "when": "3 November"}]
    refused = _tool_result("plans: list[Launch]", {"plans": plans}, "len(plans)")

    assert (
        "'plans' does not match annotated type: [1].when: Input should be a valid date" in refused
    )
    missing = _tool_result("launch: Launch", {"launch": {"name": "Apollo"}}, "launch.name")
    assert "'launch' does not match annotated type: when: Field required" in missing


def test_a_type_argument_is_read_from_a_json_object_or_its_text() -> None:
    launch = Launch(name="Apollo", when=date(2026, 11, 3))
    wire = {"name": "Apollo", "when": "2026-11-03"}

    assert _model_argument(Launch, wire, None) == launch
    assert _model_argument(Launch, json.dumps(wire), None) == launch
    # A program's own values are coerced as before: an instance, and a dict of Python objects.
    assert _model_argument(Launch, launch, None) is launch
    assert _model_argument(Launch, {"name": "Apollo", "when": date(2026, 11, 3)}, None) == launch
    with pytest.raises(ValidationError, match="valid string"):
        _model_argument(Launch, {"name": 7, "when": "2026-11-03"}, None)
    with pytest.raises(ValueError, match="Launch"):
        _model_argument(Launch, "Apollo on 3 November", None)


def test_only_a_value_with_a_json_form_is_validated_as_json() -> None:
    runtime = compile_program(parse_program("= `1`\n"), engine=SequentialEngine())
    kind = KediType(TypeRef(name="date"))

    assert json_form({"when": "2026-11-03"}) == '{"when": "2026-11-03"}'
    assert json_form({"when": date(2026, 11, 3)}) is None
    assert kind.validate(runtime, None, "2026-11-03", wire=True) == date(2026, 11, 3)
    assert kind.validate(runtime, None, date(2026, 11, 3), wire=True) == date(2026, 11, 3)
    # A program's own value is not JSON: a string is not a date there.
    with pytest.raises(ValidationError, match="valid date"):
        kind.validate(runtime, None, "2026-11-03")
