"""``> codemode: submit_outputs: enabled``: code fills typed captures (#330)."""

from __future__ import annotations

import asyncio
import enum
import json
import math
import threading
from concurrent.futures import Future
from dataclasses import replace
from datetime import date, datetime, time
from typing import Annotated, Any, Literal, Optional, Sequence

import pytest
from pydantic import BaseModel, Field
from pydantic_ai import Tool
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter.adapters.pydantic import PydanticAdapter
from kedi.agent_adapter.codemode import CodeModeLimits, CodeModeSession
from kedi.agent_adapter.codemode.submissions import (
    SubmittedFields,
    SubmittedOutputsInterrupted,
    python_type_text,
)
from kedi.agent_adapter.request import (
    RawPromptBuilder,
    RunRequestAssembler,
    SubmittedOutput,
    agent_run_request_scope,
    output_validator,
    request_diagnostics,
)
from kedi.agent_adapter.request.models import output_json_schema
from kedi.agent_profile import AgentProfile
from kedi.core.model_calls import _settle_future, _SubmittedCall
from kedi.engine import JobManagerEngine, SequentialEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.media import Image

SUBMIT = "> codemode:\n    submit_outputs: enabled\n"


class Throttled(Exception):
    status_code = 429


class Line(BaseModel):
    sku: str
    qty: int


def _parts(messages: list[ModelMessage], kind: type) -> list[Any]:
    return [
        part
        for message in messages
        for part in getattr(message, "parts", [])
        if isinstance(part, kind)
    ]


def _prompt(messages: list[ModelMessage]) -> str:
    return str(_parts(messages, UserPromptPart)[0].content)


def _cells(messages: list[ModelMessage]) -> list[Any]:
    """What each ``execute_code`` call returned, in order."""

    return [
        part.content
        for part in _parts(messages, ToolReturnPart) + _parts(messages, RetryPromptPart)
        if part.tool_name == "execute_code"
    ]


def _scripted(*scripts: str, final: str = "", seen: list[Any] | None = None) -> FunctionModel:
    """A model that runs each script with ``execute_code`` in turn, then ends with ``final``."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if seen is not None:
            seen.append((messages, info))
        done = len(_cells(messages))
        if done < len(scripts):
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": scripts[done]})])
        return ModelResponse(parts=[TextPart(final)])

    return FunctionModel(respond)


def _run(source: str, model: FunctionModel, **options: Any) -> Any:
    adapter = options.pop("adapter", None) or PydanticAdapter(model)
    return compile_program(parse_program(source), adapter=adapter, **options).run_main()


# ------------------------------------------------------------------ the fields


def _fields(**types: Any) -> SubmittedFields:
    return SubmittedFields(types)


def test_a_submitted_value_is_validated_and_final() -> None:
    accepted: list[tuple[str, Any]] = []
    fields = SubmittedFields(
        {"summary": str, "lines": list[Line], "note": Optional[str]},
        on_accept=lambda name, value: accepted.append((name, value)),
    )

    assert fields.names == ("summary", "lines", "note")
    assert fields.missing() == ("summary", "lines")
    assert fields.submit("lines", [{"sku": "a", "qty": 2}]) == "lines accepted"
    assert accepted == [("lines", [Line(sku="a", qty=2)])]
    # An equal value is no error, so a corrected script may repeat it.
    assert fields.submit("lines", [{"sku": "a", "qty": 2}]) == "lines already accepted, unchanged"
    with pytest.raises(ValueError, match="lines was already accepted with a different value"):
        fields.submit("lines", [])
    with pytest.raises(ValueError) as rejected:
        fields.submit("summary", 5)
    assert str(rejected.value) == (
        "summary rejected: summary: Input should be a valid string. Expected type: str. "
        "Already accepted (final): lines. Still missing: summary."
    )
    with pytest.raises(
        ValueError, match=r"unknown output field 'total'; the fields are: summary, lines, note"
    ):
        fields.submit("total", 1)
    with pytest.raises(ValueError, match="Missing output fields: summary: str. Submit them"):
        fields.finalize()
    with pytest.raises(ValueError, match="missing outputs: summary: str"):
        fields.values()
    assert fields.missing_message().startswith("Missing outputs: summary: str.")

    fields.submit("summary", "one line")
    assert fields.finalize() is True
    assert fields.accepted() == ("summary", "lines")
    # An optional field never submitted is None.
    assert fields.values() == {"summary": "one line", "lines": [Line(sku="a", qty=2)], "note": None}
    assert accepted[-1] == ("summary", "one line")


def test_a_nested_error_names_its_path() -> None:
    fields = _fields(lines=list[Line])

    with pytest.raises(ValueError, match=r"lines\[1\]\.qty: Input should be a valid integer"):
        fields.submit("lines", [{"sku": "a", "qty": 1}, {"sku": "b", "qty": "three"}])


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (int, "the value contains a class, which has no JSON form"),
        (math.nan, "the value has no JSON form"),
    ],
)
def test_a_value_without_json_form_is_rejected(value: Any, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _fields(score=float).submit("score", value)


def test_values_are_validated_as_the_structured_answer_is() -> None:
    class Color(enum.Enum):
        RED = "red"

    fields = _fields(day=date, pair=tuple[int, str], color=Color, tags=set[str])

    # A script holds JSON-shaped values: a date as text, a tuple as a list, an enum by value.
    fields.submit("day", "2026-12-04")
    fields.submit("pair", [1, "a"])
    fields.submit("color", "red")
    fields.submit("tags", ["x", "x"])
    assert fields.values() == {
        "day": date(2026, 12, 4),
        "pair": (1, "a"),
        "color": Color.RED,
        "tags": {"x"},
    }


def test_the_setting_is_a_boolean() -> None:
    from kedi.agent_profile import CodeModeSettings

    with pytest.raises(TypeError, match="codemode submit_outputs must be a boolean"):
        CodeModeSettings(submit_outputs="enabled")  # type: ignore[arg-type]


def test_a_field_needs_at_least_one_output() -> None:
    with pytest.raises(ValueError, match="at least one output field"):
        SubmittedFields({})


def test_the_prompt_lists_fields_in_python_notation() -> None:
    class Kind(enum.Enum):
        A = "a"
        B = 2

    class Node(BaseModel):
        name: str = Field(description="display name")
        children: list[Node] = []

    class Order(BaseModel):
        lines: list[Line]
        root: Node

    fields = SubmittedFields(
        {
            "order": Order,
            "note": Annotated[Optional[str], "a short note"],
            "kind": Literal["x", 1],
        }
    )

    assert fields.prompt_section() == (
        "Output fields. Fill each with `await submit_output_field(name, value)`, then "
        "`await finalize()`:\n"
        "- order: Order (required)\n"
        "- note: str | None (optional, None if not submitted): a short note\n"
        '- kind: Literal["x", 1] (required)\n'
        "\n"
        "class Order(TypedDict):\n"
        "    lines: list[Line]\n"
        "    root: Node\n"
        "\n"
        "class Line(TypedDict):\n"
        "    sku: str\n"
        "    qty: int\n"
        "\n"
        "class Node(TypedDict):\n"
        "    name: str  # display name\n"
        "    children: NotRequired[list[Node]]"
    )
    assert SubmittedOutput(fields=fields).schema == {
        "order": "Order",
        "note": "str | None",
        "kind": 'Literal["x", 1]',
    }
    definitions: list[str] = []
    assert python_type_text(Kind, definitions) == 'Literal["a", 2]'


@pytest.mark.parametrize(
    ("annotation", "text"),
    [
        (Any, "Any"),
        (None, "None"),
        (int | None, "int | None"),
        (int | str, "int | str"),
        (list, "list[Any]"),
        (tuple, "tuple[Any, ...]"),
        (tuple[int, str], "tuple[int, str]"),
        (frozenset[int], "set[int]"),
        (Sequence[str], "list[str]"),
        (tuple[int, ...], "tuple[int, ...]"),
        (dict[str, float], "dict[str, float]"),
        (dict, "dict[Any, Any]"),
        (Image, "Image"),
        (datetime, "str (ISO 8601 datetime)"),
        (time, "str (ISO 8601 time)"),
        (bytes, "bytes"),
        ("Forward", "'Forward'"),
    ],
)
def test_python_type_text(annotation: Any, text: str) -> None:
    assert python_type_text(annotation, []) == text


def test_an_empty_declared_type_still_has_a_body() -> None:
    class Empty(BaseModel):
        pass

    definitions: list[str] = []
    python_type_text(Empty, definitions)
    assert definitions == ["class Empty(TypedDict):\n    pass"]


def test_submitted_output_has_no_schema_and_no_validator() -> None:
    output = SubmittedOutput(fields=_fields(answer=str))

    assert output_json_schema(output) is None
    assert output_validator(output) is None


# ------------------------------------------------------------------ the sandbox


def test_the_sandbox_functions_raise_inside_the_script() -> None:
    async def run() -> None:
        fields = _fields(total=int, label=str)
        session = CodeModeSession(submissions=fields)

        async def invoke(_name: str, _arguments: dict[str, Any]) -> Any:
            raise AssertionError("no host tool is called")

        first = await session.execute_code(
            code="t = 4\nawait submit_output_field('total', t)\nprint('sent')\nawait finalize()",
            invoke=invoke,
        )
        assert first["output"] == "sent"
        assert first["error"].startswith("ValueError: Missing output fields: label: str.")
        # Variables and accepted fields persist; the script catches a rejection itself.
        second = await session.execute_code(
            code=(
                "try:\n    await submit_output_field('label', t)\nexcept ValueError as e:\n"
                "    print(e)\nawait submit_output_field(name='label', value=str(t))\nawait finalize()"
            ),
            invoke=invoke,
        )
        assert second["result"] is True
        assert second["output"].startswith("label rejected: label: Input should be a valid string.")
        assert fields.values() == {"total": 4, "label": "4"}
        await session.close()

    asyncio.run(run())


def test_submissions_count_as_nested_calls() -> None:
    async def run() -> None:
        session = CodeModeSession(CodeModeLimits(max_nested_calls=2), submissions=_fields(a=int))

        async def invoke(_name: str, _arguments: dict[str, Any]) -> Any:
            raise AssertionError("no host tool is called")

        with pytest.raises(Exception, match="at most 2 nested calls"):
            await session.execute_code(
                code="await submit_output_field('a', 1)\nawait finalize()\nawait finalize()",
                invoke=invoke,
            )
        await session.close()

    asyncio.run(run())


def test_an_unawaited_submission_runs_nothing() -> None:
    async def run() -> None:
        fields = _fields(a=int)
        session = CodeModeSession(submissions=fields)

        async def invoke(_name: str, _arguments: dict[str, Any]) -> Any:
            raise AssertionError("no host tool is called")

        with pytest.raises(Exception, match="submit_output_field on line 1"):
            await session.execute_code(code="submit_output_field('a', 1)", invoke=invoke)
        assert fields.accepted() == ()
        await session.close()

    asyncio.run(run())


def test_submit_outputs_reserves_the_function_names() -> None:
    adapter = PydanticAdapter(_scripted(), tools=[Tool(lambda: "ok", name="finalize")])

    with pytest.raises(Exception, match="submit_outputs reserves the sandbox functions"):
        _run(SUBMIT + "[x: int] << Count.\n= `x`\n", _scripted(), adapter=adapter)


# ------------------------------------------------------------------ templates


ORDER = (
    "~Line(sku: str, qty: int)\n"
    + SUBMIT
    + ">> Summarize the order as [summary: str] and give its lines as [lines: list[Line]].\n"
)


@pytest.mark.parametrize("engine", [None, SequentialEngine()])
def test_code_fills_a_template(engine: Any) -> None:
    seen: list[Any] = []
    model = _scripted(
        "rows = [{'sku': 'a', 'qty': 2}]\nawait submit_output_field('lines', rows)\n"
        "await submit_output_field('summary', 'one line')\nawait finalize()",
        seen=seen,
    )
    options = {} if engine is None else {"engine": engine}

    assert _run(ORDER + "= `(summary, [l.qty for l in lines])`\n", model, **options) == (
        "one line",
        [2],
    )
    messages, info = seen[0]
    prompt = _prompt(messages)
    assert prompt.endswith(
        "The template string:\nSummarize the order as [summary] and give its lines as [lines].\n\n"
        "Output fields. Fill each with `await submit_output_field(name, value)`, then "
        "`await finalize()`:\n- summary: str (required)\n- lines: list[Line] (required)\n"
        # Artifacts are enabled by default, so a field can also be bound to an artifact.
        "A value held in an artifact is submitted by its ref_id, without reading it: "
        "`await submit_output_field(name, artifact=ref_id)`.\n\n"
        "class Line(TypedDict):\n    sku: str\n    qty: int"
    )
    # A text turn: no output tool, the rules in the CodeMode instructions.
    assert info.output_tools == []
    assert "Then call `await finalize()`." in info.instructions
    assert "by submitting its replacement value from code" in info.instructions


def test_a_turn_that_ends_with_fields_missing_is_corrected() -> None:
    seen: list[Any] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        corrections = [
            p for p in _parts(messages, UserPromptPart) if "retry_feedback" in str(p.content)
        ]
        if not corrections:
            return ModelResponse(parts=[TextPart("I am done.")])
        if not _cells(messages):
            code = "await submit_output_field('lines', [])\nawait submit_output_field('summary', 'none')"
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        return ModelResponse(parts=[TextPart("now done")])

    assert _run(ORDER + "= `summary`\n", FunctionModel(respond)) == "none"
    correction = next(
        p for p in _parts(seen[-1], UserPromptPart) if "retry_feedback" in str(p.content)
    )
    assert "Missing outputs: summary: str, lines: list[Line]." in str(correction.content)


def test_a_turn_that_never_fills_its_fields_fails() -> None:
    with pytest.raises(
        KediExecutionError, match=r"missing outputs: summary: str, lines: list\[Line\]"
    ):
        _run(ORDER + "= `summary`\n", _scripted(final="done"))


def test_an_optional_field_takes_none() -> None:
    source = (
        SUBMIT + ">> Answer [answer: str] and maybe [note: Optional[str]].\n= `(answer, note)`\n"
    )

    assert _run(
        source, _scripted("await submit_output_field('answer', 'yes')\nawait finalize()")
    ) == (
        "yes",
        None,
    )


def test_a_dependent_starts_when_its_field_is_submitted() -> None:
    note_started = threading.Event()
    order: list[str] = []

    async def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if _prompt(messages).startswith("Write a note"):
            note_started.set()
            return ModelResponse(parts=[TextPart("noted")])
        if not _cells(messages):
            code = (
                "await submit_output_field('lines', ['x'])\n"
                "await submit_output_field('summary', 's')"
            )
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        for _ in range(3000):  # waits only when early start is broken
            if note_started.is_set():
                break
            await asyncio.sleep(0.01)
        order.append(f"first call ends, note started: {note_started.is_set()}")
        return ModelResponse(parts=[TextPart("")])

    source = (
        SUBMIT
        + ">> Summarize as [summary: str] with lines [lines: list[str]].\n"
        + "> codemode: disabled\n[note] << Write a note for <lines>.\n= `(summary, note)`\n"
    )

    assert _run(source, FunctionModel(respond)) == ("s", "noted")
    assert order == ["first call ends, note started: True"]


def test_a_failure_after_a_field_was_accepted_is_not_rerun() -> None:
    first_requests: list[int] = []

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if _prompt(messages).startswith("Write a note"):
            return ModelResponse(parts=[TextPart("noted")])
        if not _cells(messages):
            first_requests.append(1)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "execute_code", {"code": "await submit_output_field('lines', ['x'])"}
                    )
                ]
            )
        raise Throttled("provider throttled")

    source = (
        SUBMIT
        + ">> Summarize as [summary: str] with lines [lines: list[str]].\n"
        + "> codemode: disabled\n[note] << Write a note for <lines>.\n= `(note, summary)`\n"
    )
    engine = JobManagerEngine(max_workers=2, _sleep=lambda _delay: None)

    with pytest.raises(KediExecutionError) as raised:
        _run(source, FunctionModel(respond), engine=engine)
    assert "The call failed after code submitted lines: provider throttled" in str(raised.value)
    assert isinstance(raised.value.original, SubmittedOutputsInterrupted)
    assert first_requests == [1]


def test_a_failure_before_any_field_was_accepted_keeps_its_error() -> None:
    def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ValueError("bad request")

    with pytest.raises(KediExecutionError, match="bad request") as raised:
        _run(ORDER + "= `summary`\n", FunctionModel(respond))
    assert not isinstance(raised.value.original, SubmittedOutputsInterrupted)


def test_a_failure_before_any_field_was_accepted_is_retried() -> None:
    attempts: list[int] = []

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if not _cells(messages):
            attempts.append(1)
            if len(attempts) == 1:
                raise Throttled("provider throttled")
            code = (
                "await submit_output_field('lines', [])\nawait submit_output_field('summary', 's')"
            )
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        return ModelResponse(parts=[TextPart("")])

    engine = JobManagerEngine(max_workers=2, _sleep=lambda _delay: None)
    source = (
        ORDER.replace(SUBMIT, SUBMIT + "> settings:\n    request_retries: 0\n") + "= `summary`\n"
    )

    assert _run(source, FunctionModel(respond), engine=engine) == "s"
    assert attempts == [1, 1]


def test_a_failure_after_acceptance_keeps_a_non_retryable_error() -> None:
    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if not _cells(messages):
            return ModelResponse(
                parts=[
                    ToolCallPart("execute_code", {"code": "await submit_output_field('lines', [])"})
                ]
            )
        raise ValueError("bad request")

    with pytest.raises(KediExecutionError, match="bad request") as raised:
        _run(ORDER + "= `summary`\n", FunctionModel(respond))
    assert not isinstance(raised.value.original, SubmittedOutputsInterrupted)


def test_field_promises_settle_with_the_call() -> None:
    call = _SubmittedCall({"a": int, "b": int}, parallel=True)
    job: Future[Any] = Future()
    views = call.views(job)
    call.start_attempt(None, AgentProfile(), None).submit("a", 1)
    job.set_exception(RuntimeError("boom"))

    assert views["a"].resolve() == 1
    with pytest.raises(RuntimeError, match="boom"):
        views["b"].resolve()

    cancelled = _SubmittedCall({"a": int}, parallel=True)
    job = Future()
    views = cancelled.views(job)
    job.cancel()
    with pytest.raises(Exception):
        views["a"].resolve()
    # A late accept after the call ended changes nothing.
    settled: Future[Any] = Future()
    settled.set_result(1)
    _settle_future(settled, 2)
    assert settled.result() == 1


# ------------------------------------------------------------------ raw invokes and refusals


def test_code_fills_a_typed_raw_invoke() -> None:
    seen: list[Any] = []
    model = _scripted("await submit_output_field('n', 3)\nawait finalize()", seen=seen)

    assert _run(SUBMIT + "[n: int] << Count the orders.\n= `n + 1`\n", model) == 4
    assert _prompt(seen[0][0]) == (
        "Count the orders.\n\nOutput fields. Fill each with `await submit_output_field(name, value)`, "
        "then `await finalize()`:\n- n: int (required)\n"
        "A value held in an artifact is submitted by its ref_id, without reading it: "
        "`await submit_output_field(name, artifact=ref_id)`."
    )


@pytest.mark.parametrize("engine", [None, SequentialEngine()])
def test_a_plain_text_call_is_unchanged(engine: Any) -> None:
    options = {} if engine is None else {"engine": engine}

    assert (
        _run(SUBMIT + "[reply] << Say hi.\n= `reply`\n", _scripted(final="hi"), **options) == "hi"
    )


def test_an_adapter_without_the_capability_is_refused_before_any_request() -> None:
    adapter = PydanticAdapter(_scripted())
    adapter.capabilities = replace(adapter.capabilities, supports_codemode_submit_outputs=False)

    with pytest.raises(
        Exception, match="CodeMode submit_outputs is not supported by adapter 'pydantic'"
    ):
        _run(SUBMIT + "[n: int] << Count.\n= `n`\n", _scripted(), adapter=adapter)


def test_a_stream_capture_is_refused() -> None:
    with pytest.raises(
        Exception, match="A Stream capture cannot run where CodeMode submit_outputs"
    ):
        _run(SUBMIT + "[s: Stream[str]] << Write.\n= `s`\n", _scripted())


def test_a_speech_capture_is_refused() -> None:
    with pytest.raises(Exception, match="A speech or image capture cannot run where CodeMode"):
        _run(
            "> import: media\n" + SUBMIT + "[speech: Audio] << Read this aloud.\n= `speech`\n",
            _scripted(),
        )


def _submitted_request(fields: SubmittedFields) -> Any:
    return RunRequestAssembler().assemble(
        prompt=RawPromptBuilder(content="hi").build(),
        instructions=(),
        conversation=None,
        tool_specs=(),
        output=SubmittedOutput(fields=fields),
        run_id="r",
        turn_sequence=0,
        call_kind="produce",
    )


def test_submit_outputs_needs_codemode_on_the_adapter() -> None:
    adapter = PydanticAdapter(_scripted())

    with agent_run_request_scope(_submitted_request(_fields(x=int))):
        with pytest.raises(ValueError, match="submit_outputs requires CodeMode to be enabled"):
            adapter._run_kwargs({}, tool_specs=())


def test_a_nested_call_does_not_see_the_parent_fields() -> None:
    nested: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = _prompt(messages)
        if prompt.startswith("Look up"):
            nested.append(info.instructions or "")
            return ModelResponse(parts=[TextPart("found")])
        cells = _cells(messages)
        if not cells:
            code = "v = await lookup()\nawait submit_output_field('answer', v)\nawait finalize()"
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        return ModelResponse(parts=[TextPart("")])

    source = (
        "@lookup() -> str:\n    [found] << Look up the value.\n    = `found`\n"
        + "> approval: allow\n> use: lookup\n"
        + "> codemode:\n    submit_outputs: enabled\n    preload_tools: lookup\n"
        + ">> The answer is [answer: str].\n= `answer`\n"
    )

    assert _run(source, FunctionModel(respond)) == "found"
    assert nested and all("submit_output_field" not in text for text in nested)


def test_request_diagnostics_name_submitted_fields() -> None:
    request = _submitted_request(_fields(a=int, b=str))
    diagnostics = request_diagnostics(request)

    assert diagnostics.output_kind == "submitted"
    assert diagnostics.output_field_count == 2
    assert json.loads(json.dumps(dict(request.output.schema))) == {"a": "int", "b": "str"}


# ------------------------------------------------------------------ editor support


def _without_submit_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    from kedi.agent_adapter.meta import AdapterCapabilities
    from kedi.lsp.features import capabilities as lsp_capabilities
    from kedi.lsp.features import capability_state

    capabilities = AdapterCapabilities(supports_codemode=True, supports_structured_output=True)
    monkeypatch.setattr(lsp_capabilities, "adapter_capabilities", lambda _name: capabilities)
    monkeypatch.setattr(capability_state, "adapter_capabilities", lambda _name: capabilities)


def test_the_editor_flags_submit_outputs_on_an_adapter_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kedi.lsp.features import diagnostics

    _without_submit_outputs(monkeypatch)

    found = diagnostics.compute_diagnostics(
        "> adapter: pydantic\n> codemode:\n    submit_outputs: enabled\n", "main.kedi"
    )
    assert [item.code for item in found] == ["K-ADAPTER-CODEMODE"]
    assert "CodeMode submit_outputs" in found[0].message
    assert (
        diagnostics.compute_diagnostics(
            "> adapter: pydantic\n> codemode:\n    submit_outputs: disabled\n", "main.kedi"
        )
        == []
    )


def test_the_editor_flags_submit_outputs_in_a_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    from kedi.lsp.features import diagnostics

    _without_submit_outputs(monkeypatch)
    source = (
        "> profile: coded:\n    > adapter: pydantic\n    > codemode:\n"
        "        submit_outputs: enabled\n> use: coded\n"
    )

    found = diagnostics.compute_diagnostics(source, "main.kedi")
    assert [item.code for item in found].count("K-ADAPTER-CODEMODE") == 2
    assert all("submit_outputs" in item.message for item in found)


def test_the_editor_explains_submit_outputs() -> None:
    from kedi.agent_profile import CODEMODE_SETTING_FIELDS
    from kedi.directive_values import FIELD_RULES

    assert "submit_outputs" in CODEMODE_SETTING_FIELDS
    assert FIELD_RULES["codemode"]["submit_outputs"].completion_values == ("enabled", "disabled")


# ------------------------------------------------------------------ media and history


def test_code_submits_media_by_the_name_its_request_gave_it(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_media_values import png_bytes

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KEDI_WORKSPACE_POLICY", raising=False)
    (tmp_path / "cat.png").write_bytes(png_bytes())
    cells: list[Any] = []
    model = _scripted(
        "photo = await snap()\nprint(photo)\nawait submit_output_field('best', photo)\n"
        "await submit_output_field('label', 'cat')",
        seen=cells,
    )
    source = (
        '> import: media\n@snap() -> Image:\n  = `image("cat.png")`\n\n'
        "> approval: allow\n> use: snap\n"
        + SUBMIT.rstrip("\n")
        + "\n    preload_tools: snap\n"
        + ">> The best photo is [best: Image], showing a [label: str].\n"
        + "= `(type(best).__name__, best.data == image('cat.png').data, label)`\n"
    )
    runtime = compile_program(parse_program(source), adapter=PydanticAdapter(model))
    try:
        assert runtime.run_main() == ("Image", True, "cat")
    finally:
        asyncio.run(runtime.aclose())
    assert "<image snap_result_1>" in str(_cells(cells[-1][0]))


def test_a_name_that_names_no_media_is_rejected() -> None:
    source = (
        "> import: media\n" + SUBMIT + ">> The best photo is [best: Optional[Image]].\n= `best`\n"
    )
    seen: list[Any] = []
    model = _scripted(
        "try:\n    await submit_output_field('best', 'photo_9')\nexcept ValueError as e:\n"
        "    print(e)",
        seen=seen,
    )

    assert _run(source, model) is None
    assert "best rejected:" in json.dumps(_cells(seen[-1][0]))


def test_a_later_turn_reads_a_submit_turn_from_history() -> None:
    seen: list[Any] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        prompt = str(_parts(messages, UserPromptPart)[-1].content)
        if prompt.startswith("And"):
            return ModelResponse(parts=[TextPart("it was 7")])
        if len(_cells(messages)) == 0:
            code = "await submit_output_field('n', 7)\nawait finalize()"
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        return ModelResponse(parts=[TextPart("")])

    source = (
        "> history: enabled\n"
        + SUBMIT
        + "[n: int] << Count the orders.\n[again] << And what was it?\n= `(n, again)`\n"
    )

    assert _run(source, FunctionModel(respond), engine=SequentialEngine()) == (7, "it was 7")
    replayed = json.dumps([str(part) for message in seen[-1] for part in message.parts])
    assert "submit_output_field('n', 7)" in replayed


def test_with_history_a_dependent_turn_follows_the_submit_turn() -> None:
    seen: list[Any] = []
    order: list[str] = []

    async def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        if str(_parts(messages, UserPromptPart)[-1].content).startswith("And"):
            order.append("second request")
            return ModelResponse(parts=[TextPart("it was 7")])
        if not _cells(messages):
            code = "await submit_output_field('n', 7)"
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        await asyncio.sleep(0.2)
        order.append("first call ends")
        return ModelResponse(parts=[])  # an empty reply, as a provider sends it

    source = (
        "> history: enabled\n"
        + SUBMIT
        + "[n: int] << Count the orders.\n[again] << And what was <n>?\n= `(n, again)`\n"
    )

    # The conversation keeps its turns in order: the dependent turn reads the whole first turn.
    assert _run(source, FunctionModel(respond)) == (7, "it was 7")
    assert order == ["first call ends", "second request"]
    assert "submit_output_field('n', 7)" in " ".join(str(p) for m in seen[-1] for p in m.parts)


def test_an_adapter_does_not_take_submit_outputs() -> None:
    with pytest.raises(ValueError, match="submit_outputs is set in a program"):
        PydanticAdapter(_scripted(), codemode={"submit_outputs": True})
