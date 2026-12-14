"""Structured streams: ``[report: Stream[Report]] <<`` streams each field as it finishes (#250)."""

from __future__ import annotations

import contextlib
import io
import itertools
from dataclasses import dataclass, replace
from typing import Any

import pytest
from pydantic import BaseModel, Field
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from typing_extensions import NotRequired, TypedDict  # Pydantic needs these before 3.12.

from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.lsp.features import capability_state
from kedi.lsp.features import diagnostics as lsp_diagnostics
from kedi.lsp.python_virtual.document import compute_python_virtual_document
from kedi.realtime.streams import FieldNotStreamed, StreamSnapshot, _ClosedFields, output_fields

REPORT = "~Report(title, count: int, tags: list[str])\n"
PIECES = ['{"title": "Par', 'ser", "co', 'unt": 1', '2, "tags": ["a"', ', "b"]}']
LOOPED = (
    REPORT + "[report: Stream[Report]] << Analyze the parser.\n"
    "> loop [snap]: `report`:\n"
    "    `seen.append((snap.ready_fields(), str(snap)))`\n"
    "= `report`\n"
)


class Throttled(Exception):
    status_code = 429


def _has_tool_return(messages: list[ModelMessage]) -> bool:
    return any(
        getattr(part, "part_kind", None) == "tool-return"
        for message in messages
        for part in getattr(message, "parts", [])
    )


def _streamed(*outputs: list[str], calls: dict[str, int] | None = None, fail_after: int = -1):
    """A model whose output calls stream these JSON pieces, one output call per attempt."""

    counts = calls if calls is not None else {}

    async def stream(messages: list[ModelMessage], info: AgentInfo):
        attempt = counts.get("stream", 0)
        counts["stream"] = attempt + 1
        name = info.output_tools[0].name
        for index, piece in enumerate(outputs[min(attempt, len(outputs) - 1)]):
            if index == fail_after:
                raise Throttled("busy")
            yield {0: DeltaToolCall(name=name if index == 0 else None, json_args=piece)}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("A Stream[Report] call streams its requests")

    return PydanticAdapter(FunctionModel(respond, stream_function=stream))


def _run(source: str, adapter: Any, *, direct: bool = False, **globals_: Any) -> Any:
    """Run ``source`` in agent mode (``> agent:``), or in direct mode (``> adapter:``)."""

    mode = {"adapter" if direct else "agent": adapter}
    return compile_program(parse_program(source), runtime_globals=globals_, **mode).run_main()


# ---------------------------------------------------------------- the scanner


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"title": "A \\"b\\" {c}", "count": 12}', [("title", 'A "b" {c}'), ("count", 12)]),
        ('{"a": [1, {"b": "]"}], "n": 12', [("a", [1, {"b": "]"}])]),
        (' {"k": "x", "k": "y"}', [("k", "x"), ("k", "y")]),
        ('{"bad": tru, "ok": null}', [("ok", None)]),
        ('{"u": "\\u00e7\\\\", "f": -1.5e3}', [("u", "ç\\"), ("f", -1500.0)]),
        ("{}", []),
        ("[1, 2]", []),
        # A trailing value has not closed: the number may go on, and so may the object.
        ('{"n": 12', []),
        ('{"s": "abc"', []),
        # Not JSON objects: nothing closes.
        ("{1: 2}", []),
        ('{"a" 1}', []),
    ],
)
def test_a_field_closes_wherever_the_text_is_cut(text: str, expected: list[Any]) -> None:
    assert _ClosedFields().feed(text) == expected
    for a, b in itertools.combinations(range(len(text) + 1), 2):
        scanner = _ClosedFields()
        assert scanner.feed(text[:a]) + scanner.feed(text[a:b]) + scanner.feed(text[b:]) == expected
    scanner = _ClosedFields()
    assert [field for char in text for field in scanner.feed(char)] == expected


# ---------------------------------------------------------------- the snapshot


def test_a_snapshot_reads_finished_fields_and_refuses_the_rest() -> None:
    snap = StreamSnapshot("Report", ("title", "count"), {"title": "Parser"}, ("title",))
    assert snap.title == "Parser"
    with pytest.raises(FieldNotStreamed, match="Report.count has not finished streaming yet"):
        _ = snap.count
    with pytest.raises(AttributeError, match="Report has no field 'nope'"):
        _ = snap.nope
    assert not isinstance(FieldNotStreamed("x"), AttributeError)
    assert snap.is_ready("title") and not snap.is_ready("count")
    with pytest.raises(AttributeError):
        snap.is_ready("nope")
    assert snap.ready_fields() == ("title",)
    assert str(snap) == "title: Parser"
    assert repr(snap) == "StreamSnapshot(Report: title='Parser')"


def test_types_with_fields_stream_and_others_do_not() -> None:
    class Model(BaseModel):
        name: str = Field(max_length=3, alias="label")

    @dataclass
    class Point:
        x: int

    class Row(TypedDict):
        id: int

    assert set(output_fields(Model)) == {"label"}
    assert output_fields(Model)["label"][0] == "name"
    with pytest.raises(ValueError):
        output_fields(Model)["label"][1].validate_python("long")
    assert set(output_fields(Point)) == {"x"}
    assert set(output_fields(Row)) == {"id"}
    assert output_fields(int) == {} and output_fields(list[str]) == {}


def test_a_field_sink_reads_only_the_current_output_and_known_fields() -> None:
    from kedi.realtime.streams import FieldSink, StreamBuffer

    @dataclass
    class Point:
        x: int
        y: int

    buffer = StreamBuffer()
    sink = FieldSink(buffer, set(), Point)
    sink.feed_output('{"x": 1, ')  # No output call has started.
    sink.begin_output()
    sink.feed_output("")
    sink.feed_output('{"extra": 0, "x": "one", "y": 2, ')
    # A dataclass's correction keeps the streamed field: x did not validate, so it is free.
    assert sink.settle(Point(x=1, y=5)) == Point(x=1, y=2)
    buffer.end()
    assert [snap.ready_fields() for snap in buffer.read()] == [("y",), ("y", "x")]


def test_a_typed_dict_settles_its_streamed_fields_and_keeps_missing_ones_missing() -> None:
    from kedi.realtime.streams import FieldSink, StreamBuffer

    buffer = StreamBuffer()
    sink = FieldSink(buffer, set(), Row)
    sink.begin_output()
    sink.feed_output('{"id": 7, ')
    assert sink.settle({"id": 8}) == {"id": 7}
    buffer.end()
    [snap] = list(buffer.read())
    assert snap.id == 7 and not snap.is_ready("note")


def test_the_output_call_is_the_one_final_result_names() -> None:
    """Arguments of another tool call stay out; arguments that arrive as an object wait for
    the end of the call."""

    import asyncio

    from pydantic_ai.messages import (
        FinalResultEvent,
        NativeToolCallPart,
        PartDeltaEvent,
        PartStartEvent,
        ToolCallPartDelta,
    )

    from kedi.agent_adapter.adapters.pydantic.capabilities import _KediOutputFieldCapability
    from kedi.realtime.streams import FieldSink, StreamBuffer

    class Resolver:
        run_id = "run"

    buffer = StreamBuffer()
    sink = FieldSink(buffer, set(), REPORT_MODEL)
    capability = _KediOutputFieldCapability(Resolver(), sink)  # type: ignore[arg-type]
    events = [
        # A provider's own tool call (web search, say) streams deltas the output never reads.
        PartStartEvent(index=2, part=NativeToolCallPart("web_search", "{", tool_call_id="w")),
        PartDeltaEvent(index=2, delta=ToolCallPartDelta(args_delta='"q": 1}', tool_call_id="w")),
        PartStartEvent(index=0, part=ToolCallPart("inspect", '{"path"', tool_call_id="a")),
        PartStartEvent(index=1, part=ToolCallPart("final_result", '{"title"', tool_call_id="b")),
        PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta=': "x"}', tool_call_id="a")),
        FinalResultEvent(tool_name="final_result", tool_call_id="b"),
        PartDeltaEvent(index=1, delta=ToolCallPartDelta(args_delta=': "T", ', tool_call_id="b")),
        PartDeltaEvent(index=1, delta=ToolCallPartDelta(args_delta={"count": 1})),
    ]

    async def feed() -> None:
        for event in events:
            await capability.on_event(None, event=event)  # type: ignore[arg-type]

    asyncio.run(feed())
    buffer.end()
    assert [snap.ready_fields() for snap in buffer.read()] == [("title",)]


class Row(TypedDict):
    id: int
    note: NotRequired[str]


class REPORT_MODEL(BaseModel):  # noqa: N801 - the Report of these tests, as Python.
    title: str
    count: int = 0


# ---------------------------------------------------------------- streaming a typed call


@pytest.mark.parametrize("direct", [False, True], ids=["agent", "direct"])
def test_each_field_streams_as_it_finishes_and_the_value_is_the_report(direct: bool) -> None:
    seen: list[Any] = []
    report = _run(LOOPED, _streamed(PIECES), direct=direct, seen=seen)
    assert (report.title, report.count, report.tags) == ("Parser", 12, ["a", "b"])
    assert seen == [
        (("title",), "title: Parser"),
        (("title", "count"), "count: 12"),
        (("title", "count", "tags"), "tags: ['a', 'b']"),
    ]


def test_show_prints_each_field_once_as_it_finishes() -> None:
    out = io.StringIO()
    source = REPORT + "[report: Stream[Report]] << Go.\n> show: `report`\n= `report.count`\n"
    with contextlib.redirect_stdout(out):
        assert _run(source, _streamed(PIECES)) == 12
    assert out.getvalue() == "title: Parser\ncount: 12\ntags: ['a', 'b']\n"


def test_the_last_snapshot_holds_every_field_even_one_the_model_left_to_its_default() -> None:
    seen: list[Any] = []
    source = (
        "~Report(title, note: `str | None` = `None`)\n"
        "[report: Stream[Report]] << Go.\n"
        "> loop [snap]: `report`:\n"
        "    `seen.append(snap.ready_fields())`\n"
        "= `report`\n"
    )
    report = _run(source, _streamed(['{"title": "T"}']), seen=seen)
    assert report.title == "T" and report.note is None
    assert seen == [("title",), ("title", "note")]


def test_a_streamed_report_matches_the_unstreamed_call() -> None:
    """The same model gives the same value and requests, with a tool call first."""

    def model(calls: dict[str, int]) -> PydanticAdapter:
        args = '{"title": "Parser", "count": 12, "tags": []}'

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls["requests"] = calls.get("requests", 0) + 1
            if not _has_tool_return(messages):
                return ModelResponse(parts=[ToolCallPart("inspect", {"path": "parser.py"})])
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

        async def stream(messages: list[ModelMessage], info: AgentInfo):
            calls["requests"] = calls.get("requests", 0) + 1
            if not _has_tool_return(messages):
                yield {0: DeltaToolCall(name="inspect", json_args='{"path": ')}
                yield {0: DeltaToolCall(json_args='"parser.py"}')}
                return
            name = info.output_tools[0].name
            yield {0: DeltaToolCall(name=name, json_args=args[:20])}
            yield {0: DeltaToolCall(json_args=args[20:])}

        return PydanticAdapter(FunctionModel(respond, stream_function=stream))

    prelude = "@inspect(path: str) -> str:\n    = It drops comments.\n> use: inspect\n" + REPORT
    results = {}
    for kind in ("Report", "Stream[Report]"):
        calls: dict[str, int] = {}
        runtime = compile_program(
            parse_program(prelude + f"[r: {kind}] << Analyze.\n= `r`\n"), agent=model(calls)
        )
        value = runtime.run_main()
        results[kind] = (value.model_dump(), calls["requests"])
    assert (
        results["Report"]
        == results["Stream[Report]"]
        == (
            {"title": "Parser", "count": 12, "tags": []},
            2,
        )
    )


@pytest.mark.parametrize("direct", [False, True], ids=["agent", "direct"])
def test_an_output_correction_never_changes_a_field_that_streamed(direct: bool) -> None:
    """The first output's count is invalid; the correction's title differs from the one that
    streamed. The value keeps the streamed title and takes the corrected count."""

    calls: dict[str, int] = {}
    first = ['{"title": "First", ', '"count": "many", "tags": []}']
    second = ['{"title": "Second", "count": 3, ', '"tags": []}']
    seen: list[Any] = []
    # Direct mode corrects an answer only when `> retries:` asks for it.
    source = ("> retries: 1\n" if direct else "") + LOOPED
    report = _run(source, _streamed(first, second, calls=calls), direct=direct, seen=seen)
    assert calls["stream"] == 2
    assert (report.title, report.count) == ("First", 3)
    assert seen[0] == (("title",), "title: First")
    assert seen[-1][0] == ("title", "tags", "count")
    assert "title: Second" not in [text for _, text in seen]


@pytest.mark.parametrize("direct", [False, True], ids=["agent", "direct"])
def test_a_request_is_not_retried_after_a_field_has_streamed(direct: bool) -> None:
    calls: dict[str, int] = {}
    seen: list[Any] = []
    with pytest.raises(KediExecutionError) as raised:
        _run(LOOPED, _streamed(PIECES, calls=calls, fail_after=2), direct=direct, seen=seen)
    assert "The stream failed after its first chunk: busy" in str(raised.value)
    assert calls["stream"] == 1
    assert seen == [(("title",), "title: Parser")]


def test_a_prompted_model_streams_its_fields_from_its_text_in_direct_mode() -> None:
    from pydantic_ai.profiles import ModelProfile

    async def stream(messages: list[ModelMessage], info: AgentInfo):
        yield {9: DeltaToolCall(name="not_the_output", json_args="{}")}
        for piece in PIECES:
            yield piece

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("streams")

    model = FunctionModel(
        respond,
        stream_function=stream,
        profile=ModelProfile(default_structured_output_mode="prompted"),
    )
    seen: list[Any] = []
    report = _run(LOOPED, PydanticAdapter(model), direct=True, seen=seen)
    assert report.count == 12
    assert [fields for fields, _ in seen] == [
        ("title",),
        ("title", "count"),
        ("title", "count", "tags"),
    ]


def test_text_after_the_output_call_is_not_read_as_its_fields_in_direct_mode() -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo):
        name = info.output_tools[0].name
        yield {0: DeltaToolCall(name=name, json_args='{"title": "T", "count": 1, ')}
        yield {0: DeltaToolCall(json_args='"tags": []}')}
        yield '{"title": "not the output"}'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("streams")

    seen: list[Any] = []
    adapter = PydanticAdapter(FunctionModel(respond, stream_function=stream))
    report = _run(LOOPED, adapter, direct=True, seen=seen)
    assert report.title == "T"
    # Two fields that close in one piece arrive in one snapshot.
    assert [text for _, text in seen] == ["title: T\ncount: 1", "tags: []"]


def test_a_failure_before_any_field_keeps_its_own_error() -> None:
    seen: list[Any] = []
    with pytest.raises(KediExecutionError) as raised:
        _run(LOOPED, _streamed(['{"tit', 'le": "Par'], fail_after=1), seen=seen)
    assert "busy" in str(raised.value)
    assert "after its first chunk" not in str(raised.value)
    assert seen == []


def test_an_adapter_without_partial_outputs_is_refused_before_any_request() -> None:
    from tests.mock_adapter import MockAdapter

    with pytest.raises(KediExecutionError, match="does not stream the fields of a typed output"):
        _run(REPORT + "[r: Stream[Report]] << Go.\n= `r`\n", MockAdapter(default_model="mock"))


# ---------------------------------------------------------------- the editor


@pytest.mark.parametrize(
    ("source", "codes"),
    [
        (REPORT + "> adapter: pydantic\n[a: Stream[Report]] << Go.\n= `a`\n", []),
        ("[a: Stream[int]] << Go.\n= <a>\n", ["K-STREAM-CHUNK"]),
        ("[a: Stream[list[str]]] << Go.\n= <a>\n", ["K-STREAM-CHUNK"]),
        (REPORT + ">> Answer as [a: Stream[Report]].\n= `a`\n", ["K-STREAM-POSITION"]),
    ],
)
def test_editor_reports_structured_streams_kedi_cannot_run(source: str, codes: list[str]) -> None:
    diagnostics = lsp_diagnostics.compute_diagnostics(source, "stream.kedi")
    assert [diagnostic.code for diagnostic in diagnostics] == codes


def test_editor_reports_an_adapter_without_partial_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    capabilities = capability_state.adapter_capabilities("pydantic")
    monkeypatch.setattr(
        capability_state,
        "adapter_capabilities",
        lambda _shortname: replace(capabilities, supports_partial_outputs=False),
    )
    diagnostics = lsp_diagnostics.compute_diagnostics(
        REPORT + "> adapter: pydantic\n[a: Stream[Report]] << Go.\n= `a`\n", "stream.kedi"
    )
    assert [(d.code, "streamed output fields" in d.message) for d in diagnostics] == [
        ("K-ADAPTER-CAPABILITY", True)
    ]


def test_python_reads_the_report_and_a_loop_its_snapshots() -> None:
    document = compute_python_virtual_document(LOOPED, "stream.kedi")
    text = document["text"] if isinstance(document, dict) else document.text
    assert "report: Report = cast(Report, _kedi_placeholder())" in text
    assert "cast(Iterable[__kedi_StreamSnapshot], (" in text
