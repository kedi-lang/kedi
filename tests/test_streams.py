"""Streams (#249): ``[answer: Stream[Commentary]] <<`` publishes commentary before its value."""

from __future__ import annotations

import contextlib
import io
import logging
from dataclasses import replace
from threading import Event
from typing import Any, cast

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.agent_adapter.events import (
    AgentMessageEvent,
    AgentMessagePhase,
    AgentRunStateEvent,
    current_agent_event_dispatcher,
    observe_agent_events,
    tap_agent_events,
)
from kedi.engine import SequentialEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.lsp.features import capability_state
from kedi.lsp.features import diagnostics as lsp_diagnostics
from kedi.lsp.python_virtual.document import compute_python_virtual_document
from kedi.realtime.streams import Commentary, KediStream, StreamBuffer, publish_stream
from kedi.run_budget import RunBudgetExceeded
from tests.mock_adapter import MockAdapter

PRELUDE = "@inspect(path: str) -> str:\n  = fine\n> approval: allow\n> use: inspect\n"
COMMENTARY = "Reading the parser first."


class Throttled(Exception):
    status_code = 429


def _tool_returned(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(part, ToolReturnPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


def _agent(final: Any = "The parser drops comments.", *, requests: list[int] | None = None):
    """An agent that says what it does, calls a tool, then answers with ``final``.

    ``final`` is the answer, an exception to raise, or a callable returning either.
    """

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if requests is not None:
            requests.append(len(messages))
        if not _tool_returned(messages):
            return ModelResponse(
                parts=[TextPart(COMMENTARY), ToolCallPart("inspect", {"path": "parser.py"})]
            )
        answer = final() if callable(final) else final
        if isinstance(answer, BaseException):
            raise answer
        return ModelResponse(parts=[TextPart(answer)])

    return PydanticAdapter(FunctionModel(respond))


def _run(source: str, adapter: Any, **options: Any) -> Any:
    return compile_program(parse_program(PRELUDE + source), agent=adapter, **options).run_main()


class _Printed(io.StringIO):
    """Standard output that tells when a line has been printed."""

    def __init__(self, line: str) -> None:
        super().__init__()
        self.line = line
        self.seen = Event()

    def write(self, text: str) -> int:
        written = super().write(text)
        if self.line in self.getvalue():
            self.seen.set()
        return written


def test_show_prints_commentary_while_the_call_runs() -> None:
    printed = _Printed(COMMENTARY)

    def answer_once_shown() -> str:
        # The answer waits for `> show:` to have printed the commentary before it.
        return "Done." if printed.seen.wait(10) else "the commentary was not shown live"

    source = "[answer: Stream[Commentary]] << Inspect the parser.\n> show: `answer`\n= <answer>\n"
    with contextlib.redirect_stdout(printed):
        assert _run(source, _agent(answer_once_shown)) == "Done."
    assert printed.getvalue() == f"{COMMENTARY}\n"


def test_every_reader_sees_every_chunk_and_reads_the_value() -> None:
    source = (
        "[answer: Stream[Commentary]] << Inspect the parser.\n"
        "> show: `answer`\n"
        "> loop [piece]: `answer`:\n"
        "  `print(type(piece).__name__, piece.text)`\n"
        "> loop [piece]: `answer`:\n"
        "  `print(piece)`\n"
        "[shout] = `answer.upper()`\n"
        "= <answer> / <shout>\n"
    )
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        value = _run(source, _agent())
    assert value == "The parser drops comments. / THE PARSER DROPS COMMENTS."
    assert out.getvalue().splitlines() == [COMMENTARY, f"Commentary {COMMENTARY}", COMMENTARY]


def test_sequential_mode_replays_the_chunks_after_the_call() -> None:
    source = "[answer: Stream[Commentary]] << Inspect the parser.\n> show: `answer`\n= <answer>\n"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert _run(source, _agent(), engine=SequentialEngine()) == "The parser drops comments."
    assert out.getvalue() == f"{COMMENTARY}\n"


def test_history_records_the_value() -> None:
    seen: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(seen) == 0 and not _tool_returned(messages):
            return ModelResponse(parts=[TextPart(COMMENTARY), ToolCallPart("inspect", {})])
        texts = [
            part.content
            for message in messages
            if isinstance(message, ModelResponse)
            for part in message.parts
            if isinstance(part, TextPart)
        ]
        seen.append(texts)
        return ModelResponse(parts=[TextPart(f"answer {len(seen)}")])

    source = (
        "@inspect() -> str:\n  = fine\n> approval: allow\n> use: inspect\n> history: enabled\n"
        "[first: Stream[Commentary]] << Inspect the parser.\n[second] << And now?\n"
        "= <first>, <second>\n"
    )
    program = compile_program(parse_program(source), agent=PydanticAdapter(FunctionModel(respond)))
    assert program.run_main() == "answer 1, answer 2"
    assert "answer 1" in seen[-1]


def test_a_failure_after_the_first_chunk_is_not_retried_and_surfaces_after_the_loop() -> None:
    requests: list[int] = []
    source = (
        "[answer: Stream[Commentary]] << Inspect the parser.\n"
        "> loop [piece]: `answer`:\n"
        "  `print('saw', piece)`\n"
        "= <answer>\n"
    )
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(KediExecutionError) as raised:
        _run(source, _agent(Throttled("provider throttled"), requests=requests))
    assert "The stream failed after its first chunk: provider throttled" in str(raised.value)
    assert out.getvalue() == f"saw {COMMENTARY}\n"
    # The first request is never repeated: Kedi did not restart the call.
    assert requests.count(1) == 1


def test_a_failure_before_the_first_chunk_keeps_its_own_error() -> None:
    def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ValueError("bad request")

    source = "[answer: Stream[Commentary]] << Inspect the parser.\n= <answer>\n"
    with pytest.raises(KediExecutionError) as raised:
        _run(source, PydanticAdapter(FunctionModel(refuse)))
    assert "bad request" in str(raised.value)
    assert "after its first chunk" not in str(raised.value)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "[answer: Stream[int]] << Go.\n= <answer>\n",
            "Stream[int] is not a stream",
        ),
        ("[answer: Stream] << Go.\n= <answer>\n", "Stream[...] is not a stream"),
        (
            ">> Answer as [answer: Stream[Commentary]].\n= <answer>\n",
            "Template field 'answer' cannot stream yet",
        ),
        (
            "@ask() -> Stream[Commentary]:\n  = hi\n= <ask()>\n",
            "A procedure cannot return a stream yet",
        ),
    ],
)
def test_streams_outside_a_commentary_capture_are_refused(source: str, message: str) -> None:
    requests: list[int] = []
    with pytest.raises(KediExecutionError, match=message.replace("[", r"\[")):
        _run(source, _agent(requests=requests))
    assert requests == []


def test_an_adapter_without_commentary_is_refused_before_any_request() -> None:
    adapter = MockAdapter(default_model="mock")
    with pytest.raises(KediExecutionError, match="does not stream its commentary"):
        _run("[answer: Stream[Commentary]] << Go.\n= <answer>\n", adapter)


def test_a_failure_kedi_would_not_retry_keeps_its_type_after_the_first_chunk() -> None:
    source = (
        "> budget:\n    request_limit: 1\n"
        "[answer: Stream[Commentary]] << Inspect the parser.\n"
        "> loop [piece]: `answer`:\n"
        "  `print(piece)`\n"
        "= <answer>\n"
    )
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(RunBudgetExceeded):
        _run(source, _agent())
    assert out.getvalue() == f"{COMMENTARY}\n"


def test_a_subagents_commentary_stays_out_of_its_parents_stream() -> None:
    events: list[Any] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools = {tool.name for tool in info.function_tools}
        if _tool_returned(messages):
            return ModelResponse(parts=[TextPart("Done." if "delegate_task" in tools else "Ok.")])
        if "delegate_task" in tools:
            call = ToolCallPart("delegate_task", {"subagent": "child", "task": "Read parser.py."})
            return ModelResponse(parts=[TextPart("Delegating the reading."), call])
        call = ToolCallPart("inspect", {"path": "parser.py"})
        return ModelResponse(parts=[TextPart("The child reads parser.py."), call])

    source = (
        "> profile: child:\n  > instructions: Do the task.\n  > use: inspect\n"
        "> profile: coordinator:\n  > subagent: child\n"
        "> use: coordinator\n"
        "[answer: Stream[Commentary]] << Delegate the reading.\n"
        "> loop [piece]: `answer`:\n"
        "  `print(piece)`\n"
        "= <answer>\n"
    )
    out = io.StringIO()
    with observe_agent_events(events.append), contextlib.redirect_stdout(out):
        assert _run(source, PydanticAdapter(FunctionModel(respond))) == "Done."
    assert out.getvalue() == "Delegating the reading.\n"
    commentary = [e.content for e in events if getattr(e, "phase", None) == "commentary"]
    assert commentary == ["Delegating the reading.", "The child reads parser.py."]


def test_observers_around_the_program_still_see_its_events() -> None:
    events: list[Any] = []
    with observe_agent_events(events.append):
        _run("[answer: Stream[Commentary]] << Go.\n= <answer>\n", _agent())
    assert [(e.phase, e.content) for e in events if isinstance(e, AgentMessageEvent)] == [
        ("commentary", COMMENTARY),
        ("final", "The parser drops comments."),
    ]


def test_a_stream_holds_only_its_own_runs_commentary() -> None:
    buffer = StreamBuffer()

    def event(run_id: str, parent: str | None, phase: str = "", content: str = "") -> Any:
        if not phase:
            return AgentRunStateEvent(run_id, "test", 0, "started", parent_run_id=parent)
        return AgentMessageEvent(
            run_id, f"{run_id}:m", "test", 0, cast(AgentMessagePhase, phase), content, parent
        )

    with publish_stream(buffer, "commentary"):
        dispatcher = current_agent_event_dispatcher()
        assert dispatcher is not None
        for item in (
            event("own", "outer"),
            event("child", "own"),
            event("grandchild", "child"),
            event("own", "outer", "commentary", "mine"),
            event("child", "own", "commentary", "a child's"),
            event("grandchild", "child", "commentary", "a grandchild's"),
            event("own", "outer", "final", "the answer"),
            event("retry", None),
            event("retry", None, "commentary", "a retry's"),
        ):
            dispatcher.publish(item)
    buffer.end()
    assert [chunk.text for chunk in buffer.read()] == ["mine", "a retry's"]


def test_a_failing_tap_is_logged_and_does_not_stop_the_events(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(_event: Any) -> None:
        raise RuntimeError("tap broke")

    events: list[Any] = []
    with observe_agent_events(events.append):
        with tap_agent_events(fail):
            dispatcher = current_agent_event_dispatcher()
            assert dispatcher is not None
            dispatcher.publish(AgentRunStateEvent("run", "test", 0, "started"))
    assert "Kedi agent event tap failed" in caplog.text
    assert [type(e).__name__ for e in events] == ["AgentRunStateEvent"]
    assert caplog.records[0].levelno == logging.ERROR


def test_a_stream_is_a_promise_of_its_value() -> None:
    from concurrent.futures import Future

    future: Future[Any] = Future()
    stream = KediStream(future, "answer", StreamBuffer(), "commentary")
    assert repr(stream) == "<KediStream key='answer' streaming>"
    future.set_result({"answer": "done"})
    assert repr(stream) == "<KediStream key='answer' ended>"
    assert stream.resolve() == "done"
    assert list(stream.chunks()) == []
    assert str(Commentary("note")) == "note"


def test_show_and_loop_still_read_names_that_are_not_streams() -> None:
    source = "> show: `True`\n> loop [n]: `[1, 2]`:\n  `print(n)`\n= done\n"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert _run(source, _agent()) == "done"
    assert out.getvalue().splitlines() == ["True", "1", "2"]


@pytest.mark.parametrize(
    ("source", "codes"),
    [
        # Commentary is what an agent says between tool calls: a direct call has none.
        (
            "> adapter: pydantic\n[a: Stream[Commentary]] << Go.\n> show: `a`\n= <a>\n",
            ["K-AGENT-ONLY"],
        ),
        ("> agent: pydantic\n[a: Stream[Commentary]] << Go.\n> show: `a`\n= <a>\n", []),
        ("> adapter: pydantic\n[a: Stream[str]] << Go.\n= <a>\n", []),
        ("[a: Stream[int]] << Go.\n= <a>\n", ["K-STREAM-CHUNK"]),
        ("[a: Stream] << Go.\n= <a>\n", ["K-STREAM-CHUNK"]),
        ("[a: list[Stream[Commentary]]] << Go.\n= <a>\n", ["K-STREAM-POSITION"]),
        (">> Answer as [a: Stream[Commentary]].\n= <a>\n", ["K-STREAM-POSITION"]),
        ("@f() -> Stream[Commentary]:\n  = x\n= <f()>\n", ["K-STREAM-POSITION"]),
        ("> loop [x]: `[1]`:\n  [a: Stream[Commentary]] << Go.\n= done\n", ["K-AGENT-ONLY"]),
        # A program's own type named Stream is not Kedi's.
        ("~Stream(x: str)\n[a: Stream] << Go.\n= <a>\n", []),
    ],
)
def test_editor_reports_streams_kedi_cannot_run(source: str, codes: list[str]) -> None:
    diagnostics = lsp_diagnostics.compute_diagnostics(source, "stream.kedi")
    assert [diagnostic.code for diagnostic in diagnostics] == codes


def test_editor_reports_an_adapter_without_commentary(monkeypatch: pytest.MonkeyPatch) -> None:
    capabilities = capability_state.adapter_capabilities("acp")
    monkeypatch.setattr(
        capability_state,
        "adapter_capabilities",
        lambda _shortname: replace(capabilities, supports_stream_events=False),
    )
    diagnostics = lsp_diagnostics.compute_diagnostics(
        "> agent: acp\n[a: Stream[Commentary]] << Go.\n= <a>\n", "stream.kedi"
    )
    assert [(d.code, "streamed commentary" in d.message) for d in diagnostics] == [
        ("K-ADAPTER-CAPABILITY", True)
    ]


def test_python_reads_a_streams_value_and_a_loop_its_chunks() -> None:
    source = (
        "[a: Stream[Commentary]] << Go.\n"
        "> loop [piece]: `a`:\n"
        "  `print(piece.text)`\n"
        "[n: int] = `len(a)`\n"
        "= <a>\n"
    )
    document = compute_python_virtual_document(source, "stream.kedi")
    text = document["text"] if isinstance(document, dict) else document.text
    assert "a: str = cast(str, _kedi_placeholder())" in text
    assert "cast(Iterable[__kedi_Commentary], (" in text


# ---------------------------------------------------------------- Stream[str]: raw text (#250)

STORY = ["Once ", "upon ", "a ", "time."]


def _pydantic_story(calls: dict[str, int], *, fail_after: int | None = None) -> PydanticAdapter:
    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        calls["plain"] = calls.get("plain", 0) + 1
        return ModelResponse(parts=[TextPart("Hello.")])

    async def stream(messages: list[ModelMessage], _info: AgentInfo):
        calls["stream"] = calls.get("stream", 0) + 1
        for index, piece in enumerate(STORY):
            if fail_after is not None and index == fail_after:
                raise Throttled("busy")
            yield piece

    return PydanticAdapter(FunctionModel(respond, stream_function=stream))


def _langchain_story(calls: dict[str, int], *, fail_after: int | None = None) -> Any:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

    from kedi.agent_adapter.adapters import LangChainAdapter

    class Story(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "story"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self.bind(**{key: value for key, value in kwargs.items() if key == "stream"})

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any):
            calls["plain"] = calls.get("plain", 0) + 1
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Hello."))])

        async def _astream(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw):
            calls["stream"] = calls.get("stream", 0) + 1
            for index, piece in enumerate(STORY):
                if fail_after is not None and index == fail_after:
                    raise Throttled("busy")
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
                if run_manager is not None:
                    await run_manager.on_llm_new_token(piece, chunk=chunk)
                yield chunk

    return LangChainAdapter(Story())


STORY_SOURCE = (
    "[story: Stream[str]] << Write a short story.\n"
    "> loop [piece]: `story`:\n"
    "    `pieces.append(piece)`\n"
    "[greeting] << Say hello.\n"
    '= `{"story": story, "greeting": greeting}`\n'
)


@pytest.mark.parametrize("kind", ["pydantic", "langchain"])
def test_raw_text_streams_while_other_calls_stay_unstreamed(kind: str) -> None:
    calls: dict[str, int] = {}
    adapter = _pydantic_story(calls) if kind == "pydantic" else _langchain_story(calls)
    pieces: list[str] = []
    result = compile_program(
        parse_program(STORY_SOURCE), agent=adapter, runtime_globals={"pieces": pieces}
    ).run_main()
    assert pieces == STORY
    assert result == {"story": "Once upon a time.", "greeting": "Hello."}
    # Only the Stream[str] call streams its model request.
    assert calls == {"stream": 1, "plain": 1}


@pytest.mark.parametrize("kind", ["pydantic", "langchain"])
def test_raw_text_is_not_retried_after_its_first_chunk(kind: str) -> None:
    calls: dict[str, int] = {}
    adapter = (
        _pydantic_story(calls, fail_after=2)
        if kind == "pydantic"
        else _langchain_story(calls, fail_after=2)
    )
    pieces: list[str] = []
    with pytest.raises(KediExecutionError):
        compile_program(
            parse_program(STORY_SOURCE), agent=adapter, runtime_globals={"pieces": pieces}
        ).run_main()
    # The readers saw two chunks; a retry would have repeated them.
    assert pieces == STORY[:2]
    assert calls["stream"] == 1


SHOWN_STORY = "[story: Stream[str]] << Write a short story.\n> show: `story`\n"


@pytest.mark.parametrize("kind", ["pydantic", "langchain"])
def test_showing_raw_text_continues_one_line_that_ends_with_the_stream(kind: str) -> None:
    adapter = _pydantic_story({}) if kind == "pydantic" else _langchain_story({})
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = _run(SHOWN_STORY + "> show: The end.\n= <story>\n", adapter)
    assert result == "Once upon a time."
    # The pieces print as showing the value would print it.
    assert out.getvalue() == "Once upon a time.\nThe end.\n"


def test_showing_raw_text_ends_its_line_when_the_stream_fails() -> None:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(KediExecutionError):
        _run(SHOWN_STORY + "= <story>\n", _pydantic_story({}, fail_after=2))
    assert out.getvalue() == "Once upon \n"


def test_raw_text_includes_commentary_before_a_tool_and_the_value_is_the_answer() -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo):
        from pydantic_ai.models.function import DeltaToolCall

        if not _tool_returned(messages):
            yield "Reading the parser. "
            yield {0: DeltaToolCall(name="inspect", json_args='{"path": "parser.py"}')}
        else:
            yield "It drops comments."

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise AssertionError("a Stream[str] call streams its requests")

    pieces: list[str] = []
    result = compile_program(
        parse_program(
            PRELUDE + "[answer: Stream[str]] << Inspect the parser.\n"
            "> loop [piece]: `answer`:\n    `pieces.append(piece)`\n= <answer>\n"
        ),
        agent=PydanticAdapter(FunctionModel(respond, stream_function=stream)),
        runtime_globals={"pieces": pieces},
    ).run_main()
    # The answer after the tool call is another message, so it starts on a new line.
    assert pieces == ["Reading the parser. ", "\n", "It drops comments."]
    assert result == "It drops comments."


def test_raw_text_sink_ignores_runs_the_call_does_not_own() -> None:
    from kedi.realtime.streams import DeltaSink

    buffer = StreamBuffer()
    sink = DeltaSink(buffer, {"own"}, "text")
    sink.publish("child", "not mine")
    sink.publish("own", "")
    assert not sink.started
    sink.publish("own", "mine")
    buffer.end()
    assert list(buffer.read()) == ["mine"]


def test_an_adapter_without_raw_text_is_refused_before_any_request() -> None:
    adapter = MockAdapter(default_model="mock")
    with pytest.raises(KediExecutionError, match="does not stream raw text"):
        _run("[answer: Stream[str]] << Go.\n= <answer>\n", adapter)


def test_editor_reports_an_adapter_without_raw_text(monkeypatch: pytest.MonkeyPatch) -> None:
    capabilities = capability_state.adapter_capabilities("pydantic")
    monkeypatch.setattr(
        capability_state,
        "adapter_capabilities",
        lambda _shortname: replace(capabilities, supports_text_deltas=False),
    )
    diagnostics = lsp_diagnostics.compute_diagnostics(
        "> adapter: pydantic\n[a: Stream[str]] << Go.\n= <a>\n", "stream.kedi"
    )
    assert [(d.code, "streamed raw text" in d.message) for d in diagnostics] == [
        ("K-ADAPTER-CAPABILITY", True)
    ]


def test_python_reads_raw_text_chunks_as_str() -> None:
    source = "[a: Stream[str]] << Go.\n> loop [piece]: `a`:\n  `print(piece.upper())`\n= <a>\n"
    document = compute_python_virtual_document(source, "stream.kedi")
    text = document["text"] if isinstance(document, dict) else document.text
    assert "a: str = cast(str, _kedi_placeholder())" in text
    assert "cast(Iterable[str], (" in text


def test_a_runs_message_deltas_reach_its_raw_text_stream_from_any_thread() -> None:
    # Codex and ACP report visible text through append_delta, Codex on its reader thread.
    import threading

    from kedi.agent_adapter.events import agent_event_run

    buffer = StreamBuffer()
    with publish_stream(buffer, "text"), agent_event_run("test") as resolver:
        assert resolver is not None and resolver.streams_text
        resolver.append_delta("m1", "Once ")
        worker = threading.Thread(target=resolver.append_delta, args=("m1", "upon "))
        worker.start()
        worker.join()
        resolver.stream_text("a time.")
    buffer.end()
    assert list(buffer.read()) == ["Once ", "upon ", "a time."]

    with agent_event_run("test") as resolver:
        # Outside a Stream[str] call nothing is published.
        assert resolver is None or not resolver.streams_text


def test_claude_streams_only_its_own_visible_text_and_only_for_raw_text_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import claude_agent_sdk

    from kedi.agent_adapter.adapters.claude.adapter import ClaudeAdapter

    partial: list[bool] = []

    def event(delta: dict[str, Any], parent: str | None = None) -> Any:
        return claude_agent_sdk.StreamEvent(
            uuid="u",
            session_id="s",
            event={"type": "content_block_delta", "index": 0, "delta": delta},
            parent_tool_use_id=parent,
        )

    async def fake_query(*, prompt: str, options: Any) -> Any:
        partial.append(options.include_partial_messages)
        if options.include_partial_messages:
            yield event({"type": "thinking_delta", "thinking": "hidden"})
            yield event({"type": "input_json_delta", "partial_json": '{"q": 1}'})
            yield event({"type": "text_delta", "text": "a subagent's"}, parent="toolu_1")
            for piece in STORY:
                yield event({"type": "text_delta", "text": piece})
        text = "".join(STORY) if options.include_partial_messages else "Hello."
        yield SimpleNamespace(is_error=False, result=text, session_id="s", structured_output=None)

    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    pieces: list[str] = []
    runtime = compile_program(
        parse_program(STORY_SOURCE),
        agent=ClaudeAdapter(),
        runtime_globals={"pieces": pieces},
    )
    result = runtime.run_main()
    assert pieces == STORY
    assert result == {"story": "Once upon a time.", "greeting": "Hello."}
    # Only the Stream[str] call asks the SDK for partial messages.
    assert sorted(partial) == [False, True]
