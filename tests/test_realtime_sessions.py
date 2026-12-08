"""Realtime sessions: ``> session`` with a realtime model, on Pydantic AI (#248).

The realtime model is faked at the codec layer, so Pydantic AI's own ``RealtimeSession`` runs:
its tool loop, turn ends and history are real.
"""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, RealtimeSessionErrorEvent, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.realtime import RealtimeError, RealtimeModel
from pydantic_ai.realtime.codec import (
    AudioDelta,
    CancelResponse,
    OutputTranscript,
    RealtimeConnection,
    ResponseDone,
    SessionUsage,
    ToolCall,
    ToolResult,
)
from pydantic_ai.realtime.lifecycle import InferredLifecycle
from pydantic_ai.usage import RequestUsage

from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.engine import SequentialEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program

SILENCE = b"\0\0" * 240


class FakeConnection(RealtimeConnection):
    """Speaks "Hello there." to a text turn; "weather" asks for the weather tool and speaks its
    result; "slow" speaks one word and waits to be cut off."""

    def __init__(self, model: FakeRealtimeModel) -> None:
        self.lifecycle = InferredLifecycle(transcribes=False)
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.model = model

    async def send(self, content: Any) -> Any:
        self.model.sent.append(content)
        with self.lifecycle.sending(content):
            if isinstance(content, str):
                if "weather" in content:
                    self.queue.put_nowait(
                        ToolCall("call-1", tool_name="weather", args='{"city": "Paris"}')
                    )
                elif "write" in content:
                    self.queue.put_nowait(
                        OutputTranscript("Written.", is_final=True, output_text=True)
                    )
                    self.queue.put_nowait(ResponseDone())
                elif "oops" in content:
                    self.queue.put_nowait(RealtimeSessionErrorEvent("the provider hiccuped"))
                elif "pause" in content:
                    pass
                elif "slow" in content:
                    self.queue.put_nowait(OutputTranscript("Well "))
                    self.queue.put_nowait(AudioDelta(SILENCE))
                else:
                    self.queue.put_nowait(OutputTranscript("Hello "))
                    self.queue.put_nowait(AudioDelta(SILENCE))
                    self.queue.put_nowait(OutputTranscript("there.", is_final=True))
                    self.queue.put_nowait(
                        SessionUsage(RequestUsage(input_tokens=5, output_tokens=7))
                    )
                    self.queue.put_nowait(ResponseDone())
            elif isinstance(content, ToolResult):
                self.queue.put_nowait(OutputTranscript(f"It is {content.output}.", is_final=True))
                self.queue.put_nowait(ResponseDone())
            elif isinstance(content, CancelResponse):
                # Words already on their way when the reply is cut off.
                self.queue.put_nowait(OutputTranscript("um"))
                self.queue.put_nowait(ResponseDone(interrupted=True))
        return self.lifecycle.take_pending()

    async def _codec(self) -> Any:
        while (event := await self.queue.get()) is not None:
            yield event

    def frames(self) -> Any:
        return self.lifecycle.frames(self._codec())


class FakeRealtimeModel(RealtimeModel):
    def __init__(self) -> None:
        super().__init__(profile={"supports_interruption": True, "responses_are_requests": True})
        self.sent: list[Any] = []
        self.tools: list[str] = []
        self.instructions: list[str] = []
        self.loops: list[asyncio.AbstractEventLoop] = []
        self.refuse = False
        self.settings: Any = None

    @property
    def model_name(self) -> str:
        return "fake-realtime"

    @property
    def system(self) -> str:
        return "fake"

    @asynccontextmanager
    async def connect(self, *, messages: Any, model_settings: Any, model_request_parameters: Any):
        if self.refuse:
            raise RealtimeError("fake", "the provider refused the connection")
        self.settings = model_settings
        self.loops.append(asyncio.get_running_loop())
        self.tools = [tool.name for tool in model_request_parameters.function_tools]
        self.instructions = [
            str(getattr(message, "instructions", "")) for message in messages if message
        ]
        connection = FakeConnection(self)
        try:
            yield connection
        finally:
            connection.queue.put_nowait(None)


@pytest.fixture
def voice(monkeypatch: pytest.MonkeyPatch) -> FakeRealtimeModel:
    import pydantic_ai.realtime as realtime

    model = FakeRealtimeModel()
    monkeypatch.setattr(realtime, "infer_realtime_model", lambda name, **_: model)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    return model


class TextModel:
    """The program's other calls: records the loop each request runs on."""

    def __init__(self) -> None:
        self.loops: list[asyncio.AbstractEventLoop] = []

    async def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.loops.append(asyncio.get_running_loop())
        return ModelResponse(parts=[TextPart("noted")])


VOICE = "> profile: voice:\n  > model: openai/gpt-realtime\n  > instructions: Be brief.\n"


def _run(
    source: str, *, seen: list[str] | None = None, text: TextModel | None = None, **options: Any
) -> Any:
    model = text or TextModel()
    return compile_program(
        parse_program(VOICE + source),
        agent=PydanticAdapter(FunctionModel(model.respond)),
        runtime_globals={"seen": seen if seen is not None else []},
        **options,
    ).run_main()


ONE_TURN = """> session [call]: voice:
  >> Hi
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""


@pytest.mark.parametrize("sequential", [False, True], ids=["parallel", "sequential"])
def test_a_realtime_session_speaks_its_turn(voice: FakeRealtimeModel, sequential: bool) -> None:
    seen: list[str] = []
    options = {"engine": SequentialEngine()} if sequential else {}
    result = _run(ONE_TURN, seen=seen, **options)
    assert seen == [
        "speech: Hello ",
        "speech: AudioChunk(480 bytes, pcm16, 24000 Hz)",
        "speech: there.",
        "text: Hello there.",
        "turn_complete",
    ]
    assert result == [("user", "Hi"), ("model", "Hello there.")]
    assert voice.sent == ["Hi"]
    assert "Be brief." in " ".join(voice.instructions)


WEATHER = """@weather(city: str) -> str:
  > tool:
      risk: read_only
  `calls.append(city)`
  = sunny
> profile: forecaster:
  > model: openai/gpt-realtime
  > use: weather
> session [call]: forecaster:
  >> What is the weather?
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `result.text`
"""


def test_the_model_calls_the_profiles_tools_during_the_session(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    calls: list[str] = []
    program = compile_program(
        parse_program(WEATHER),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": seen, "calls": calls},
    )
    assert program.run_main() == "It is sunny."
    assert "weather" in voice.tools
    assert calls == ["Paris"]
    assert seen == [
        "tool_call: weather",
        "speech: It is sunny.",
        "text: It is sunny.",
        "turn_complete",
    ]


def test_a_denied_tool_does_not_run_in_a_session(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    calls: list[str] = []
    source = WEATHER.replace("risk: read_only", "risk: mutating").replace(
        "  > use: weather\n", "  > use: weather\n  > approval: deny\n"
    )
    program = compile_program(
        parse_program(source),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": seen, "calls": calls},
    )
    answer = program.run_main()
    assert calls == []
    assert answer.startswith("It is ") and "sunny" not in answer


def test_interrupt_cuts_the_spoken_reply_short(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    source = """> session [call]: voice:
  >> Go slow
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.audio is not None and len(seen) == 2`:
    > interrupt: call:
      >> Hi
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""
    result = _run(source, seen=seen)
    assert seen == [
        "speech: Well ",
        "speech: AudioChunk(480 bytes, pcm16, 24000 Hz)",
        "interrupted",
        "speech: Hello ",
        "speech: AudioChunk(480 bytes, pcm16, 24000 Hz)",
        "speech: there.",
        "text: Hello there.",
        "turn_complete",
    ]
    # What the model said before it was cut off stays in the transcript.
    assert result == [
        ("user", "Go slow"),
        ("model", "Well "),
        ("user", "Hi"),
        ("model", "Hello there."),
    ]
    assert [type(item).__name__ for item in voice.sent] == ["str", "CancelResponse", "str"]


def test_close_cuts_a_spoken_reply_short(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    source = """> session [call]: voice:
  >> Go slow
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.audio is not None`:
    > close: call
> close [result]: call
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""
    assert _run(source, seen=seen) == [("user", "Go slow"), ("model", "Well ")]
    assert seen == [
        "speech: Well ",
        "speech: AudioChunk(480 bytes, pcm16, 24000 Hz)",
        "interrupted",
    ]


def test_a_session_and_the_programs_calls_share_the_invocations_loop(
    voice: FakeRealtimeModel,
) -> None:
    text = TextModel()
    source = """> session [call]: voice:
  >> Hi
> loop [event]: `call`:
  > if: `event.kind == "text"`:
    [note] << Note <`event.text`>.
  > if: `event.kind == "turn_complete"`:
    > close: call
= done
"""
    assert _run(source, text=text) == "done"
    assert len(text.loops) == 1 and voice.loops == text.loops
    # The loop closes with the invocation.
    assert voice.loops[0].is_closed()


def test_each_reply_is_a_request_for_the_run_budget(voice: FakeRealtimeModel) -> None:
    source = """> budget:
    request_limit: 1
> session [call]: voice:
  >> Hi
> loop [event]: `call`:
  > if: `event.kind == "turn_complete"`:
    > send: call:
      >> Again
> close: call
= done
"""
    with pytest.raises(KediExecutionError, match="request"):
        _run(source)
    assert voice.sent == ["Hi"]


def test_a_realtime_model_needs_an_adapter_with_sessions() -> None:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    from kedi.agent_adapter.adapters import LangChainAdapter

    program = compile_program(
        parse_program(VOICE + ONE_TURN),
        agent=LangChainAdapter(FakeMessagesListChatModel(responses=[AIMessage("unused")])),
        runtime_globals={"seen": []},
    )
    with pytest.raises(KediExecutionError, match="cannot hold a realtime session"):
        program.run_main()


@pytest.mark.parametrize("opening", ["Go slow", "Hi"], ids=["speaking", "idle"])
def test_an_interrupted_program_ends_its_realtime_session(
    voice: FakeRealtimeModel, opening: str
) -> None:
    from kedi.agent_adapter.cancellation import RunCancellation, use_run_cancellation

    seen: list[str] = []
    source = f"> session [call]: voice:\n  >> {opening}\n"
    source += "> loop [event]: `call`:\n  `seen.append(event.kind)`\n> close: call\n= done\n"
    cancellation = RunCancellation()
    outcome: dict[str, BaseException] = {}

    def run() -> None:
        with use_run_cancellation(cancellation):
            try:
                _run(source, seen=seen)
            except BaseException as exc:  # noqa: BLE001 - the test inspects it.
                outcome["error"] = exc

    worker = threading.Thread(target=run)
    worker.start()
    pause = threading.Event()
    for _ in range(200):
        if "speech" in seen and (opening == "Go slow" or "turn_complete" in seen):
            break
        pause.wait(0.05)
    pause.wait(0.2)
    cancellation.cancel()
    worker.join(10)
    assert not worker.is_alive()
    assert "interrupted" in str(outcome["error"])


def test_a_session_reports_text_errors_and_its_voice(voice: FakeRealtimeModel) -> None:
    """A model that writes its reply gives text; a provider error is an event and the session
    goes on; the profile's voice reaches the model."""

    seen: list[str] = []
    source = """> profile: writer:
  > model: openai/gpt-realtime
  > settings:
      voice: marin
> session [call]: writer:
  >> oops
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "error"`:
    > send: call:
      >> write it down
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `result.text`
"""
    assert _run(source, seen=seen) == "Written."
    assert seen == ["error: the provider hiccuped", "text: Written.", "turn_complete"]
    assert voice.settings == {"openai_voice": "marin"}


def test_interrupt_before_the_model_speaks(voice: FakeRealtimeModel) -> None:
    source = """> session [call]: voice:
  >> pause
> interrupt: call:
  >> Hi
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""
    seen: list[str] = []
    assert _run(source, seen=seen) == [("user", "pause"), ("user", "Hi"), ("model", "Hello there.")]
    assert seen[0] == "interrupted" and seen[-2:] == ["text: Hello there.", "turn_complete"]


def test_a_refused_connection_fails_the_session_statement(voice: FakeRealtimeModel) -> None:
    voice.refuse = True
    with pytest.raises(KediExecutionError, match="refused the connection"):
        _run(ONE_TURN)


def test_a_realtime_session_runs_in_an_interactive_fragment(voice: FakeRealtimeModel) -> None:
    import contextlib
    import io

    import kedi

    session = kedi.interactive(agent=PydanticAdapter(FunctionModel(TextModel().respond)))
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            session.execute(
                VOICE
                + "> session [call]: voice:\n  >> Hi\n"
                + '> loop [event]: `call`:\n  > if: `event.kind == "text"`:\n'
                + "    > show: <`event.text`>\n    > close: call\n"
            )
    finally:
        session.close()
    assert out.getvalue() == "Hello there.\n"


@pytest.mark.parametrize(
    ("adapter", "message"),
    [("pydantic", None), ("langchain", "does not support realtime sessions")],
)
def test_the_editor_checks_a_realtime_sessions_adapter(adapter: str, message: str | None) -> None:
    from kedi.lsp.features import diagnostics as lsp_diagnostics

    source = f"> profile: voice:\n  > adapter: {adapter}\n  > model: openai/gpt-realtime\n"
    source += "> session [call]: voice:\n  >> Hi\n> close: call\n= done\n"
    found = [d.message for d in lsp_diagnostics.compute_diagnostics(source, "voice.kedi")]
    if message is None:
        assert found == []
    else:
        assert len(found) == 1 and message in found[0]


def test_a_sessions_hooks_see_each_turn_and_tool_call(voice: FakeRealtimeModel) -> None:
    from kedi import UserPromptSubmitDecision

    hooks: list[tuple[str, str]] = []
    adapter = PydanticAdapter(FunctionModel(TextModel().respond))
    adapter.on("pre_tool_use")(lambda event: hooks.append(("pre", event.tool_name)))
    adapter.on("post_tool_use")(lambda event: hooks.append(("post", str(event.result))))

    @adapter.on("user_prompt_submit")
    def ask_plainly(event: Any) -> Any:
        hooks.append(("prompt", event.content))
        return UserPromptSubmitDecision.edit(event.content.replace("What is", "Tell me"))

    program = compile_program(
        parse_program(WEATHER), agent=adapter, runtime_globals={"seen": [], "calls": []}
    )
    assert program.run_main() == "It is sunny."
    assert hooks == [("prompt", "What is the weather?"), ("pre", "weather"), ("post", "sunny")]
    assert voice.sent[0] == "Tell me the weather?"


def test_kedi_traces_each_reply_with_its_usage(voice: FakeRealtimeModel) -> None:
    from tests.telemetry_helpers import RecordingTelemetryBackend, installed_recording_backend

    source = """> session [call]: voice:
  >> Hi
> loop [event]: `call`:
  > if: `event.kind == "turn_complete"`:
    `seen.append("turn")`
    > if: `len(seen) == 1`:
      > send: call:
        >> Hi again
    > if: `len(seen) == 2`:
      > close: call
= done
"""
    backend = RecordingTelemetryBackend(
        native_span_owners={"pydantic": frozenset({"run_agent", "chat", "call_tool"})}
    )
    with installed_recording_backend(backend):
        assert _run(source) == "done"
    replies = [span for span in backend.finished_spans if span.operation == "run_agent"]
    assert len(replies) == 2
    assert all(span.attributes["gen_ai.agent.name"] == "voice" for span in replies)
    assert all(span.attributes["gen_ai.usage.output_tokens"] == 7 for span in replies)


def test_interrupting_twice_cuts_each_reply_short(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    source = """> session [call]: voice:
  >> Go slow
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.audio is not None and seen.count("interrupted") == 0`:
    > interrupt: call:
      >> slow again
  > if: `event.audio is not None and seen.count("interrupted") == 1 and len(seen) > 4`:
    > interrupt: call:
      >> Hi
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""
    result = _run(source, seen=seen)
    assert seen.count("interrupted") == 2
    assert seen[-2:] == ["text: Hello there.", "turn_complete"]
    assert [type(item).__name__ for item in voice.sent] == [
        "str",
        "CancelResponse",
        "str",
        "CancelResponse",
        "str",
    ]
    assert result == [
        ("user", "Go slow"),
        ("model", "Well "),
        ("user", "slow again"),
        ("model", "Well "),
        ("user", "Hi"),
        ("model", "Hello there."),
    ]


def test_closing_after_an_interrupt_cuts_the_new_reply(voice: FakeRealtimeModel) -> None:
    from tests.telemetry_helpers import RecordingTelemetryBackend, installed_recording_backend

    seen: list[str] = []
    source = """> session [call]: voice:
  >> Go slow
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.audio is not None and "interrupted" not in seen`:
    > interrupt: call:
      >> slow again
  > if: `event.audio is not None and "interrupted" in seen and len(seen) > 4`:
    > close: call
> close [result]: call
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""
    backend = RecordingTelemetryBackend()
    with installed_recording_backend(backend):
        result = _run(source, seen=seen)
    assert seen.count("interrupted") == 2
    assert result == [
        ("user", "Go slow"),
        ("model", "Well "),
        ("user", "slow again"),
        ("model", "Well "),
    ]
    # Each reply is traced once: the cut one and the closed one.
    assert len([span for span in backend.finished_spans if span.operation == "run_agent"]) == 2


def test_a_tool_rounds_next_response_counts_against_the_budget(voice: FakeRealtimeModel) -> None:
    calls: list[str] = []
    program = compile_program(
        parse_program("> budget:\n    request_limit: 1\n" + WEATHER),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": [], "calls": calls},
    )
    with pytest.raises(KediExecutionError, match="request"):
        program.run_main()
    # The tool ran; the response that would answer with its result was refused.
    assert calls == ["Paris"]


def test_a_sessions_usage_reaches_the_invocations_totals(voice: FakeRealtimeModel) -> None:
    from kedi.agent_adapter.invocation import InvocationUsage, observe_invocations

    seen: list[InvocationUsage] = []
    with observe_invocations(seen.append):
        _run(ONE_TURN)
    assert sum(usage.input_tokens or 0 for usage in seen) == 5
    assert sum(usage.output_tokens or 0 for usage in seen) == 7


APPROVED = WEATHER.replace("risk: read_only", "risk: mutating")


def test_an_allowed_tool_runs_in_a_session(voice: FakeRealtimeModel) -> None:
    calls: list[str] = []
    source = APPROVED.replace("  > use: weather\n", "  > use: weather\n  > approval: allow\n")
    program = compile_program(
        parse_program(source),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": [], "calls": calls},
    )
    assert program.run_main() == "It is sunny."
    assert calls == ["Paris"]


def test_an_approval_handler_edits_a_sessions_tool_call(voice: FakeRealtimeModel) -> None:
    from kedi import ApprovalDecision

    calls: list[str] = []

    def to_london(request: Any) -> Any:
        return ApprovalDecision.edit({**request.arguments, "city": "London"})

    source = APPROVED.replace("  > use: weather\n", "  > use: weather\n  > approval: `to_london`\n")
    program = compile_program(
        parse_program(source),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": [], "calls": calls, "to_london": to_london},
    )
    assert program.run_main() == "It is sunny."
    assert calls == ["London"]


@pytest.mark.parametrize(
    ("member", "directive"),
    [
        ("  > output: str\n", "> output:"),
        ("  > codemode: enabled\n", "> codemode:"),
        ("  > fallback: openai/gpt-realtime-2.1\n", "> fallback:"),
    ],
)
def test_a_realtime_session_refuses_members_it_cannot_honor(
    voice: FakeRealtimeModel, member: str, directive: str
) -> None:
    source = VOICE.replace("  > instructions: Be brief.\n", member) + ONE_TURN
    program = compile_program(
        parse_program(source),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": []},
    )
    with pytest.raises(KediExecutionError, match=f"cannot use {directive}"):
        program.run_main()


def test_interrupt_needs_a_model_that_can_be_interrupted(voice: FakeRealtimeModel) -> None:
    voice._profile = {"supports_interruption": False}
    source = "> session [call]: voice:\n  >> pause\n> interrupt: call:\n  >> Hi\n= done\n"
    with pytest.raises(KediExecutionError, match="cannot be interrupted"):
        _run(source)


def test_a_failed_session_says_why_when_given_input(voice: FakeRealtimeModel) -> None:
    source = """> budget:
    request_limit: 1
> session [call]: voice:
  >> What is the weather?
```
try:
    for _ in call.chunks():
        pass
except Exception:
    pass
```
> send: call:
  >> More.
= done
"""
    program = compile_program(
        parse_program(WEATHER.split("> session")[0] + source.replace("voice", "forecaster")),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": [], "calls": []},
    )
    with pytest.raises(KediExecutionError, match="request"):
        program.run_main()


@pytest.mark.parametrize(
    ("model", "realtime"),
    [
        ("openai/gpt-realtime", True),
        ("google-gla/gemini-3.1-flash-live-preview", True),
        ("openai:gpt-realtime", True),
        ("openai/gpt-5", False),
    ],
)
def test_a_known_realtime_model_makes_a_realtime_session(model: str, realtime: bool) -> None:
    from kedi.sessions import session_is_realtime

    assert session_is_realtime(model) is realtime
