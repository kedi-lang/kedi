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
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelResponse,
    RealtimeResponseInterruptedEvent,
    RealtimeSessionErrorEvent,
    TextPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.realtime import RealtimeError, RealtimeModel
from pydantic_ai.realtime.codec import (
    AudioDelta,
    CancelResponse,
    CreateResponse,
    InputTranscript,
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
        self.lifecycle = InferredLifecycle(transcribes=True)
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.model = model
        self.speaking = False
        self.deferred: Any = None
        self.results_owed = 1

    async def send(self, content: Any) -> Any:
        self.model.sent.append(content)
        if content == "explode":
            raise RuntimeError("the connection broke")
        with self.lifecycle.sending(content):
            if isinstance(content, str) and self.deferred is not None:
                # A cancel's end that reaches Kedi only after the next input went out.
                self.queue.put_nowait(self.deferred)
                self.deferred = None
            if isinstance(content, str):
                if "two cities" in content:
                    # Parallel tool calls in one response.
                    self.queue.put_nowait(
                        [
                            ToolCall(
                                "call-1",
                                tool_name="weather",
                                args='{"city": "Paris"}',
                                response_continues=True,
                            ),
                            ToolCall(
                                "call-2",
                                tool_name="weather",
                                args='{"city": "Rome"}',
                                response_continues=True,
                            ),
                            ResponseDone(),
                        ]
                    )
                    self.results_owed = 2
                elif "fatal" in content:
                    self.queue.put_nowait(
                        RealtimeSessionErrorEvent("the session expired", recoverable=False)
                    )
                elif "hang up" in content:
                    self.queue.put_nowait(None)
                elif "and another" in content:
                    # A reply, then one the model starts itself.
                    for said in ("Sure.", "One more thing."):
                        self.queue.put_nowait(OutputTranscript(said, is_final=True))
                        self.queue.put_nowait(ResponseDone())
                elif "hiccup" in content:
                    # A recoverable error in the middle of the reply.
                    self.queue.put_nowait(OutputTranscript("Well "))
                    self.queue.put_nowait(RealtimeSessionErrorEvent("a hiccup"))
                    self.queue.put_nowait(OutputTranscript("done.", is_final=True))
                    self.queue.put_nowait(ResponseDone())
                elif "weather" in content:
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
                elif "barge" in content:
                    # The user starts speaking over the reply.
                    self.queue.put_nowait(OutputTranscript("Well "))
                    self.queue.put_nowait(RealtimeResponseInterruptedEvent())
                    self.queue.put_nowait(ResponseDone(interrupted=True))
                elif "slow" in content:
                    self.speaking = True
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
            elif isinstance(content, BinaryContent) and content.media_type == "audio/pcm":
                # What the model heard, as runs of speech and silence; frames are counted too.
                speaking = any(content.data)
                self.model.frames.append(len(content.data))
                if self.model.heard and self.model.speaking == speaking:
                    self.model.heard[-1] += len(content.data)
                else:
                    self.model.heard.append(len(content.data))
                ended = self.model.speaking and not speaking
                self.model.speaking = speaking
                if ended:
                    # Silence: voice activity detection ends the spoken turn.
                    heard = InputTranscript("What is the weather?", is_final=True)
                    if not self.model.transcripts_lag:
                        self.queue.put_nowait(heard)
                    self.queue.put_nowait(OutputTranscript("Hello there.", is_final=True))
                    if self.model.transcripts_lag:
                        self.queue.put_nowait(heard)
                    self.queue.put_nowait(ResponseDone())
            elif isinstance(content, BinaryContent) and content.is_image:
                self.model.images += 1
            elif isinstance(content, CreateResponse):
                self.queue.put_nowait(OutputTranscript("A small square.", is_final=True))
                self.queue.put_nowait(ResponseDone())
            elif isinstance(content, ToolResult):
                self.results_owed -= 1
                if not self.results_owed:
                    self.results_owed = 1
                    self.queue.put_nowait(
                        OutputTranscript(f"It is {content.output}.", is_final=True)
                    )
                    self.queue.put_nowait(ResponseDone())
            elif isinstance(content, CancelResponse):
                if self.speaking:
                    # Words already on their way when the reply is cut off.
                    self.queue.put_nowait(OutputTranscript("um"))
                self.speaking = False
                if self.model.late_cancel:
                    self.deferred = ResponseDone(interrupted=True)
                else:
                    self.queue.put_nowait(ResponseDone(interrupted=True))
        return self.lifecycle.take_pending()

    async def _end_session(self) -> Any:
        # Usage the provider reports only as the session ends (billed seconds, say).
        yield SessionUsage(RequestUsage(input_tokens=11), response_scoped=False)

    async def frames(self) -> Any:
        # Each queued item is one provider message: an event, or a list of them.
        while (item := await self.queue.get()) is not None:
            yield self.lifecycle.frame_for(item if isinstance(item, list) else [item])
        yield [*self.lifecycle.connection_lost()]


class FakeRealtimeModel(RealtimeModel):
    def __init__(self) -> None:
        super().__init__(
            profile={
                "supports_interruption": True,
                "responses_are_requests": True,
                "supports_image_input": True,
            }
        )
        self.heard: list[int] = []
        self.frames: list[int] = []
        self.speaking = False
        self.images = 0
        self.late_cancel = False
        self.transcripts_lag = False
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

    from kedi.agent_adapter.adapters.pydantic import realtime as kedi_realtime

    model = FakeRealtimeModel()
    monkeypatch.setattr(realtime, "infer_realtime_model", lambda name, **_: model)
    # Audio is framed as live, without waiting for it to play.
    monkeypatch.setattr(kedi_realtime, "PACE", 0.0)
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
    source: str,
    *,
    seen: list[str] | None = None,
    text: TextModel | None = None,
    globals: dict[str, Any] | None = None,
    **options: Any,
) -> Any:
    model = text or TextModel()
    return compile_program(
        parse_program(VOICE + source),
        agent=PydanticAdapter(FunctionModel(model.respond)),
        runtime_globals={"seen": seen if seen is not None else [], **(globals or {})},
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


@pytest.mark.parametrize("approval", ["allow", "deny"])
def test_a_session_offers_a_wrapped_capabilitys_tools(
    voice: FakeRealtimeModel, approval: str
) -> None:
    from pydantic_ai import FunctionToolset
    from pydantic_ai.capabilities import Toolset

    from kedi import Capability

    calls: list[str] = []

    def weather(city: str) -> str:
        calls.append(city)
        return "sunny"

    source = WEATHER[WEATHER.index("> profile:") :]
    program = compile_program(
        parse_program(
            source.replace("  > use: weather\n", f"  > use: city\n  > approval: {approval}\n")
        ),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={
            "seen": [],
            "city": Capability.wrap(name="city", pydantic=Toolset(FunctionToolset([weather]))),
        },
    )
    program.run_main()
    assert "weather" in voice.tools
    assert calls == (["Paris"] if approval == "allow" else [])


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
    # What the model had said when it stopped stays in the transcript.
    assert result == [
        ("user", "Go slow"),
        ("model", "Well um"),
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
        ("model", "Well um"),
        ("user", "slow again"),
        ("model", "Well um"),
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
        ("model", "Well um"),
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
    # The reply's usage, and what the provider reports only as the session ends.
    assert sum(usage.input_tokens or 0 for usage in seen) == 5 + 11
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


@pytest.mark.parametrize(
    ("supported", "approval", "refused"),
    [(True, "", True), (True, "  > approval: allow\n", False), (False, "", False)],
)
def test_a_provider_tool_needs_a_plain_allow_in_a_session(
    voice: FakeRealtimeModel,
    monkeypatch: pytest.MonkeyPatch,
    supported: bool,
    approval: str,
    refused: bool,
) -> None:
    tools = frozenset({WebSearchTool}) if supported else frozenset()
    monkeypatch.setattr(FakeRealtimeModel, "supported_native_tools", classmethod(lambda _: tools))
    voice._profile = {"supported_native_tools": tools}
    program = compile_program(
        parse_program(VOICE + approval + ONE_TURN),
        agent=PydanticAdapter(
            FunctionModel(TextModel().respond),
            # Known only once the session starts.
            capabilities=[lambda _ctx: NativeTool(WebSearchTool(optional=True))],
        ),
        runtime_globals={"seen": []},
    )
    if refused:
        with pytest.raises(KediExecutionError, match="runs web_search itself"):
            program.run_main()
        assert voice.sent == []
    else:
        assert program.run_main()[0] == ("user", "Hi")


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


def test_a_realtime_session_refuses_an_output_guard(voice: FakeRealtimeModel) -> None:
    judge = "> judge: clean:\n    > question: Is it safe?\n    > verdict: bool\n"
    guarded = VOICE.replace("  > instructions: Be brief.\n", "  > guards:\n      output: clean\n")
    program = compile_program(
        parse_program(judge + guarded + ONE_TURN),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": []},
    )
    with pytest.raises(KediExecutionError, match="cannot use an output guard"):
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
    from kedi.realtime.sessions import session_is_realtime

    assert session_is_realtime(model) is realtime


def _wav(seconds: float, *, rate: int = 16000, channels: int = 1, width: int = 2) -> bytes:
    import io
    import wave

    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(rate)
        writer.writeframes(b"\x10\x00" * int(rate * seconds) * channels * (width // 2 or 1))
    return out.getvalue()


SPOKEN = """> session [call]: voice:
  >> {opening}
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""


def test_a_clip_is_a_spoken_turn(voice: FakeRealtimeModel) -> None:
    from kedi.media import Audio

    seen: list[str] = []
    clip = Audio.from_bytes(_wav(0.5), "audio/wav")
    result = _run(SPOKEN.format(opening="<<clip>>"), seen=seen, globals={"clip": clip})
    # The 16 kHz clip reaches the 24 kHz model resampled, in 20 ms frames, then silence ends
    # it (what is left of its 1.5 s stops when the program closes the session).
    assert voice.heard[0] == 24000 and 0 < voice.heard[1] <= 72000
    assert set(voice.frames) == {960}
    assert seen[0] == "transcript: What is the weather?"
    assert seen[-2:] == ["text: Hello there.", "turn_complete"]
    assert result == [("user", "What is the weather?"), ("model", "Hello there.")]


def test_text_and_images_go_first_as_context_for_a_spoken_turn(voice: FakeRealtimeModel) -> None:
    from kedi.media import Audio, Image

    photo = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")
    clip = Audio.from_bytes(_wav(0.25, rate=24000, channels=2), "audio/wav")
    result = _run(
        SPOKEN.format(opening="Look at <<photo>> while I ask: <<clip>>"),
        globals={"clip": clip, "photo": photo},
    )
    assert voice.images == 1
    # Stereo became mono (12,000 bytes; the rate was already right), in 960-byte frames: the
    # last one holds the clip's end and the silence's start.
    assert voice.heard[0] == 13 * 960
    assert type(voice.sent[0]).__name__ == "TextContext"
    assert result[0] == ("user", "Look at  while I ask:")


def test_a_streamed_audio_value_is_heard_live(voice: FakeRealtimeModel) -> None:
    from concurrent.futures import Future

    from kedi.realtime.streams import AudioChunk, KediStream, StreamBuffer

    buffer = StreamBuffer()
    for _ in range(2):
        buffer.publish(AudioChunk(b"\x10\x00" * 8000, 16000, "pcm16"))
    buffer.end()
    ended: Future[Any] = Future()
    ended.set_result(None)
    mic = KediStream(ended, "mic", buffer, "audio")
    seen: list[str] = []
    _run(SPOKEN.format(opening="<<mic>>"), seen=seen, globals={"mic": mic})
    assert voice.heard[0] == 48000 and len(voice.heard) == 2
    assert seen[-2:] == ["text: Hello there.", "turn_complete"]


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("mp3", "hears 16-bit PCM WAV audio, not audio/mpeg"),
        ("eight_bit", "not 8-bit samples"),
        ("broken", "this is not WAV"),
        ("document", "takes text, audio and images, not Document"),
    ],
)
def test_a_realtime_session_refuses_media_it_cannot_send(
    voice: FakeRealtimeModel, value: str, message: str
) -> None:
    from kedi.media import Audio, Document

    values = {
        "mp3": Audio.from_bytes(b"ID3" + b"\0" * 32, "audio/mpeg"),
        "eight_bit": Audio.from_bytes(_wav(0.1, width=1), "audio/wav"),
        "broken": Audio.from_bytes(b"RIFF....WAVEjunk", "audio/wav"),
        "document": Document.from_bytes(b"%PDF-1.4", "application/pdf"),
    }
    with pytest.raises(KediExecutionError, match=message):
        _run(SPOKEN.format(opening="<<value>>"), globals={"value": values[value]})


def test_a_user_speaking_over_the_model_cuts_its_reply(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    source = """> session [call]: voice:
  >> barge
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "interrupted"`:
    > send: call:
      >> Hi
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""
    result = _run(source, seen=seen)
    assert "interrupted" in seen and seen[-2:] == ["text: Hello there.", "turn_complete"]
    assert result == [
        ("user", "barge"),
        ("model", "Well "),
        ("user", "Hi"),
        ("model", "Hello there."),
    ]


def test_the_realtime_setting_decides_whatever_the_model(voice: FakeRealtimeModel) -> None:
    from kedi.lsp.features import diagnostics as lsp_diagnostics
    from kedi.realtime.sessions import session_is_realtime

    assert session_is_realtime("openai/gpt-5", True) and not session_is_realtime(
        "openai/gpt-realtime", False
    )
    profile = (
        "> profile: voice:\n  > model: openai/gpt-5-voice\n  > settings:\n      realtime: enabled\n"
    )
    seen: list[str] = []
    source = profile + ONE_TURN
    program = compile_program(
        parse_program(source),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": seen},
    )
    assert program.run_main() == [("user", "Hi"), ("model", "Hello there.")]
    remote = profile.replace("> model:", "> adapter: langchain\n  > model:")
    remote += "> session [call]: voice:\n  >> Hi\n> close: call\n= done\n"
    found = [d.message for d in lsp_diagnostics.compute_diagnostics(remote, "voice.kedi")]
    assert len(found) == 1 and "does not support realtime sessions" in found[0]


def _mic(*chunks: Any, value: Any = None) -> Any:
    from concurrent.futures import Future

    from kedi.realtime.streams import KediStream, StreamBuffer

    buffer = StreamBuffer()
    for chunk in chunks:
        buffer.publish(chunk)
    buffer.end()
    ended: Future[Any] = Future()
    ended.set_result(value)
    return KediStream(ended, "mic", buffer, "audio")


def test_a_stream_that_is_not_pcm_is_an_error_event(voice: FakeRealtimeModel) -> None:
    from kedi.realtime.streams import AudioChunk

    seen: list[str] = []
    source = """> session [call]: voice:
  >> <<mic>>
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "error"`:
    > close: call
= done
"""
    mic = _mic(AudioChunk(b"\xff\xfb" * 8, 24000, "mp3"))
    assert _run(source, seen=seen, globals={"mic": mic}) == "done"
    assert seen == ["error: MediaError: A realtime session hears PCM16 audio, not mp3"]


def test_interrupt_after_a_streamed_turn_and_images_without_speech(
    voice: FakeRealtimeModel,
) -> None:
    from kedi.media import Image
    from kedi.realtime.streams import AudioChunk

    photo = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")
    seen: list[str] = []
    source = """> session [call]: voice:
  >> <<mic>>
> loop [event]: `call`:
  `seen.append(event.kind)`
  > if: `event.kind == "turn_complete" and seen.count("turn_complete") == 1`:
    > interrupt: call:
      >> Look at <<photo>>
  > if: `event.kind == "turn_complete" and seen.count("turn_complete") == 2`:
    > close: call
= done
"""
    mic = _mic(AudioChunk(b"\x10\x00" * 2400, 24000, "pcm16"))
    assert _run(source, seen=seen, globals={"mic": mic, "photo": photo}) == "done"
    assert voice.images == 1 and seen.count("turn_complete") == 2


def test_media_by_url_cannot_go_to_a_realtime_session(voice: FakeRealtimeModel) -> None:
    from kedi.media import Audio

    clip = Audio.from_url("https://example.com/question.wav")
    with pytest.raises(KediExecutionError, match="takes media by content"):
        _run(SPOKEN.format(opening="<<clip>>"), globals={"clip": clip})


def test_the_realtime_setting_must_be_a_boolean() -> None:
    from kedi.agent_profile import AgentProfile

    with pytest.raises(TypeError, match="realtime must be enabled or disabled"):
        AgentProfile(settings={"realtime": "yes"})
    source = "> profile: voice:\n  > settings:\n      realtime: `'yes'`\n"
    source += "> session [call]: voice:\n  >> Hi\n> close: call\n= done\n"
    with pytest.raises(KediExecutionError, match="settings.realtime: expected a boolean"):
        compile_program(
            parse_program(source), agent=PydanticAdapter(FunctionModel(TextModel().respond))
        ).run_main()


def test_the_editor_explains_the_realtime_setting_and_task_send_references() -> None:
    import kedi.lsp.features.directive_help as directive_help
    from kedi.lsp.features import diagnostics as lsp_diagnostics

    assert "realtime session" in directive_help._setting_adapter_label("realtime")
    source = VOICE + "[x] = a\n> session [call]: voice:\n  >> Hi <<x>>.\n"
    source += "> send: call:\n  >> More <<x>>.\n> close: call\n= done\n"
    assert lsp_diagnostics.compute_diagnostics(source, "voice.kedi") == []


# ---------------------------------------------------------------- review regressions


@pytest.mark.parametrize(
    ("opening", "message"),
    [("fatal", "the session expired"), ("hang up", "the model's connection closed")],
    ids=["fatal-error", "hang-up"],
)
def test_a_lost_connection_ends_the_session(
    voice: FakeRealtimeModel, opening: str, message: str
) -> None:
    source = f"> session [call]: voice:\n  >> {opening}\n"
    source += "> loop [event]: `call`:\n  `seen.append(event.kind)`\n> close: call\n= done\n"
    with pytest.raises(KediExecutionError, match=message):
        _run(source)


def test_a_cancel_that_ends_after_the_next_input_still_shows_the_new_reply(
    voice: FakeRealtimeModel,
) -> None:
    voice.late_cancel = True
    seen: list[str] = []
    source = """> session [call]: voice:
  >> Go slow
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.audio is not None and "interrupted" not in seen`:
    > interrupt: call:
      >> Hi
  > if: `event.kind == "turn_complete"`:
    > close: call
= done
"""
    assert _run(source, seen=seen) == "done"
    assert seen[-2:] == ["text: Hello there.", "turn_complete"]
    assert seen.count("turn_complete") == 1


def test_input_given_while_the_model_answers_ends_in_one_turn(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    source = """> session [call]: voice:
  >> Hello
> send: call:
  >> Hi
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete" and seen.count("text: Hello there.") == 2`:
    > interrupt: call:
      >> Hi again
  > if: `event.kind == "turn_complete" and seen.count("text: Hello there.") == 3`:
    > close: call
= done
"""
    _run(source, seen=seen)
    # The interrupt came while the model was idle: nothing was cut, and the next reply shows.
    assert "interrupted" not in seen
    assert seen[-2:] == ["text: Hello there.", "turn_complete"]


def test_parallel_tool_calls_count_as_one_response(voice: FakeRealtimeModel) -> None:
    calls: list[str] = []
    source = "> budget:\n    request_limit: 2\n" + WEATHER.replace(
        "What is the weather?", "Weather in two cities?"
    )
    program = compile_program(
        parse_program(source),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": [], "calls": calls},
    )
    # The question, and the answer with both results: two requests.
    assert program.run_main() == "It is sunny."
    assert sorted(calls) == ["Paris", "Rome"]


def test_a_recoverable_error_mid_reply_leaves_the_reply_whole(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    source = """> session [call]: voice:
  >> hiccup
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `result.text`
"""
    assert _run(source, seen=seen) == "Well done."
    assert "error: a hiccup" in seen and seen[-2:] == ["text: Well done.", "turn_complete"]


def test_a_late_transcript_still_comes_before_the_reply(voice: FakeRealtimeModel) -> None:
    from kedi.media import Audio

    voice.transcripts_lag = True
    clip = Audio.from_bytes(_wav(0.25), "audio/wav")
    result = _run(SPOKEN.format(opening="<<clip>>"), globals={"clip": clip})
    assert result == [("user", "What is the weather?"), ("model", "Hello there.")]


def test_a_reply_the_model_starts_itself_counts_against_the_budget(
    voice: FakeRealtimeModel,
) -> None:
    source = """> budget:
    request_limit: 1
> session [call]: voice:
  >> and another
> loop [event]: `call`:
  > if: `event.kind == "turn_complete"`:
    > close: call
= done
"""
    with pytest.raises(KediExecutionError, match="request"):
        _run(source)


def test_a_turn_with_two_streams_hears_both(voice: FakeRealtimeModel) -> None:
    from kedi.realtime.streams import AudioChunk

    first = _mic(AudioChunk(b"\x10\x00" * 2400, 24000, "pcm16"))
    second = _mic(AudioChunk(b"\x10\x00" * 1200, 24000, "pcm16"))
    seen: list[str] = []
    _run(
        SPOKEN.format(opening="<<first>> <<second>>"),
        seen=seen,
        globals={"first": first, "second": second},
    )
    assert voice.heard[0] == 8 * 960 and len(voice.heard) == 2  # 7,200 bytes, in frames.


def test_images_go_before_audio_and_text_values_go_as_notes(voice: FakeRealtimeModel) -> None:
    from kedi.media import Audio, Image

    photo = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")
    clip = Audio.from_bytes(_wav(0.25, rate=24000), "audio/wav")
    _run(
        SPOKEN.format(opening="<<clip>> then <<photo>>, at <<city>>"),
        globals={"clip": clip, "photo": photo, "city": "Paris"},
    )
    kinds = [type(item).__name__ for item in voice.sent]
    # The note and the text, then the image, then the audio.
    assert kinds[:3] == ["TextContext", "TextContext", "BinaryImage"]
    assert voice.sent[0].text == "city: Paris"


def test_a_value_holding_media_cannot_go_to_a_realtime_session(voice: FakeRealtimeModel) -> None:
    from kedi.media import Image

    album = {"cover": Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")}
    with pytest.raises(KediExecutionError, match="<<album>> is a value holding media"):
        _run(SPOKEN.format(opening="<<album>>"), globals={"album": album})


def test_a_model_that_takes_an_image_only_to_answer_it(voice: FakeRealtimeModel) -> None:
    from kedi.media import Audio, Image

    voice._profile = {**(voice._profile or {}), "image_input_requires_response": True}
    photo = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")
    with pytest.raises(KediExecutionError, match="takes an image only to answer it"):
        _run(
            SPOKEN.format(opening="<<photo>> <<clip>>"),
            globals={"photo": photo, "clip": Audio.from_bytes(_wav(0.1), "audio/wav")},
        )


def test_a_refused_clip_changes_nothing(voice: FakeRealtimeModel) -> None:
    from kedi.media import Audio

    hooks: list[str] = []
    adapter = PydanticAdapter(FunctionModel(TextModel().respond))
    adapter.on("user_prompt_submit")(lambda event: hooks.append(event.content))
    seen: list[str] = []
    source = (
        VOICE
        + """> session [call]: voice:
  >> Hi
> loop [event]: `call`:
  `seen.append(event.kind)`
  > if: `event.kind == "turn_complete"`:
    > send: call:
      >> Listen <<song>>
= done
"""
    )
    program = compile_program(
        parse_program(source),
        agent=adapter,
        runtime_globals={"seen": seen, "song": Audio.from_bytes(b"ID3" + b"\0" * 8, "audio/mpeg")},
    )
    with pytest.raises(KediExecutionError, match="not audio/mpeg"):
        program.run_main()
    assert hooks == ["Hi"] and "interrupted" not in seen


def test_a_lazy_adapter_holds_a_realtime_session(voice: FakeRealtimeModel) -> None:
    from kedi.agent_adapter.adapters.lazy import LazyAdapter

    lazy = LazyAdapter(
        lambda: PydanticAdapter(FunctionModel(TextModel().respond)),
        shortname="pydantic",
        capabilities=PydanticAdapter.capabilities,
    )
    program = compile_program(
        parse_program(VOICE + ONE_TURN), agent=lazy, runtime_globals={"seen": []}
    )
    assert program.run_main() == [("user", "Hi"), ("model", "Hello there.")]


def test_google_vertex_live_models_are_realtime() -> None:
    from kedi.realtime.sessions import session_is_realtime

    assert session_is_realtime("google-vertex/gemini-3.1-flash-live-preview")


@pytest.mark.parametrize("opening", ["What is this? <<photo>>", "<<photo>>"])
def test_a_model_that_takes_an_image_to_answer_it_answers_the_image(
    voice: FakeRealtimeModel, opening: str
) -> None:
    from kedi.media import Image

    voice._profile = {**(voice._profile or {}), "image_input_requires_response": True}
    photo = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")
    result = _run(SPOKEN.format(opening=opening), globals={"photo": photo})
    assert voice.images == 1
    assert result[-1] == ("model", "A small square.")


def test_an_image_alone_is_not_a_turn(voice: FakeRealtimeModel) -> None:
    from kedi.media import Image

    photo = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")
    with pytest.raises(KediExecutionError, match="needs words or audio beside its images"):
        _run(SPOKEN.format(opening="<<photo>>"), globals={"photo": photo})


def test_interrupt_stops_live_audio_that_is_still_streaming(voice: FakeRealtimeModel) -> None:
    from concurrent.futures import Future

    from kedi.realtime.streams import AudioChunk, KediStream, StreamBuffer

    buffer = StreamBuffer()
    buffer.publish(AudioChunk(b"\x10\x00" * 2400, 24000, "pcm16"))
    ended: Future[Any] = Future()
    mic = KediStream(ended, "mic", buffer, "audio")  # Still streaming.
    seen: list[str] = []
    source = """> session [call]: voice:
  >> <<mic>>
`heard_once()`
> interrupt: call:
  >> Hi
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete"`:
    > close: call
= done
"""
    try:
        assert (
            _run(source, seen=seen, globals={"mic": mic, "heard_once": _heard_once(voice)})
            == "done"
        )
    finally:
        buffer.end()
        ended.set_result(None)
    assert seen[0] == "interrupted" and seen[-2:] == ["text: Hello there.", "turn_complete"]
    # The stream was heard until the interrupt; its closing silence never went out.
    assert voice.heard == [4800]


# ---------------------------------------------------------------- second review round


def test_an_interrupted_reply_and_its_successor_fit_two_requests(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    source = """> budget:
    request_limit: 2
> session [call]: voice:
  >> Go slow
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.audio is not None and "interrupted" not in seen`:
    > interrupt: call:
      >> Hi
  > if: `event.kind == "turn_complete"`:
    > close: call
= done
"""
    assert _run(source, seen=seen) == "done"


def test_a_late_transcript_keeps_its_turns_credit(voice: FakeRealtimeModel) -> None:
    from kedi.media import Audio

    voice.transcripts_lag = True
    clip = Audio.from_bytes(_wav(0.25), "audio/wav")
    source = "> budget:\n    request_limit: 1\n" + SPOKEN.format(opening="<<clip>>")
    assert _run(source, globals={"clip": clip})[-1] == ("model", "Hello there.")


def _failing_mic(error: BaseException) -> Any:
    from concurrent.futures import Future

    from kedi.realtime.streams import AudioChunk, KediStream, StreamBuffer

    buffer = StreamBuffer()
    buffer.publish(AudioChunk(b"\x10\x00" * 2400, 24000, "pcm16"))
    buffer.end()
    ended: Future[Any] = Future()
    ended.set_exception(error)
    return KediStream(ended, "mic", buffer, "audio")


def test_a_live_stream_that_fails_is_an_error_event(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    source = """> session [call]: voice:
  >> <<mic>>
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "error"`:
    > close: call
= done
"""
    mic = _failing_mic(OSError("microphone unplugged"))
    assert _run(source, seen=seen, globals={"mic": mic}) == "done"
    assert seen == ["error: OSError: microphone unplugged"]


def test_interrupt_while_a_tool_runs_gives_its_input_as_send(voice: FakeRealtimeModel) -> None:
    seen: list[str] = []
    # The tool runs until the interrupt's input has gone out.
    source = WEATHER.replace("  `calls.append(city)`\n", "  `calls.append(city)`\n  `wait()`\n")
    source = source.replace(
        """  > if: `event.kind == "turn_complete"`:
    > close: call""",
        """  > if: `event.kind == "tool_call"`:
    > interrupt: call:
      >> Hi
  > if: `event.kind == "turn_complete" and "text: Hello there." in seen`:
    > close: call""",
    )
    import time

    def wait() -> None:
        deadline = time.monotonic() + 10
        while "Hi" not in voice.sent and time.monotonic() < deadline:  # pragma: no branch
            time.sleep(0.01)

    program = compile_program(
        parse_program(source),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"seen": seen, "calls": [], "wait": wait},
    )
    program.run_main()
    assert "interrupted" not in seen
    assert "text: It is sunny." in seen and "text: Hello there." in seen


def test_a_second_interrupt_before_the_cut_settles_queues_its_input(
    voice: FakeRealtimeModel,
) -> None:
    # The cut reply's end comes after the first interrupt's input, which asks for nothing
    # yet: the cut has not settled, and no new reply starts, when the second interrupt comes.
    voice.late_cancel = True
    seen: list[str] = []
    source = """> session [call]: voice:
  >> Go slow
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.audio is not None and "interrupted" not in seen`:
    > interrupt: call:
      >> pause
    > interrupt: call:
      >> Hi
  > if: `event.kind == "turn_complete"`:
    > close: call
= done
"""
    assert _run(source, seen=seen) == "done"
    assert seen.count("interrupted") == 1
    assert seen[-2:] == ["text: Hello there.", "turn_complete"]
    assert [type(item).__name__ for item in voice.sent].count("CancelResponse") == 1


def test_a_text_value_is_a_note_not_a_turn(voice: FakeRealtimeModel) -> None:
    result = _run(SPOKEN.format(opening="<<city>>"), globals={"city": "Paris"})
    # The note asked for the reply, and is no one's words in the transcript.
    assert result == [("model", "Hello there.")]
    assert "" not in [item for item in voice.sent if isinstance(item, str)]


def test_input_after_a_live_stream_waits_for_it(voice: FakeRealtimeModel) -> None:
    from kedi.realtime.streams import AudioChunk

    mic = _mic(*(AudioChunk(b"\x10\x00" * 2400, 24000, "pcm16") for _ in range(2)))
    source = """> session [call]: voice:
  >> <<mic>>
> send: call:
  >> Hi
> loop [event]: `call`:
  `seen.append(event.kind)`
  > if: `"Hi" in sent and seen.count("turn_complete") == 2`:
    > close: call
= done
"""
    _run(source, globals={"mic": mic, "sent": voice.sent})
    audio = [i for i, item in enumerate(voice.sent) if type(item).__name__ == "BinaryAudio"]
    # The stream's audio and the whole of its closing silence, then the text.
    assert voice.sent.index("Hi") > audio[-1]
    assert voice.heard == [9600, 72000]


def test_a_wav_without_a_rate_is_refused() -> None:
    from kedi.agent_adapter.adapters.pydantic.realtime import pcm16_from_wav
    from kedi.media import MediaError

    broken = bytearray(_wav(0.01))
    broken[24:28] = (0).to_bytes(4, "little")  # The sample rate.
    with pytest.raises(MediaError, match="has no rate"):
        pcm16_from_wav(bytes(broken), rate=24000)


def test_an_empty_turn_is_refused(voice: FakeRealtimeModel) -> None:
    source = "> session [call]: voice:\n  >> Hi\n`call.send([' '])`\n> close: call\n= done\n"
    with pytest.raises(KediExecutionError, match="empty turn"):
        _run(source)


def _heard_once(voice: FakeRealtimeModel) -> Any:
    """Waits until the model has heard some audio."""

    import time

    def wait() -> None:
        deadline = time.monotonic() + 10
        while not voice.heard and time.monotonic() < deadline:  # pragma: no branch
            time.sleep(0.01)

    return wait


def _live_mic() -> tuple[Any, Any]:
    from concurrent.futures import Future

    from kedi.realtime.streams import AudioChunk, KediStream, StreamBuffer

    buffer = StreamBuffer()
    buffer.publish(AudioChunk(b"\x10\x00" * 2400, 24000, "pcm16"))
    ended: Future[Any] = Future()
    return KediStream(ended, "mic", buffer, "audio"), (buffer, ended)


def test_interrupt_drops_input_still_waiting_behind_live_audio(voice: FakeRealtimeModel) -> None:
    mic, (buffer, ended) = _live_mic()
    seen: list[str] = []
    source = """> session [call]: voice:
  >> <<mic>>
> send: call:
  >> This waits behind the stream.
`heard_once()`
> interrupt: call:
  >> Hi
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete"`:
    > close: call
= done
"""
    try:
        assert (
            _run(source, seen=seen, globals={"mic": mic, "heard_once": _heard_once(voice)})
            == "done"
        )
    finally:
        buffer.end()
        ended.set_result(None)
    assert "This waits behind the stream." not in voice.sent
    assert seen[-2:] == ["text: Hello there.", "turn_complete"]


def test_input_that_fails_behind_live_audio_ends_the_session(voice: FakeRealtimeModel) -> None:
    import time

    mic, (buffer, ended) = _live_mic()

    def finish(session: Any) -> None:
        # The stream ends once the input waits behind it: the input goes out from the lane.
        deadline = time.monotonic() + 10
        while (
            len(session._backend._hearing) < 2 and time.monotonic() < deadline
        ):  # pragma: no branch
            time.sleep(0.01)
        buffer.end()
        ended.set_result(None)

    source = """> session [call]: voice:
  >> <<mic>>
> send: call:
  >> explode
`finish(call)`
> loop [event]: `call`:
  `seen.append(event.kind)`
> close: call
= done
"""
    with pytest.raises(KediExecutionError, match="the connection broke"):
        _run(source, globals={"mic": mic, "finish": finish})


def test_a_note_and_words_without_audio(voice: FakeRealtimeModel) -> None:
    result = _run(SPOKEN.format(opening="What is it like in <<city>>?"), globals={"city": "Paris"})
    assert [item.text for item in voice.sent[:1]] == ["city: Paris"]
    assert result == [("user", "What is it like in ?"), ("model", "Hello there.")]


def test_closing_before_queued_input_goes_out_leaves_nothing_unawaited(
    voice: FakeRealtimeModel,
) -> None:
    import warnings

    mic, (buffer, ended) = _live_mic()
    source = """> session [call]: voice:
  >> <<mic>>
> send: call:
  >> This waits behind the stream.
> close: call
= done
"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert _run(source, globals={"mic": mic}) == "done"
            import gc

            gc.collect()
    finally:
        buffer.end()
        ended.set_result(None)
    assert "This waits behind the stream." not in voice.sent


def _pace(*chunks: bytes, gaps: tuple[float, ...] = ()) -> tuple[list[int], list[float]]:
    """The frames ``paced`` makes of ``chunks`` (the source sleeps ``gaps[i]`` after chunk i),
    and when each went out."""

    import time

    from kedi.agent_adapter.adapters.pydantic.realtime import paced

    async def run() -> tuple[list[int], list[float]]:
        async def source() -> Any:
            for index, chunk in enumerate(chunks):
                yield chunk
                await asyncio.sleep(gaps[index] if index < len(gaps) else 0.0)

        started = time.monotonic()
        frames, times = [], []
        async for frame in paced(source(), rate=16000):
            frames.append(len(frame))
            times.append(time.monotonic() - started)
        return frames, times

    return asyncio.run(run())


FRAME = b"\x10\x00" * 320  # 20 ms at 16 kHz.


def test_recorded_audio_goes_out_no_faster_than_it_plays() -> None:
    # 0.2 s of audio in 20 ms frames takes 0.2 s (its last frame starts at 0.2 s, less one frame);
    # the odd end is its own frame.
    frames, times = _pace(b"\x10\x00" * 3300)
    assert frames == [640] * 10 + [200] and 0.18 <= times[-1] < 0.26


def test_late_wake_ups_are_made_up_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep = asyncio.sleep

    async def late(delay: float, *args: Any, **kwargs: Any) -> Any:
        return await sleep(delay + 0.005, *args, **kwargs)  # Every wake-up 5 ms late.

    monkeypatch.setattr(asyncio, "sleep", late)
    # A second of audio still takes a second: each late wake-up is made up by the next frame.
    frames, times = _pace(FRAME * 50)
    assert len(frames) == 50 and times[-1] < 1.06


def test_a_source_that_falls_behind_is_not_caught_up_with_a_burst() -> None:
    # One frame, a pause, then five at once: the five take their 80 ms of schedule, not a burst.
    # (One gap alone may be short: the schedule makes up a late wake-up with the next frame.)
    frames, times = _pace(FRAME, FRAME * 5, gaps=(0.15,))
    assert frames == [640] * 6
    assert times[-1] - times[1] >= 0.075


@pytest.fixture
def real_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from kedi.agent_adapter.adapters.pydantic import realtime as kedi_realtime

    monkeypatch.setattr(kedi_realtime, "PACE", 1.0)


def test_interrupt_after_the_reply_keeps_input_waiting_behind_the_silence(
    voice: FakeRealtimeModel, real_time: None
) -> None:
    from kedi.media import Audio

    seen: list[str] = []
    clip = Audio.from_bytes(_wav(0.1, rate=24000), "audio/wav")

    def done() -> bool:
        return "Hi" in voice.sent and seen.count("text: Hello there.") >= 3

    source = """> session [call]: voice:
  >> <<clip>>
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete" and seen.count("turn_complete") == 1`:
    > send: call:
      >> And also this
    > interrupt: call:
      >> Hi
  > if: `event.kind == "turn_complete" and done()`:
    > close: call
> close [result]: call
= `[turn.text for turn in result.transcript if turn.speaker == "user"]`
"""
    # The clip's reply ends while its closing silence still goes out: no reply is under way, so
    # `> interrupt` gives its input as `> send` does, after the input that waits.
    users = _run(source, seen=seen, globals={"clip": clip, "done": done})
    assert "interrupted" not in seen
    assert voice.sent.index("And also this") < voice.sent.index("Hi")
    assert users[-2:] == ["And also this", "Hi"]


def test_interrupt_during_a_clip_discards_what_it_sent(
    voice: FakeRealtimeModel, real_time: None
) -> None:
    from kedi.media import Audio

    voice._profile = {**(voice._profile or {}), "supports_manual_turn_control": True}
    seen: list[str] = []
    clip = Audio.from_bytes(_wav(1.0, rate=24000), "audio/wav")
    source = """> session [call]: voice:
  >> <<clip>>
`__import__("time").sleep(0.3)`
> interrupt: call:
  >> Hi
> loop [event]: `call`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete"`:
    > close: call
= done
"""
    assert _run(source, seen=seen, globals={"clip": clip}) == "done"
    kinds = [type(item).__name__ for item in voice.sent]
    # The clip was cut part-way, what it sent was discarded, and then the interrupt's input went.
    assert seen[0] == "interrupted" and seen[-2:] == ["text: Hello there.", "turn_complete"]
    assert kinds.index("ClearAudio") < voice.sent.index("Hi")
    assert voice.heard[0] < 48000
