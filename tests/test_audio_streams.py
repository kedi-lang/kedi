"""Speech streams (#356): ``[speech: Stream[Audio]] <<`` publishes audio while the model speaks."""

from __future__ import annotations

import asyncio
import contextlib
import io
import threading
import wave
from collections.abc import AsyncIterator, Mapping
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.profiles import ModelProfile

from kedi.agent_adapter import PydanticAdapter
from kedi.agent_adapter.adapters import LangChainAdapter
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.media import Audio
from kedi.realtime.streams import AudioChunk
from tests.mock_adapter import MockAdapter

PCM = [b"\x01\x02\x03", b"\x04", b"\x05\x06\x07"]  # odd sizes, as fal's network chunks come
SPOKEN = "> import: media\n[speech: Stream[Audio]] << Read this aloud.\n"
LOOPED = SPOKEN + "> loop [chunk]: `speech`:\n  `heard(chunk)`\n= `speech`\n"


class Throttled(Exception):
    status_code = 429


class _Speaker:
    """Streams ``pieces``; with ``gate``, the second piece waits until a reader heard the first."""

    def __init__(
        self,
        pieces: list[Any],
        *,
        gate: threading.Event | None = None,
        audio_format: str = "pcm16",
        rate: int = 24000,
    ) -> None:
        self.pieces = pieces
        self.gate = gate
        self.format = audio_format
        self.rate = rate
        self.received: list[tuple[str, str | None, dict[str, Any]]] = []
        self.closed = False

    async def stream(
        self, prompt: str, *, instructions: str | None, settings: Mapping[str, Any]
    ) -> AsyncIterator[AudioChunk]:
        self.received.append((prompt, instructions, dict(settings)))
        try:
            for index, piece in enumerate(self.pieces):
                if index == 1 and self.gate is not None:
                    if not await asyncio.to_thread(self.gate.wait, 10):
                        raise AssertionError("the first chunk was not heard while streaming")
                if isinstance(piece, BaseException):
                    raise piece
                if isinstance(piece, AudioChunk):
                    yield piece
                else:
                    yield AudioChunk(piece, self.rate, self.format)  # type: ignore[arg-type]
        finally:
            self.closed = True


class StreamingSpeechModel(Model):
    """A Pydantic AI model that speaks through a request and streams through Kedi's method."""

    kedi_speech = True

    def __init__(self, speaker: _Speaker) -> None:
        super().__init__(profile=ModelProfile(supports_tools=False))
        self.speaker = speaker
        self.requests = 0

    @property
    def model_name(self) -> str:
        return "tts"

    @property
    def system(self) -> str:
        return "fake"

    async def request(self, messages: Any, model_settings: Any, model_request_parameters: Any):
        self.requests += 1
        return ModelResponse(parts=[TextPart("a request, not a stream")])

    def kedi_speech_stream(self, prompt: str, **kwargs: Any) -> AsyncIterator[AudioChunk]:
        return self.speaker.stream(prompt, **kwargs)


class StreamingChatSpeech(BaseChatModel):
    """A LangChain chat model that speaks, and streams through Kedi's method."""

    profile: Any = {"audio_outputs": True, "tool_calling": False}
    speaker: Any = None

    @property
    def _llm_type(self) -> str:
        return "streaming-speech"

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="not a stream"))])

    def kedi_speech_stream(self, prompt: str, **kwargs: Any) -> AsyncIterator[AudioChunk]:
        return self.speaker.stream(prompt, **kwargs)


def _adapter(kind: str, speaker: _Speaker) -> Any:
    if kind == "pydantic":
        return PydanticAdapter(StreamingSpeechModel(speaker))
    return LangChainAdapter(StreamingChatSpeech(speaker=speaker))


def _run(source: str, adapter: Any, *, mode: str = "agent", **options: Any) -> Any:
    selected = {"agent": adapter} if mode == "agent" else {"adapter": adapter}
    return compile_program(parse_program(source), **selected, **options).run_main()


def _wav(audio: Audio) -> tuple[int, int, int, bytes]:
    with wave.open(io.BytesIO(audio.data)) as reader:
        frames = reader.readframes(reader.getnframes())
        return reader.getnchannels(), reader.getsampwidth(), reader.getframerate(), frames


@pytest.mark.parametrize("kind", ["pydantic", "langchain"])
@pytest.mark.parametrize("mode", ["agent", "direct"])
def test_speech_streams_in_whole_samples_while_the_model_speaks(kind: str, mode: str) -> None:
    gate = threading.Event()
    speaker = _Speaker(PCM, gate=gate)
    heard: list[AudioChunk] = []

    def hear(chunk: AudioChunk) -> None:
        heard.append(chunk)
        gate.set()

    value = _run(LOOPED, _adapter(kind, speaker), mode=mode, runtime_globals={"heard": hear})
    # Each chunk holds whole samples: the odd byte waits for the next chunk; the last is dropped.
    assert [chunk.data for chunk in heard] == [b"\x01\x02", b"\x03\x04", b"\x05\x06"]
    assert {(chunk.sample_rate, chunk.format) for chunk in heard} == {(24000, "pcm16")}
    assert isinstance(value, Audio) and value.media_type == "audio/wav"
    assert _wav(value) == (1, 2, 24000, b"\x01\x02\x03\x04\x05\x06")
    assert speaker.received == [("Read this aloud.", None, {})] and speaker.closed


def test_the_voice_setting_reaches_the_stream() -> None:
    speaker = _Speaker(PCM)
    source = "> settings:\n  voice: nova\n" + SPOKEN + "= `speech`\n"
    _run(source, _adapter("pydantic", speaker))
    assert speaker.received[0][2]["voice"] == "nova"


def test_mp3_streams_as_opaque_slices_and_joins_into_one_file() -> None:
    speaker = _Speaker([b"ID3", b"\xff\xfb", b"\x90"], audio_format="mp3", rate=44100)
    heard: list[AudioChunk] = []
    value = _run(LOOPED, _adapter("pydantic", speaker), runtime_globals={"heard": heard.append})
    assert [chunk.data for chunk in heard] == [b"ID3", b"\xff\xfb", b"\x90"]
    assert value.media_type == "audio/mpeg" and value.data == b"ID3\xff\xfb\x90"


def test_a_stream_that_changes_format_fails() -> None:
    speaker = _Speaker(
        [AudioChunk(b"\x01\x02", 24000, "pcm16"), AudioChunk(b"\x03", 16000, "pcm16")]
    )
    with pytest.raises(
        KediExecutionError, match="changed from pcm16 at 24000 Hz to pcm16 at 16000"
    ):
        _run(SPOKEN + "= `speech`\n", _adapter("pydantic", speaker))
    assert speaker.closed


def test_a_stream_with_no_speech_fails() -> None:
    with pytest.raises(KediExecutionError, match="streamed no speech"):
        _run(SPOKEN + "= `speech`\n", _adapter("pydantic", _Speaker([b"\x01"])))


@pytest.mark.parametrize("kind", ["pydantic", "langchain"])
def test_a_failure_after_the_first_chunk_is_not_retried_and_closes_the_stream(kind: str) -> None:
    speaker = _Speaker([b"\x01\x02", Throttled("busy")])
    heard: list[AudioChunk] = []
    with pytest.raises(KediExecutionError, match="failed after its first chunk"):
        _run(LOOPED, _adapter(kind, speaker), runtime_globals={"heard": heard.append})
    assert [chunk.data for chunk in heard] == [b"\x01\x02"]
    assert len(speaker.received) == 1 and speaker.closed


def test_the_request_counts_once_against_the_budget() -> None:
    source = (
        "> budget:\n  request_limit: 1\n"
        + SPOKEN
        + "[again: Stream[Audio]] << Once more.\n= `again`\n"
    )
    with pytest.raises(KediExecutionError, match="request"):
        _run(source, _adapter("pydantic", _Speaker([b"\x01\x02"])))


def test_show_displays_the_speech_once_it_ends_without_printing_bytes() -> None:
    out = io.StringIO()
    source = SPOKEN + "> show: `speech`\n= `speech`\n"
    with contextlib.redirect_stdout(out):
        _run(source, _adapter("pydantic", _Speaker(PCM)))
    printed = out.getvalue()
    assert printed.count("\n") == 1 and "\\x" not in printed and "AudioChunk" not in printed


def test_a_chunk_shows_its_size_not_its_bytes() -> None:
    chunk = AudioChunk(b"\x00" * 4800, 24000, "pcm16")
    assert repr(chunk) == str(chunk) == "AudioChunk(4800 bytes, pcm16, 24000 Hz)"


@pytest.mark.parametrize("kind", ["pydantic", "langchain"])
def test_a_model_without_the_stream_method_is_refused_before_any_request(kind: str) -> None:
    from tests.fixtures.kedi_fake_models import SpeechModel

    speech = SpeechModel("tts")
    adapter = (
        PydanticAdapter(speech) if kind == "pydantic" else LangChainAdapter(_PlainChatSpeech())
    )
    with pytest.raises(KediExecutionError, match="cannot stream speech"):
        _run(SPOKEN + "= `speech`\n", adapter)
    assert speech.received == []


class _PlainChatSpeech(BaseChatModel):
    profile: Any = {"audio_outputs": True, "tool_calling": False}

    @property
    def _llm_type(self) -> str:
        return "plain-speech"

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any):
        raise AssertionError("no request may be sent")


def test_an_adapter_without_audio_deltas_is_refused_before_any_request() -> None:
    with pytest.raises(KediExecutionError, match="does not stream speech"):
        _run(SPOKEN + "= `speech`\n", MockAdapter(default_model="mock"))


def test_attachments_make_the_model_name_an_audio_which_does_not_stream() -> None:
    source = (
        "> import: media\n[clip: Audio] = `Audio.from_bytes(b'RIFF', 'audio/wav')`\n"
        "[speech: Stream[Audio]] << Repeat <<clip>>.\n= `speech`\n"
    )
    with pytest.raises(KediExecutionError, match="name an audio instead"):
        _run(source, _adapter("pydantic", _Speaker(PCM)))


# ------------------------------------------------------------------------------------ telemetry

PYDANTIC_NATIVE = {"pydantic": frozenset({"run_agent", "chat", "call_tool"})}
LANGCHAIN_NATIVE = {"langchain": frozenset({"chat", "direct_chat"})}


class _AudioChatModel(BaseChatModel):
    """A LangChain audio chat model: its reply is speech, as Gemini TTS answers."""

    profile: Any = {"audio_outputs": True, "tool_calling": False}

    @property
    def _llm_type(self) -> str:
        return "audio-chat"

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any):
        import base64

        block = {
            "type": "audio",
            "base64": base64.b64encode(b"RIFF").decode(),
            "mime_type": "audio/wav",
        }
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=[block]))])


def _traced(
    source: str, adapter: Any, owners: dict[str, frozenset[str]], mode: str
) -> tuple[int, int]:
    from tests.telemetry_helpers import RecordingTelemetryBackend, installed_recording_backend

    backend = RecordingTelemetryBackend(native_span_owners=owners)
    with installed_recording_backend(backend):
        _run(source, adapter, mode=mode)
    spans = backend.finished_spans
    return (
        sum(span.operation == "run_agent" for span in spans),
        sum(span.operation == "chat" for span in spans),
    )


@pytest.mark.parametrize("mode", ["agent", "direct"])
@pytest.mark.parametrize("streamed", [False, True])
def test_pydantic_speech_is_traced_by_kedi_where_its_spans_are_claimed(
    mode: str, streamed: bool
) -> None:
    # Pydantic AI's instrumentation never sees speech: it runs outside any agent run.
    from tests.fixtures.kedi_fake_models import SpeechModel

    model: Any = StreamingSpeechModel(_Speaker(PCM)) if streamed else SpeechModel("tts")
    capture = "Stream[Audio]" if streamed else "Audio"
    source = f"> import: media\n[speech: {capture}] << Read this aloud.\n= `speech`\n"
    assert _traced(source, PydanticAdapter(model), PYDANTIC_NATIVE, mode) == (1, 1)


@pytest.mark.parametrize("mode", ["agent", "direct"])
def test_langchain_speech_is_traced_once_by_whoever_sees_it(mode: str) -> None:
    plain = "> import: media\n[speech: Audio] << Read this aloud.\n= `speech`\n"
    # LangChain's callbacks see an audio chat model's reply, so the claim stands.
    assert _traced(plain, LangChainAdapter(_AudioChatModel()), LANGCHAIN_NATIVE, mode) == (1, 0)
    # A streamed reply runs through the model's own method, which no callback sees.
    streamed = LangChainAdapter(StreamingChatSpeech(speaker=_Speaker(PCM)))
    assert _traced(SPOKEN + "= `speech`\n", streamed, LANGCHAIN_NATIVE, mode) == (1, 1)


# --------------------------------------------------------------------------------------- editor


def test_the_editor_accepts_a_speech_stream() -> None:
    from kedi.lsp.features import diagnostics as lsp_diagnostics

    source = "> adapter: pydantic\n" + SPOKEN + "= `speech`\n"
    assert lsp_diagnostics.compute_diagnostics(source, "speech.kedi") == []


def test_the_editor_reports_an_adapter_without_audio_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from kedi.lsp.features import capability_state
    from kedi.lsp.features import diagnostics as lsp_diagnostics

    capabilities = capability_state.adapter_capabilities("pydantic")
    monkeypatch.setattr(
        capability_state,
        "adapter_capabilities",
        lambda _shortname: replace(capabilities, supports_audio_deltas=False),
    )
    diagnostics = lsp_diagnostics.compute_diagnostics(
        "> adapter: pydantic\n" + SPOKEN + "= `speech`\n", "speech.kedi"
    )
    assert [(d.code, "streamed speech" in d.message) for d in diagnostics] == [
        ("K-ADAPTER-CAPABILITY", True)
    ]


def test_python_in_the_editor_reads_the_speech_and_its_chunks() -> None:
    from kedi.lsp.python_virtual.document import compute_python_virtual_document

    text = compute_python_virtual_document(LOOPED, "speech.kedi")["text"]
    assert "speech: Audio = cast(Audio" in text
    assert "cast(Iterable[__kedi_AudioChunk]" in text
