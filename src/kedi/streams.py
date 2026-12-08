"""Streams: captures that publish chunks before their value (#249).

``[answer: Stream[Commentary]] << ...`` binds a :class:`KediStream`. Like every capture it is a
promise of the call's value: ``<answer>`` and every other ordinary read wait for that value.
``> show:`` and ``> loop`` read its chunks instead, as they arrive and from the first one, however
many readers there are. A stream has exactly one end: the call's value, or its error.

``[speech: Stream[Audio]] <<`` streams speech as :class:`AudioChunk` values while the model speaks
(#356); its value is the joined :class:`~kedi.media.Audio`.
"""

from __future__ import annotations

import io
import threading
import typing
import wave
from collections.abc import AsyncIterator, Generator, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .promise import KediPromise

if typing.TYPE_CHECKING:
    from .agent_adapter.meta import AdapterCapability
    from .media import Audio

__all__ = [
    "AudioChunk",
    "AudioFormat",
    "Commentary",
    "DeltaSink",
    "KediStream",
    "Stream",
    "StreamBuffer",
    "StreamInterrupted",
    "audio_delta_sink",
    "audio_stream_requested",
    "capture_stream_kind",
    "named_stream",
    "publish_speech",
    "publish_stream",
    "require_stream_capability",
    "is_stream_type",
    "shown_stream",
    "stream_chunk_type",
    "stream_started",
    "text_delta_sink",
]

T = TypeVar("T")


class Stream(Generic[T]):
    """``Stream[T]`` as a capture type: the call publishes chunks of ``T`` before its value.

    ``Stream[Commentary]`` streams what an agent says while it works; ``Stream[str]`` streams the
    raw visible text the provider sends. Either way the value is the final answer, a ``str``.
    ``Stream[Audio]`` streams speech as :class:`AudioChunk` values; its value is the ``Audio``.
    """


@dataclass(frozen=True, slots=True)
class Commentary:
    """One completed message an agent says while it works, before its final answer."""

    text: str

    def __str__(self) -> str:
        return self.text


AudioFormat = typing.Literal["pcm16", "mp3"]
"""``pcm16``: signed 16-bit little-endian mono PCM, no header. ``mp3``: a slice of an MP3 stream."""

_SAMPLE_WIDTH = {"pcm16": 2}


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """A piece of the speech a ``Stream[Audio]`` call streams while the model speaks.

    ``pcm16`` data holds whole samples at ``sample_rate``, with no WAV header, so chunks play as
    they arrive and join by concatenation. ``mp3`` data is an opaque slice of an MP3 stream.
    """

    data: bytes
    sample_rate: int
    format: AudioFormat

    def __repr__(self) -> str:
        return f"AudioChunk({len(self.data)} bytes, {self.format}, {self.sample_rate} Hz)"

    __str__ = __repr__


def stream_chunk_type(output_type: Any) -> Any | None:
    """The chunk type of a ``Stream[T]`` capture type, or ``None`` for any other type."""

    if typing.get_origin(output_type) is Stream:
        return typing.get_args(output_type)[0]
    return None


def is_stream_type(output_type: Any) -> bool:
    return output_type is Stream or stream_chunk_type(output_type) is not None


StreamKind = typing.Literal["commentary", "text", "audio"]

# Each stream kind: the adapter capability it needs, what that capability publishes, and the
# capture type's argument.
_STREAM_CAPABILITIES: dict[str, tuple[AdapterCapability, str, str]] = {
    "commentary": ("stream_events", "its commentary", "Commentary"),
    "text": ("text_deltas", "raw text", "str"),
    "audio": ("audio_deltas", "speech", "Audio"),
}


def capture_stream_kind(output_type: Any) -> StreamKind | None:
    """What a capture type streams: ``Stream[Commentary]``, ``Stream[str]`` or ``Stream[Audio]``;
    ``None`` for a type that is not a stream. Structured streams come later."""

    from .media import Audio

    if not is_stream_type(output_type):
        return None
    chunk = stream_chunk_type(output_type)
    if chunk is Commentary:
        return "commentary"
    if chunk is str:
        return "text"
    if chunk is Audio:
        return "audio"
    raise TypeError(
        f"Stream[{getattr(chunk, '__name__', chunk or '...')}] is not available yet: "
        "Stream[Commentary] streams what an agent says while it works, Stream[str] the raw "
        "text it sends, and Stream[Audio] the speech a model produces"
    )


def require_stream_capability(adapter: Any, kind: StreamKind) -> None:
    """Refuse, before any model request, an adapter that cannot publish this kind of stream."""

    from .agent_adapter.meta import AdapterCapabilities

    capability, published, chunk = _STREAM_CAPABILITIES[kind]
    capabilities = getattr(adapter, "capabilities", None)
    if isinstance(capabilities, AdapterCapabilities) and capabilities.supports(capability):
        return
    shortname = getattr(adapter, "shortname", type(adapter).__name__)
    raise ValueError(
        f"Adapter {shortname!r} does not stream {published}, so it cannot run a "
        f"Stream[{chunk}] capture"
    )


class StreamInterrupted(RuntimeError):
    """A call failed, with an error Kedi would retry, after its stream published a chunk. Kedi
    does not restart such a call, since its readers have already seen that chunk."""


class DeltaSink:
    """Where an adapter publishes the deltas of a ``Stream[str]`` or ``Stream[Audio]`` call's own
    runs: raw visible text, or :class:`AudioChunk` values through :func:`publish_speech`."""

    def __init__(self, buffer: StreamBuffer, own: set[str], kind: StreamKind) -> None:
        self._buffer = buffer
        self._own = own
        self.kind = kind

    def owns(self, run_id: str) -> bool:
        """Whether ``run_id`` is one of the call's own runs, rather than a child's."""

        return run_id in self._own

    def publish(self, run_id: str, delta: str | AudioChunk) -> None:
        if delta and run_id in self._own:
            self._buffer.publish(delta)

    @property
    def started(self) -> bool:
        return self._buffer.started


_DELTA_SINK: ContextVar[DeltaSink | None] = ContextVar("kedi_delta_sink", default=None)


def stream_started() -> bool:
    """Whether the ``Stream[str]`` or ``Stream[Audio]`` call owning the current run has published
    a chunk: the model request can no longer be retried, since readers have already seen it."""

    from .agent_adapter.events import current_agent_run_identity

    identity = current_agent_run_identity()
    sink = _DELTA_SINK.get()
    return sink is not None and identity is not None and sink.owns(identity.run_id) and sink.started


def audio_stream_requested() -> bool:
    """Whether the call in progress is a ``Stream[Audio]`` call, so its speech streams."""

    sink = _DELTA_SINK.get()
    return sink is not None and sink.kind == "audio"


def text_delta_sink(run_id: str | None) -> DeltaSink | None:
    """The sink for ``run_id``'s raw text, when a ``Stream[str]`` call owns that run. An adapter
    streams its model requests only then; every other call keeps its ordinary requests."""

    return _owning_sink(run_id, "text")


def audio_delta_sink(run_id: str | None) -> DeltaSink | None:
    """The sink for ``run_id``'s speech, when a ``Stream[Audio]`` call owns that run."""

    return _owning_sink(run_id, "audio")


def _owning_sink(run_id: str | None, kind: StreamKind) -> DeltaSink | None:
    sink = _DELTA_SINK.get()
    if sink is None or sink.kind != kind or run_id is None or not sink.owns(run_id):
        return None
    return sink


async def publish_speech(chunks: AsyncIterator[AudioChunk], sink: DeltaSink, run_id: str) -> Audio:
    """Publish speech as it streams and return it joined.

    Chunks may come in any size; PCM is published in whole samples, the remainder carried to the
    next chunk, so each published chunk plays on its own. A partial sample at the end is
    dropped. The format and sample rate must stay the same throughout.
    """

    from .media import Audio, MediaError

    published: list[bytes] = []
    first: AudioChunk | None = None
    remainder = b""
    async for chunk in chunks:
        if first is None:
            first = chunk
        elif (chunk.format, chunk.sample_rate) != (first.format, first.sample_rate):
            raise MediaError(
                f"The speech changed from {first.format} at {first.sample_rate} Hz to "
                f"{chunk.format} at {chunk.sample_rate} Hz while it streamed"
            )
        data = remainder + chunk.data
        width = _SAMPLE_WIDTH.get(chunk.format, 1)
        cut = len(data) - len(data) % width
        data, remainder = data[:cut], data[cut:]
        if data:
            published.append(data)
            sink.publish(run_id, AudioChunk(data, chunk.sample_rate, chunk.format))
    if first is None or not published:
        raise MediaError("The model streamed no speech")
    if first.format == "mp3":
        return Audio.from_bytes(b"".join(published), "audio/mpeg")
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(_SAMPLE_WIDTH[first.format])
        writer.setframerate(first.sample_rate)
        writer.writeframes(b"".join(published))
    return Audio.from_bytes(output.getvalue(), "audio/wav")


@contextmanager
def publish_stream(buffer: StreamBuffer, kind: StreamKind) -> Generator[None, None, None]:
    """Publish the stream of the call made in this scope to ``buffer``: its own runs' (a retry
    starts another), never its children's. ``commentary`` publishes completed messages;
    ``text`` publishes raw visible text deltas, through :func:`text_delta_sink`.

    ``audio`` publishes speech through :func:`audio_delta_sink` and :func:`publish_speech`.

    After the first chunk, a failure Kedi would retry becomes :class:`StreamInterrupted`, which
    it does not; any other failure keeps its own type.
    """
    from .agent_adapter.events import AgentRunStateEvent, AgentStreamEvent, tap_agent_events
    from .engine import RetryPolicy

    own: set[str] = set()
    children: set[str] = set()

    def take(event: AgentStreamEvent) -> None:
        if isinstance(event, AgentRunStateEvent):
            if event.state == "started":
                parent = event.parent_run_id
                (children if parent in own or parent in children else own).add(event.run_id)
        elif kind == "commentary" and event.phase == "commentary" and event.run_id in own:
            buffer.publish(Commentary(event.content))

    token = _DELTA_SINK.set(None if kind == "commentary" else DeltaSink(buffer, own, kind))
    try:
        with tap_agent_events(take):
            try:
                yield
            except Exception as exc:
                if not buffer.started or not RetryPolicy().is_retryable(exc):
                    raise
                raise StreamInterrupted(f"The stream failed after its first chunk: {exc}") from exc
    finally:
        _DELTA_SINK.reset(token)


def named_stream(rt: Any, code: str, env: dict[str, Any]) -> KediStream | None:
    """The stream a backtick names, as in ``> show: `answer```: read without waiting for it."""

    from .lang.compiler.environment import raw_lookup_value

    name = code.strip()
    if not name.isidentifier():
        return None
    try:
        value = raw_lookup_value(rt, name, env)
    except KeyError:
        return None
    return value if isinstance(value, KediStream) else None


def shown_stream(rt: Any, segments: list[Any], env: dict[str, Any]) -> KediStream | None:
    """The stream ``> show:`` displays live: a sole backtick that names one."""

    from .lang.ast import PythonExprNativeSegment, TextSegment

    shown = [s for s in segments if not (isinstance(s, TextSegment) and not s.text.strip())]
    if len(shown) != 1 or not isinstance(shown[0], PythonExprNativeSegment):
        return None
    return named_stream(rt, shown[0].code, env)


_END = object()


class StreamBuffer:
    """A stream's chunks in arrival order, kept for every reader, with exactly one end."""

    def __init__(self) -> None:
        self._chunks: list[Any] = []
        self._condition = threading.Condition()
        self._ended = False

    def publish(self, chunk: Any) -> None:
        with self._condition:
            if self._ended:  # pragma: no cover - a producer outliving its call is a bug upstream
                return
            self._chunks.append(chunk)
            self._condition.notify_all()

    @property
    def started(self) -> bool:
        """Whether a chunk was published: the call can no longer be restarted."""

        with self._condition:
            return bool(self._chunks)

    def end(self) -> None:
        with self._condition:
            self._ended = True
            self._condition.notify_all()

    def read(self) -> Iterator[Any]:
        """Every chunk from the first, waiting for each one until the stream ends."""

        index = 0
        while True:
            with self._condition:
                while index >= len(self._chunks) and not self._ended:
                    self._condition.wait()
                chunk = self._chunks[index] if index < len(self._chunks) else _END
            if chunk is _END:
                return
            index += 1
            yield chunk


class KediStream(KediPromise):
    """A capture whose call publishes chunks before its value.

    It is a :class:`KediPromise` of the call's value, so it flows through the program as any
    capture does. The stream ends when the call's ``Future`` does.
    """

    __slots__ = ("_buffer", "kind")

    def __init__(
        self, future: Future, key: str | None, buffer: StreamBuffer, kind: StreamKind
    ) -> None:
        super().__init__(future, key)
        self._buffer = buffer
        self.kind = kind
        future.add_done_callback(lambda _: buffer.end())

    def chunks(self) -> Iterator[Any]:
        """Every chunk from the first, as it arrives; then the call's error, if it failed."""

        yield from self._buffer.read()
        self._future.result()

    def __repr__(self) -> str:
        state = "ended" if self._future.done() else "streaming"
        return f"<KediStream key={self._key!r} {state}>"
