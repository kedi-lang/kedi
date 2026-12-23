"""Streams: captures that publish chunks before their value (#249).

``[answer: Stream[Commentary]] << ...`` binds a :class:`KediStream`. Like every capture it is a
promise of the call's value: ``<answer>`` and every other ordinary read wait for that value.
``> show:`` and ``> loop`` read its chunks instead, as they arrive and from the first one, however
many readers there are. A stream has exactly one end: the call's value, or its error.

``[speech: Stream[Audio]] <<`` streams speech as :class:`AudioChunk` values while the model speaks
(#356); its value is the joined :class:`~kedi.media.Audio`.

``[report: Stream[Report]] <<``, for a type with fields, streams a :class:`StreamSnapshot` each
time fields of the output finish (#250); its value is the ``Report``.
"""

from __future__ import annotations

import io
import threading
import typing
import wave
from collections.abc import AsyncIterator, Callable, Generator, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from kedi.promise import DependentFuture, KediPromise

if typing.TYPE_CHECKING:
    from kedi.agent_adapter.meta import AdapterCapability
    from kedi.media import Audio
    from kedi.realtime.sessions import KediSession

__all__ = [
    "AudioChunk",
    "AudioFormat",
    "Commentary",
    "DeltaSink",
    "FieldNotStreamed",
    "FieldSink",
    "KediStream",
    "Stream",
    "StreamBuffer",
    "StreamInterrupted",
    "StreamSnapshot",
    "audio_delta_sink",
    "audio_stream_requested",
    "capture_stream_kind",
    "fields_delta_sink",
    "named_session",
    "named_stream",
    "output_fields",
    "publish_speech",
    "publish_stream",
    "require_stream_capability",
    "is_stream_type",
    "shown_stream",
    "stream_chunk_type",
    "stream_started",
    "streams",
    "text_delta_sink",
]

T = TypeVar("T")


class Stream(Generic[T]):
    """``Stream[T]`` as a capture type: the call publishes chunks before its value.

    ``Stream[Commentary]`` streams what an agent says while it works; ``Stream[str]`` streams the
    raw visible text the provider sends. Either way the value is the final answer, a ``str``.
    ``Stream[Audio]`` streams speech as :class:`AudioChunk` values; its value is the ``Audio``.
    ``Stream[Report]``, for a type with fields, streams :class:`StreamSnapshot` values; its
    value is the ``Report``.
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


StreamKind = typing.Literal["commentary", "text", "audio", "fields"]

# Each stream kind: the adapter capability it needs, and what that capability publishes.
_STREAM_CAPABILITIES: dict[str, tuple[AdapterCapability, str]] = {
    "commentary": ("stream_events", "its commentary"),
    "text": ("text_deltas", "raw text"),
    "audio": ("audio_deltas", "speech"),
    "fields": ("partial_outputs", "the fields of a typed output"),
}


def capture_stream_kind(output_type: Any) -> StreamKind | None:
    """What a capture type streams: ``Stream[Commentary]``, ``Stream[str]``, ``Stream[Audio]``,
    or ``Stream[Report]`` for a type with fields; ``None`` for a type that is not a stream."""

    from kedi.media import Audio

    if not is_stream_type(output_type):
        return None
    chunk = stream_chunk_type(output_type)
    if chunk is Commentary:
        return "commentary"
    if chunk is str:
        return "text"
    if chunk is Audio:
        return "audio"
    if chunk is not None and output_fields(chunk):
        return "fields"
    raise TypeError(
        f"Stream[{_type_name(chunk)}] is not a stream: Stream[Commentary] streams what an agent "
        "says while it works, Stream[str] the raw text it sends, Stream[Audio] the speech a "
        "model produces, and Stream[Report] the fields of a type with fields as they finish"
    )


def streams(adapter: Any, kind: StreamKind) -> bool:
    """Whether ``adapter`` can publish this kind of stream."""

    from kedi.agent_adapter.meta import adapter_supports

    capability, _ = _STREAM_CAPABILITIES[kind]
    return adapter_supports(adapter, capability)


def require_stream_capability(adapter: Any, kind: StreamKind, chunk: Any) -> None:
    """Refuse, before any model request, an adapter that cannot publish this kind of stream."""

    if streams(adapter, kind):
        return
    from kedi.agent_adapter.telemetry import adapter_shortname

    _, published = _STREAM_CAPABILITIES[kind]
    shortname = adapter_shortname(adapter)
    raise ValueError(
        f"Adapter {shortname!r} does not stream {published}, so it cannot run a "
        f"Stream[{_type_name(chunk)}] capture"
    )


def _type_name(chunk: Any) -> str:
    return getattr(chunk, "__name__", None) or str(chunk or "...")


def output_fields(output_type: Any) -> dict[str, tuple[str, Any]]:
    """A typed output's top-level fields, each by the name its JSON uses: the attribute that
    holds it, and what validates it. Empty for a type without fields, such as ``int``.

    A Pydantic model's field validates with its annotation and constraints; a dataclass's or a
    ``TypedDict``'s with its annotation. Validators of the whole model run on the value.
    """

    import dataclasses

    import typing_extensions
    from pydantic import BaseModel, TypeAdapter

    if isinstance(output_type, type) and issubclass(output_type, BaseModel):
        fields: dict[str, tuple[str, Any]] = {}
        for name, info in output_type.model_fields.items():
            key = info.validation_alias if isinstance(info.validation_alias, str) else None
            # The annotation with its constraints, such as ``max_length``.
            fields[key or info.alias or name] = (name, TypeAdapter(info.rebuild_annotation()))
        return fields
    if (isinstance(output_type, type) and dataclasses.is_dataclass(output_type)) or (
        typing_extensions.is_typeddict(output_type)
    ):
        hints = typing.get_type_hints(output_type, include_extras=True)
        names = (
            [field.name for field in dataclasses.fields(output_type)]
            if dataclasses.is_dataclass(output_type)
            else list(hints)
        )
        return {name: (name, TypeAdapter(_field_type(hints[name]))) for name in names}
    return {}


def _field_type(hint: Any) -> Any:
    """A ``TypedDict`` key's type without ``Required`` or ``NotRequired``, which only say
    whether the key may be left out."""

    import typing_extensions

    while typing.get_origin(hint) in (typing_extensions.Required, typing_extensions.NotRequired):
        hint = typing.get_args(hint)[0]
    return hint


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
        self._message_ended = False

    def owns(self, run_id: str) -> bool:
        """Whether ``run_id`` is one of the call's own runs, rather than a child's."""

        return run_id in self._own

    def publish(self, run_id: str, delta: str | AudioChunk) -> None:
        if delta and run_id in self._own:
            if self._message_ended and self._buffer.started and isinstance(delta, str):
                # The model's next message, after a tool call: its text starts on a new line.
                self._buffer.publish("\n")
            self._message_ended = False
            self._buffer.publish(delta)

    def end_message(self, run_id: str) -> None:
        """The model's message in ``run_id`` ended with a tool call; text after it is another
        message's."""

        if run_id in self._own:
            self._message_ended = True

    @property
    def started(self) -> bool:
        return self._buffer.started


class FieldNotStreamed(LookupError):
    """A field a ``Stream[Report]`` snapshot names, but that has not finished streaming yet."""


class StreamSnapshot:
    """The fields of a ``Stream[Report]`` call's output that have finished streaming so far.

    A finished field reads as an attribute, with the value it has in the call's value. A field
    still streaming raises :class:`FieldNotStreamed`; a name the type does not have raises
    ``AttributeError``. ``str()`` gives the fields this snapshot added, one ``name: value`` line
    each, so ``> show:`` prints every field once, as it finishes.
    """

    __slots__ = ("_added", "_names", "_type", "_values")

    def __init__(
        self, type_name: str, names: tuple[str, ...], values: dict[str, Any], added: tuple[str, ...]
    ) -> None:
        self._type = type_name
        self._names = names
        self._values = values
        self._added = added

    def __getattr__(self, name: str) -> Any:
        if name in self._values:
            return self._values[name]
        self._check(name)
        raise FieldNotStreamed(f"{self._type}.{name} has not finished streaming yet")

    def is_ready(self, name: str) -> bool:
        """Whether ``name`` has finished streaming."""

        self._check(name)
        return name in self._values

    def ready_fields(self) -> tuple[str, ...]:
        """The fields that have finished, in the order they finished."""

        return tuple(self._values)

    def _check(self, name: str) -> None:
        if name not in self._names:
            raise AttributeError(f"{self._type} has no field {name!r}")

    def __str__(self) -> str:
        return "\n".join(f"{name}: {self._values[name]}" for name in self._added)

    def __repr__(self) -> str:
        ready = ", ".join(f"{name}={value!r}" for name, value in self._values.items())
        return f"StreamSnapshot({self._type}: {ready})"


_WHITESPACE = " \t\r\n"


class _ClosedFields:
    """The top-level fields of a JSON object whose values have closed, as its text arrives.

    A value closes when a ``,`` or the object's ``}`` follows it outside any string or nested
    value, so a trailing number such as ``{"n": 12`` has not closed yet. Each closed field is
    reported once, its value decoded from JSON; a value that does not decode is skipped.
    """

    def __init__(self) -> None:
        self._text = ""
        self._at = 0
        self._state = "start"
        self._key_start = 0
        self._key = ""
        self._value_start = 0
        self._depth = 0
        self._in_string = False
        self._escaped = False

    def feed(self, text: str) -> list[tuple[str, Any]]:
        """Read more of the object; return the fields that closed in it, in order."""

        import json

        self._text += text
        closed: list[tuple[str, Any]] = []
        while self._at < len(self._text) and self._state not in ("done", "invalid"):
            char = self._text[self._at]
            state = self._state
            if state == "start":
                if char == "{":
                    self._state = "key"
                elif char not in _WHITESPACE:
                    self._state = "invalid"
            elif state == "key":
                if char == '"':
                    self._state, self._key_start = "in_key", self._at
                    self._in_string, self._escaped = True, False
                elif char == "}":
                    self._state = "done"
                elif char not in _WHITESPACE + ",":
                    self._state = "invalid"
            elif state == "in_key":
                if self._closes_string(char):
                    self._key = json.loads(self._text[self._key_start : self._at + 1])
                    self._state = "colon"
            elif state == "colon":
                if char == ":":
                    self._state = "value"
                elif char not in _WHITESPACE:
                    self._state = "invalid"
            elif state == "value":
                if char not in _WHITESPACE:
                    self._state, self._value_start, self._depth = "in_value", self._at, 0
                    self._in_string = False
                    continue  # Read this character again, as the value's first.
            elif self._in_string:
                self._closes_string(char)
            elif char == '"':
                self._in_string, self._escaped = True, False
            elif char in "[{":
                self._depth += 1
            elif char in "]}" and self._depth > 0:
                self._depth -= 1
            elif char in ",}" and self._depth == 0:
                try:
                    closed.append((self._key, json.loads(self._text[self._value_start : self._at])))
                except ValueError:
                    pass
                self._state = "key" if char == "," else "done"
            self._at += 1
        return closed

    def _closes_string(self, char: str) -> bool:
        """Read one character inside a string; return whether it closed the string."""

        if self._escaped:
            self._escaped = False
        elif char == "\\":
            self._escaped = True
        elif char == '"':
            self._in_string = False
            return True
        return False


class FieldSink(DeltaSink):
    """Where an adapter publishes a ``Stream[Report]`` call's output as the model writes it.

    The adapter feeds the output's JSON text; each top-level field whose value has closed and
    validates against its type settles, and a :class:`StreamSnapshot` with the newly settled
    fields is published. The first settlement of a field wins: an output correction, a second
    output call, starts a new object but never changes a settled field.
    """

    def __init__(
        self,
        buffer: StreamBuffer,
        own: set[str],
        output_type: Any,
        *,
        fields: dict[str, tuple[str, Any]] | None = None,
        on_settle: Callable[[str, Any], None] | None = None,
    ) -> None:
        super().__init__(buffer, own, "fields")
        self._output_type = output_type
        self._fields = output_fields(output_type) if fields is None else fields
        # Told each field as it settles, outside the sink's lock (``early_fields``).
        self._on_settle = on_settle
        self._names = tuple(name for name, _ in self._fields.values())
        self._settled: dict[str, Any] = {}
        self._object: _ClosedFields | None = None
        self._lock = threading.Lock()

    def begin_output(self) -> None:
        """An output call starts: its arguments, or its JSON text, are read from the start.

        Only the call's own requests feed the sink: an agent run's capability exists only for
        the call's own runs (:func:`fields_delta_sink`), and a direct request is the call's.
        """

        with self._lock:
            self._object = _ClosedFields()

    def feed_output(self, text: str) -> None:
        """Read more of the current output call's JSON text."""

        from pydantic import ValidationError

        if not text:
            return
        with self._lock:
            if self._object is None:
                return
            added: list[str] = []
            for key, raw in self._object.feed(text):
                if key not in self._fields:
                    continue
                name, validator = self._fields[key]
                if name in self._settled:
                    continue
                try:
                    self._settled[name] = validator.validate_python(raw)
                except ValidationError:
                    continue  # The whole output's validation reports it.
                added.append(name)
            if added:
                self._publish(dict(self._settled), tuple(added))
            settled = [(name, self._settled[name]) for name in added]
        if self._on_settle is not None:
            for name, value in settled:
                self._on_settle(name, value)

    def streamed(self) -> dict[str, Any]:
        """The fields that have settled, with their values."""

        with self._lock:
            return dict(self._settled)

    def settle(self, value: Any) -> Any:
        """The call's value: ``value``, with every field that streamed as it streamed.

        Then the last snapshot, with every field, is published, so a reader always ends with
        the value's fields.
        """

        with self._lock:
            if any(_field_value(value, name) != v for name, v in self._settled.items()):
                value = self._with_streamed(value)
            values = dict(self._settled)  # The order the fields finished in.
            for name in self._names:
                if (field := _field_value(value, name)) is not _MISSING:
                    values[name] = field
            added = tuple(name for name in values if name not in self._settled)
            self._settled = values
            if added:
                self._publish(dict(values), added)
        return value

    def _with_streamed(self, value: Any) -> Any:
        """``value`` with each settled field put back, validated whole again."""

        from pydantic import BaseModel, TypeAdapter

        streamed = {
            key: self._fields[key][1].dump_python(self._settled[name], mode="json")
            for key, (name, _) in self._fields.items()
            if name in self._settled
        }
        if isinstance(value, BaseModel):
            dumped = value.model_dump(mode="json", by_alias=True)
            return type(value).model_validate({**dumped, **streamed})
        adapter = TypeAdapter(self._output_type)
        return adapter.validate_python({**adapter.dump_python(value, mode="json"), **streamed})

    def _publish(self, values: dict[str, Any], added: tuple[str, ...]) -> None:
        self._buffer.publish(
            StreamSnapshot(_type_name(self._output_type), self._names, values, added)
        )


_MISSING = object()


def _field_value(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name, _MISSING)
    return getattr(value, name, _MISSING)


_DELTA_SINK: ContextVar[DeltaSink | None] = ContextVar("kedi_delta_sink", default=None)


def stream_started() -> bool:
    """Whether the ``Stream[str]`` or ``Stream[Audio]`` call owning the current run has published
    a chunk: the model request can no longer be retried, since readers have already seen it."""

    from kedi.agent_adapter.events import current_agent_run_identity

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


def fields_delta_sink(run_id: str | None) -> FieldSink | None:
    """The sink for ``run_id``'s output fields, when a ``Stream[Report]`` call owns that run."""

    sink = _owning_sink(run_id, "fields")
    return sink if isinstance(sink, FieldSink) else None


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

    from kedi.media import Audio, MediaError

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
def publish_stream(
    buffer: StreamBuffer,
    kind: StreamKind,
    chunk: Any = None,
    *,
    fields: dict[str, tuple[str, Any]] | None = None,
    on_settle: Callable[[str, Any], None] | None = None,
) -> Generator[DeltaSink | None, None, None]:
    """Publish the stream of the call made in this scope to ``buffer``: its own runs' (a retry
    starts another), never its children's. ``commentary`` publishes completed messages;
    ``text`` publishes raw visible text deltas, through :func:`text_delta_sink`.

    ``audio`` publishes speech through :func:`audio_delta_sink` and :func:`publish_speech`.
    ``fields`` publishes the fields of ``chunk``, the typed output, through
    :func:`fields_delta_sink`; the sink it yields settles the call's value. ``fields`` and
    ``on_settle`` give a template's own fields and resolve each as it settles
    (``early_fields``).

    After the first chunk, a failure Kedi would retry becomes :class:`StreamInterrupted`, which
    it does not; any other failure keeps its own type.
    """
    from kedi.agent_adapter.events import AgentRunStateEvent, AgentStreamEvent, tap_agent_events
    from kedi.engine import RetryPolicy

    own: set[str] = set()
    children: set[str] = set()

    def take(event: AgentStreamEvent) -> None:
        if isinstance(event, AgentRunStateEvent):
            if event.state == "started":
                parent = event.parent_run_id
                (children if parent in own or parent in children else own).add(event.run_id)
        elif kind == "commentary" and event.phase == "commentary" and event.run_id in own:
            buffer.publish(Commentary(event.content))

    sink = (
        None
        if kind == "commentary"
        else FieldSink(buffer, own, chunk, fields=fields, on_settle=on_settle)
        if kind == "fields"
        else DeltaSink(buffer, own, kind)
    )
    token = _DELTA_SINK.set(sink)
    try:
        with tap_agent_events(take):
            try:
                yield sink
            except Exception as exc:
                if not buffer.started or not RetryPolicy().is_retryable(exc):
                    raise
                raise StreamInterrupted(f"The stream failed after its first chunk: {exc}") from exc
    finally:
        _DELTA_SINK.reset(token)


def named_stream(rt: Any, code: str, env: dict[str, Any]) -> KediStream | None:
    """The stream a backtick names, as in ``> show: `answer```: read without waiting for it."""

    value = _named_value(rt, code, env)
    return value if isinstance(value, KediStream) else None


def named_session(rt: Any, code: str, env: dict[str, Any]) -> KediSession | None:
    """The session a backtick names, as in ``> loop [event]: `call```: its events, read
    without waiting for it (#248)."""

    from kedi.realtime.sessions import KediSession

    value = _named_value(rt, code, env)
    return value if isinstance(value, KediSession) else None


def _named_value(rt: Any, code: str, env: dict[str, Any]) -> Any:
    """The value a sole name in a backtick binds, without waiting for it; ``None`` otherwise."""

    from kedi.lang.compiler.environment import raw_lookup_value

    name = code.strip()
    if not name.isidentifier():
        return None
    try:
        return raw_lookup_value(rt, name, env)
    except KeyError:
        return None


def shown_stream(rt: Any, segments: list[Any], env: dict[str, Any]) -> KediStream | None:
    """The stream ``> show:`` displays live: a sole backtick that names one."""

    from kedi.lang.ast import PythonExprNativeSegment, TextSegment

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

    def read(self, call: Future | None = None) -> Iterator[Any]:
        """Every chunk from the first, waiting for each one until the stream ends. ``call``: what
        writes it."""

        from kedi.engine import waiting

        more = DependentFuture(source=call)
        index = 0
        while True:
            with self._condition:
                while index >= len(self._chunks) and not self._ended:
                    with waiting(more):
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

        yield from self._buffer.read(self._future)
        self._future.result()

    def __repr__(self) -> str:
        state = "ended" if self._future.done() else "streaming"
        return f"<KediStream key={self._key!r} {state}>"
