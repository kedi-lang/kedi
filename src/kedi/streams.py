"""Streams: captures that publish chunks before their value (#249).

``[answer: Stream[Commentary]] << ...`` binds a :class:`KediStream`. Like every capture it is a
promise of the call's value: ``<answer>`` and every other ordinary read wait for that value.
``> show:`` and ``> loop`` read its chunks instead, as they arrive and from the first one, however
many readers there are. A stream has exactly one end: the call's value, or its error.
"""

from __future__ import annotations

import threading
import typing
from collections.abc import Generator, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .promise import KediPromise

if typing.TYPE_CHECKING:
    from .agent_adapter.meta import AdapterCapability

__all__ = [
    "Commentary",
    "KediStream",
    "Stream",
    "StreamBuffer",
    "StreamInterrupted",
    "TextDeltaSink",
    "capture_stream_kind",
    "named_stream",
    "publish_stream",
    "require_stream_capability",
    "is_stream_type",
    "shown_stream",
    "stream_chunk_type",
    "text_delta_sink",
]

T = TypeVar("T")


class Stream(Generic[T]):
    """``Stream[T]`` as a capture type: the call publishes chunks of ``T`` before its value.

    ``Stream[Commentary]`` streams what an agent says while it works; ``Stream[str]`` streams the
    raw visible text the provider sends. Either way the value is the final answer, a ``str``.
    """


@dataclass(frozen=True, slots=True)
class Commentary:
    """One completed message an agent says while it works, before its final answer."""

    text: str

    def __str__(self) -> str:
        return self.text


def stream_chunk_type(output_type: Any) -> Any | None:
    """The chunk type of a ``Stream[T]`` capture type, or ``None`` for any other type."""

    if typing.get_origin(output_type) is Stream:
        return typing.get_args(output_type)[0]
    return None


def is_stream_type(output_type: Any) -> bool:
    return output_type is Stream or stream_chunk_type(output_type) is not None


StreamKind = typing.Literal["commentary", "text"]

# Each stream kind, the adapter capability it needs and what that capability publishes.
_STREAM_CAPABILITIES: dict[str, tuple[AdapterCapability, str]] = {
    "commentary": ("stream_events", "its commentary"),
    "text": ("text_deltas", "raw text"),
}


def capture_stream_kind(output_type: Any) -> StreamKind | None:
    """What a capture type streams: ``Stream[Commentary]`` or ``Stream[str]``; ``None`` for a
    type that is not a stream. Structured streams come later."""

    if not is_stream_type(output_type):
        return None
    chunk = stream_chunk_type(output_type)
    if chunk is Commentary:
        return "commentary"
    if chunk is str:
        return "text"
    raise TypeError(
        f"Stream[{getattr(chunk, '__name__', chunk or '...')}] is not available yet: "
        "Stream[Commentary] streams what an agent says while it works, and Stream[str] the "
        "raw text it sends"
    )


def require_stream_capability(adapter: Any, kind: StreamKind) -> None:
    """Refuse, before any model request, an adapter that cannot publish this kind of stream."""

    from .agent_adapter.meta import AdapterCapabilities

    capability, published = _STREAM_CAPABILITIES[kind]
    capabilities = getattr(adapter, "capabilities", None)
    if isinstance(capabilities, AdapterCapabilities) and capabilities.supports(capability):
        return
    shortname = getattr(adapter, "shortname", type(adapter).__name__)
    chunk = "Commentary" if kind == "commentary" else "str"
    raise ValueError(
        f"Adapter {shortname!r} does not stream {published}, so it cannot run a "
        f"Stream[{chunk}] capture"
    )


class StreamInterrupted(RuntimeError):
    """A call failed, with an error Kedi would retry, after its stream published a chunk. Kedi
    does not restart such a call, since its readers have already seen that chunk."""


class TextDeltaSink:
    """Where an adapter publishes the raw visible text of a ``Stream[str]`` call's own runs."""

    def __init__(self, buffer: StreamBuffer, own: set[str]) -> None:
        self._buffer = buffer
        self._own = own

    def owns(self, run_id: str) -> bool:
        """Whether ``run_id`` is one of the call's own runs, rather than a child's."""

        return run_id in self._own

    def publish(self, run_id: str, text: str) -> None:
        if text and run_id in self._own:
            self._buffer.publish(text)

    def publish_direct(self, text: str) -> None:
        """Publish the text of the call's own direct request."""
        if text:
            self._buffer.publish(text)

    @property
    def started(self) -> bool:
        return self._buffer.started


_TEXT_SINK: ContextVar[TextDeltaSink | None] = ContextVar("kedi_text_delta_sink", default=None)


def text_stream_started() -> bool:
    """Whether the ``Stream[str]`` call owning the current run has published a chunk: the model
    request can no longer be retried, since readers have already seen its text."""

    from .agent_adapter.events import current_agent_run_identity

    identity = current_agent_run_identity()
    sink = text_delta_sink(None if identity is None else identity.run_id)
    return sink is not None and sink.started


def direct_text_sink() -> TextDeltaSink | None:
    """The sink of the ``Stream[str]`` call that makes a direct request (#172): the request is
    the call's own, with no run or child of its own."""

    return _TEXT_SINK.get()


def text_delta_sink(run_id: str | None) -> TextDeltaSink | None:
    """The sink for ``run_id``'s raw text, when a ``Stream[str]`` call owns that run. An adapter
    streams its model requests only then; every other call keeps its ordinary requests."""

    sink = _TEXT_SINK.get()
    if sink is None or run_id is None or not sink.owns(run_id):
        return None
    return sink


@contextmanager
def publish_stream(buffer: StreamBuffer, kind: StreamKind) -> Generator[None, None, None]:
    """Publish the stream of the call made in this scope to ``buffer``: its own runs' (a retry
    starts another), never its children's. ``commentary`` publishes completed messages;
    ``text`` publishes raw visible text deltas, through :func:`text_delta_sink`.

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

    token = _TEXT_SINK.set(TextDeltaSink(buffer, own) if kind == "text" else None)
    try:
        with tap_agent_events(take):
            try:
                yield
            except Exception as exc:
                if not buffer.started or not RetryPolicy().is_retryable(exc):
                    raise
                raise StreamInterrupted(f"The stream failed after its first chunk: {exc}") from exc
    finally:
        _TEXT_SINK.reset(token)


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

    __slots__ = ("_buffer",)

    def __init__(self, future: Future, key: str | None, buffer: StreamBuffer) -> None:
        super().__init__(future, key)
        self._buffer = buffer
        future.add_done_callback(lambda _: buffer.end())

    def chunks(self) -> Iterator[Any]:
        """Every chunk from the first, as it arrives; then the call's error, if it failed."""

        yield from self._buffer.read()
        self._future.result()

    def __repr__(self) -> str:
        state = "ended" if self._future.done() else "streaming"
        return f"<KediStream key={self._key!r} {state}>"
