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
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .promise import KediPromise

__all__ = [
    "Commentary",
    "KediStream",
    "Stream",
    "StreamBuffer",
    "StreamInterrupted",
    "commentary_stream",
    "named_stream",
    "publish_commentary",
    "require_stream_events",
    "is_stream_type",
    "shown_stream",
    "stream_chunk_type",
]

T = TypeVar("T")


class Stream(Generic[T]):
    """``Stream[T]`` as a capture type: the call publishes chunks of ``T`` before its value.

    ``Stream[Commentary]`` streams what an agent says while it works; its value is the final
    answer, a ``str``.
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


def commentary_stream(output_type: Any) -> bool:
    """Whether a capture type asks for ``Stream[Commentary]``; other streams come later."""

    if not is_stream_type(output_type):
        return False
    chunk = stream_chunk_type(output_type)
    if chunk is not Commentary:
        raise TypeError(
            f"Stream[{getattr(chunk, '__name__', chunk or '...')}] is not available yet: "
            "Stream[Commentary] streams what an agent says while it works"
        )
    return True


def require_stream_events(adapter: Any) -> None:
    """Refuse, before any model request, an adapter that does not publish its commentary."""

    from .agent_adapter.meta import AdapterCapabilities

    capabilities = getattr(adapter, "capabilities", None)
    if isinstance(capabilities, AdapterCapabilities) and capabilities.supports("stream_events"):
        return
    shortname = getattr(adapter, "shortname", type(adapter).__name__)
    raise ValueError(
        f"Adapter {shortname!r} does not stream its commentary, so it cannot run a "
        "Stream[Commentary] capture"
    )


class StreamInterrupted(RuntimeError):
    """A call failed, with an error Kedi would retry, after its stream published a chunk. Kedi
    does not restart such a call, since its readers have already seen that chunk."""


@contextmanager
def publish_commentary(buffer: StreamBuffer) -> Generator[None, None, None]:
    """Publish the commentary of the call made in this scope to ``buffer``: its own runs' (a
    retry starts another), never its children's.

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
        elif event.phase == "commentary" and event.run_id in own:
            buffer.publish(Commentary(event.content))

    with tap_agent_events(take):
        try:
            yield
        except Exception as exc:
            if not buffer.started or not RetryPolicy().is_retryable(exc):
                raise
            raise StreamInterrupted(f"The stream failed after its first chunk: {exc}") from exc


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
