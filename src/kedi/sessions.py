"""Sessions: open-ended exchanges with a model (#248).

``> session [call]: profile:`` opens a session with one template, its opening input. ``> send``
gives it more input, ``> interrupt`` cuts its running turn short and gives new input, a
``> loop`` over the handle reads its events, and ``> close [result]: call`` ends it and binds a
:class:`SessionResult`.

A text session runs each input as one turn through Kedi's ordinary call path, in a
conversation of its own: the profile's model, tools, budget, usage and hooks apply as for any
call. Its events are consumed once, as a live source's are: a later ``> loop`` continues where
the last one stopped. The loop ends when the session ends.
"""

from __future__ import annotations

import contextvars
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from .agent_profile import AgentProfile
    from .core.runtime import KediRuntime

__all__ = [
    "KediSession",
    "SessionClosed",
    "SessionEvent",
    "SessionOwner",
    "SessionBackend",
    "SessionLog",
    "SessionResult",
    "SessionTurn",
    "TextTurns",
]

SessionEventKind = Literal[
    "speech", "text", "transcript", "tool_call", "turn_complete", "interrupted", "error"
]


@dataclass(frozen=True, slots=True)
class SessionEvent:
    """One thing that happened in a session.

    ``text`` carries the model's text for a turn; ``turn_complete`` ends a turn;
    ``interrupted`` says a turn was cut short; ``error`` carries what went wrong in a turn,
    after which the session stays open. Realtime sessions add ``speech`` (``audio`` and the
    words so far in ``transcript``), ``transcript`` (what the user said) and ``tool_call``.
    """

    kind: SessionEventKind
    text: str | None = None
    transcript: str | None = None
    audio: Any = None
    tool: str | None = None
    error: str | None = None

    def __str__(self) -> str:
        detail = self.text or self.transcript or self.tool or self.error
        return f"{self.kind}: {detail}" if detail else self.kind


@dataclass(frozen=True, slots=True)
class SessionTurn:
    """What one side said in a session."""

    speaker: Literal["user", "model"]
    text: str


@dataclass(frozen=True, slots=True)
class SessionResult:
    """A closed session: what was said, in order, and the model's last text (``None`` when it
    said nothing). Both are fields, so a playground worker's Python reads them too."""

    transcript: tuple[SessionTurn, ...]
    text: str | None

    @classmethod
    def of(cls, transcript: tuple[SessionTurn, ...]) -> SessionResult:
        last = next((turn.text for turn in reversed(transcript) if turn.speaker == "model"), None)
        return cls(transcript, last)


class SessionClosed(RuntimeError):
    """Input reached a session after it had closed."""


_END = object()
_CLOSE = object()
# How often an idle wait for events checks whether the program was interrupted.
_POLL_SECONDS = 0.05
_TURN_KEY = "__kedi_session_turn"


class SessionBackend(Protocol):
    """What runs a session's turns: text turns on Kedi's call path, or a realtime model."""

    def send(self, text: str, *, interrupt: bool) -> None:
        """Take ``text`` as the next turn; ``interrupt`` cuts the running turn short first and
        drops input waiting behind it."""

    def stop(self) -> None:
        """Cut a running turn short and take no more input; return without waiting."""

    def join(self) -> None:
        """Wait until the session's work has ended."""


class SessionLog:
    """What happened in a session, shared by its handle and its backend: the events, consumed
    once; what each side said; and whether, and why, it ended."""

    def __init__(self) -> None:
        self.events: queue.Queue[Any] = queue.Queue()
        self.lock = threading.Lock()
        self.closed = False
        self.failure: BaseException | None = None
        self._transcript: list[SessionTurn] = []

    def emit(self, event: SessionEvent) -> None:
        self.events.put(event)

    def say(self, speaker: Literal["user", "model"], text: str) -> None:
        with self.lock:
            self._transcript.append(SessionTurn(speaker, text))

    def fail(self, exc: BaseException) -> None:
        """Something outside the session ended it (an interrupted program): the program sees
        ``exc`` when the session's events end. The backend stops itself."""

        with self.lock:
            self.failure = exc
            self.closed = True
        self.events.put(_END)

    def result(self) -> SessionResult:
        with self.lock:
            return SessionResult.of(tuple(self._transcript))


class KediSession:
    """The handle ``> session [call]`` binds: ``> send``, ``> interrupt`` and ``> close`` reach
    its backend, and a ``> loop`` over it reads its events."""

    def __init__(self, name: str, log: SessionLog, backend: SessionBackend) -> None:
        self.name = name
        self._log = log
        self._backend = backend

    def chunks(self) -> Iterator[SessionEvent]:
        """The session's events as they happen, until it ends. Each event is read once.

        The wait ends when the program is interrupted, also while the session is idle. A
        session that failed raises its failure when its events end.
        """

        from .agent_adapter.cancellation import check_run_cancelled

        events = self._log.events
        while True:
            try:
                event = events.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                check_run_cancelled()
                continue
            if event is _END:
                events.put(_END)  # A later loop ends at once too.
                self.raise_failure()
                return
            yield event

    def raise_failure(self) -> None:
        """Raise what ended the session, if something outside it did (an interruption)."""

        with self._log.lock:
            failure = self._log.failure
        if failure is not None:
            raise failure

    def send(self, text: str, *, interrupt: bool = False) -> None:
        """Give the session ``text`` as its next turn; ``interrupt`` cuts the running turn
        short first."""

        if self.closed:
            raise SessionClosed(f"Session {self.name!r} is closed")
        self._backend.send(text, interrupt=interrupt)

    def close(self) -> SessionResult:
        """End the session now; a running turn is cut short. Closing again gives the result."""

        with self._log.lock:
            first, self._log.closed = not self._log.closed, True
        if first:
            self._backend.stop()
        self._backend.join()
        self._log.events.put(_END)
        return self._log.result()

    @property
    def closed(self) -> bool:
        with self._log.lock:
            return self._log.closed


class TextTurns:
    """A text session's backend: each input is one turn of Kedi's ordinary call path, in the
    session's own conversation.

    In the parallel engine the turns run on a thread of the session's own, so a ``> loop`` reads
    events while the model answers. In the sequential engine each turn runs where its input is
    given, and its events wait for the loop.
    """

    def __init__(
        self, rt: KediRuntime, name: str, profile: AgentProfile, log: SessionLog, *, parallel: bool
    ) -> None:
        from .agent_adapter.conversation import ConversationState
        from .core.scopes import ProcessingScope

        self._rt = rt
        self._profile = profile
        self._log = log
        self._parallel = parallel
        self._conversation = ConversationState(artifacts=rt.artifacts)
        # Turns register their work here, not with the program's drain: the session waits for
        # each turn itself, and a turn cut short is no failure of the program.
        self._scope = ProcessingScope(
            dict(rt._procedures), [dict(types) for types in rt._type_env_stack]
        )
        self._inputs: queue.Queue[Any] = queue.Queue()
        self._turn: Any = None  # The running turn's cancellation.
        self._context = contextvars.copy_context()
        self._worker: threading.Thread | None = None
        if parallel:
            self._worker = threading.Thread(
                target=self._context.run,
                args=(self._serve,),
                name=f"kedi-session-{name}",
                daemon=True,
            )
            self._worker.start()

    def send(self, text: str, *, interrupt: bool) -> None:
        with self._log.lock:
            if interrupt:
                # New input replaces what was waiting, and the running turn stops.
                _drain(self._inputs)
                if self._turn is not None:
                    self._turn.cancel()
        if self._parallel:
            self._inputs.put(text)
        else:
            self._context.run(self._take_turn, text)

    def stop(self) -> None:
        with self._log.lock:
            if self._turn is not None:
                self._turn.cancel()
        self._inputs.put(_CLOSE)

    def join(self) -> None:
        if self._worker is not None:
            self._worker.join()

    def _serve(self) -> None:
        while (text := self._inputs.get()) is not _CLOSE:
            self._take_turn(text)

    def _take_turn(self, text: str) -> None:
        from .agent_adapter.cancellation import RunCancellation, RunCancelled, use_run_cancellation
        from .agent_profile import block_agent_profile_scope
        from .core.conversation import session_conversation
        from .promise import KediPromise

        cancellation = RunCancellation()
        with self._log.lock:
            if self._log.closed:
                return
            self._turn = cancellation
        self._log.say("user", text)
        token = self._rt._processing_scope.set(self._scope)
        try:
            with (
                block_agent_profile_scope(self._profile),
                session_conversation(self._conversation),
                use_run_cancellation(cancellation),
            ):
                view = self._rt._invoke_text_parts([text], [], {}, capture_key=_TURN_KEY)[_TURN_KEY]
                answer = view.resolve() if isinstance(view, KediPromise) else view
        except BaseException as exc:  # noqa: BLE001 - a turn's failure is the session's event.
            if cancellation.cancelled:
                # Cut short by `> interrupt` or `> close`.
                self._log.emit(SessionEvent("interrupted"))
            elif _caused_by(exc, RunCancelled):
                # The program was interrupted: the session ends, and the program sees why.
                self._log.fail(exc)
                self._inputs.put(_CLOSE)
            else:
                # What went wrong, without the Kedi stack trace the call wraps it in.
                original = getattr(exc, "original", None)
                cause = original if isinstance(original, BaseException) else exc
                self._log.emit(SessionEvent("error", error=f"{type(cause).__name__}: {cause}"))
        else:
            self._log.say("model", str(answer))
            self._log.emit(SessionEvent("text", text=str(answer)))
            self._log.emit(SessionEvent("turn_complete"))
        finally:
            self._rt._processing_scope.reset(token)
            with self._rt._outstanding_lock:
                self._rt._outstanding.pop(self._scope.work_owner, None)
            with self._log.lock:
                self._turn = None


def _drain(inputs: queue.Queue[Any]) -> None:
    """Drop the inputs waiting in ``inputs``. An open session's queue never holds its close:
    the session is marked closed, under the same lock, before the close is queued."""

    while True:
        try:
            inputs.get_nowait()
        except queue.Empty:
            return


def _caused_by(exc: BaseException, kind: type[BaseException]) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, kind):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def require_session_support(adapter: Any) -> None:
    """A text session's turns form a conversation, so its adapter must keep one, as
    ``> history: enabled`` needs."""

    from .agent_adapter.conversation import SupportsConversationState
    from .errors import KediExecutionError

    if not (
        adapter.capabilities.supports("stateful_history")
        and isinstance(adapter, SupportsConversationState)
    ):
        raise KediExecutionError(
            f"Adapter {adapter.shortname!r} cannot hold a session: a session's turns are a "
            "conversation, and the adapter does not support stateful history"
        )


class SessionOwner:
    """The sessions one invocation opened. When the invocation ends, a session the program did
    not close is closed (its running turn cut short) and the invocation fails, as an unawaited
    ``> task`` does."""

    def __init__(self) -> None:
        self._sessions: list[KediSession] = []
        self._lock = threading.Lock()

    def add(self, session: KediSession) -> None:
        with self._lock:
            self._sessions.append(session)

    def close(self, primary_error: BaseException | None) -> None:
        with self._lock:
            sessions, self._sessions = self._sessions, []
        open_names = [session.name for session in sessions if not session.closed]
        for session in sessions:
            session.close()
        if open_names and primary_error is None:
            from .errors import KediExecutionError

            raise KediExecutionError(
                f"Session {', '.join(repr(name) for name in open_names)} was not closed: end a "
                "session with > close"
            )
