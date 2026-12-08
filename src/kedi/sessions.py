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
import copy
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

SessionEventKind = Literal["speech", "text", "tool_call", "turn_complete", "interrupted", "error"]


@dataclass(frozen=True, slots=True)
class SessionEvent:
    """One thing that happened in a session.

    ``text`` carries the model's text for a turn; ``turn_complete`` ends a turn;
    ``interrupted`` says a turn was cut short; ``error`` carries what went wrong in a turn,
    after which the session stays open. Realtime sessions add ``speech`` (an ``audio`` chunk of
    the model's voice, or the next words of what it says in ``transcript``) and ``tool_call``
    (the model called ``tool``).
    """

    kind: SessionEventKind
    text: str | None = None
    transcript: str | None = None
    audio: Any = None
    tool: str | None = None
    error: str | None = None

    def __str__(self) -> str:
        detail = self.text or self.transcript or self.tool or self.error or self.audio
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
            self.raise_failure()  # A session something else ended says why.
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
        from .agent_adapter.cancellation import (
            RunCancellation,
            current_run_cancellations,
            use_run_cancellation,
        )
        from .agent_profile import block_agent_profile_scope
        from .core.conversation import session_conversation
        from .promise import KediPromise

        program = current_run_cancellations()  # The program's own: an interruption of it.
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
            if any(owner.cancelled for owner in program):
                # The program was interrupted: the session ends, and the program sees why.
                self._log.fail(exc)
                self._inputs.put(_CLOSE)
            elif cancellation.cancelled:
                # Cut short by `> interrupt` or `> close`.
                self._log.emit(SessionEvent("interrupted"))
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


class RealtimeTurns:
    """A realtime session's backend: one realtime connection for the session's life, on the
    invocation's event loop (docs/EVENT_LOOPS.md).

    One task owns the connection: it enters and leaves the adapter's realtime session, reads
    its events from the start, and takes the program's input as commands. Text input is a turn
    the model answers as speech; the model's tools run as in an agent run of the profile.
    """

    def __init__(
        self, rt: KediRuntime, name: str, profile: AgentProfile, log: SessionLog, adapter: Any
    ) -> None:
        import asyncio
        from concurrent.futures import Future

        from .agent_adapter.execution import _resolve_deadline, _shared_execution_loop
        from .errors import KediExecutionError

        left_out = [
            directive
            for directive, used in (
                ("> output:", profile.output_type is not None),
                ("> codemode:", bool(getattr(profile.codemode, "enabled", profile.codemode))),
                ("> fallback:", bool(profile.fallback_models)),
            )
            if used
        ]
        if left_out:
            raise KediExecutionError(
                f"Session {name!r} cannot use {', '.join(left_out)}: a realtime session answers "
                "turns without an agent run"
            )
        loop = _shared_execution_loop()
        # Every statement runs in an invocation, and Kedi code on a loop's own thread gets a
        # loop of its own (docs/EVENT_LOOPS.md), so this loop runs and is never blocked here.
        assert loop is not None
        self._loop = loop
        self._log = log
        self._profile = profile
        self._adapter = adapter
        self._tools = rt._resolve_agent_tool_specs(profile, adapter)
        self._commands: asyncio.Queue[Any] = asyncio.Queue()
        # Replies asked for and not yet ended, and how many of them, the oldest, were cut short:
        # a cut reply's turn end can arrive after the next input went out.
        self._replies = 0
        self._cuts = 0
        self._said: list[str] = []  # What the model has said in the reply it is giving.
        self._interruptible = False
        self._prompt_chars = 0
        opened: Future[None] = Future()
        # The caller's context (profile, budget, cancellation) reaches the task.
        self._owner = asyncio.run_coroutine_threadsafe(_resolve_deadline(self._own(opened)), loop)
        opened.result()

    # ------------------------------------------------------------------ the program's side

    def send(self, text: str, *, interrupt: bool) -> None:
        from .errors import KediExecutionError

        if interrupt and not self._interruptible:
            raise KediExecutionError(
                f"Model {self._profile.model} cannot be interrupted: `> interrupt` needs a "
                "realtime model that supports interruption; use `> send`"
            )
        self._command((text, interrupt))

    def stop(self) -> None:
        self._command(_CLOSE)

    def join(self) -> None:
        from concurrent.futures import CancelledError, wait

        wait([self._owner])
        try:
            self._owner.result()
        except (CancelledError, Exception):  # noqa: BLE001 - recorded in the log by _own.
            pass

    def _command(self, item: Any) -> None:
        self._loop.call_soon_threadsafe(self._commands.put_nowait, item)

    # ------------------------------------------------------------------ the owner task

    async def _own(self, opened: Any) -> None:
        import asyncio
        from contextlib import ExitStack

        from .agent_adapter.cancellation import RunCancelled, current_run_cancellations
        from .agent_profile import block_agent_profile_scope
        from .agent_profile.settings import speech_voice

        adapter = self._adapter  # Pydantic AI's: the adapter with sessions.
        try:
            with ExitStack() as scopes:
                scopes.enter_context(block_agent_profile_scope(self._profile))
                scopes.enter_context(adapter.profile_override(self._profile))
                scopes.enter_context(adapter.tool_scope())
                for spec in self._tools:
                    adapter.register_tool(spec)
                voice = speech_voice(self._profile.settings)
                async with adapter.open_realtime_session(voice=voice) as (
                    session,
                    usage,
                    submitted,
                ):
                    self._submitted = submitted
                    self._interruptible = bool(session.profile.get("supports_interruption"))
                    reader = asyncio.create_task(self._read(session, usage))
                    opened.set_result(None)
                    try:
                        while (command := await self._commands.get()) is not _CLOSE:
                            await self._take(session, *command)
                    finally:
                        if self._answering:
                            # Closed while the model was answering.
                            self._cut_reply()
                        reader.cancel()
                        await asyncio.gather(reader, return_exceptions=True)
                        _report_usage(usage, self._reported)
        except BaseException as exc:
            if not opened.done():
                opened.set_exception(exc)
            elif any(owner.cancelled for owner in current_run_cancellations()):
                # The program was interrupted: the session ends, and the program sees why.
                self._log.fail(RunCancelled("adapter execution was interrupted"))
            else:
                self._log.fail(exc)
            raise

    _reported: Any = None

    async def _take(self, session: Any, text: str, interrupt: bool) -> None:
        from .run_budget import admit_run_operation

        if interrupt and self._answering:
            # Cut before the interruption: what the cut reply still sends is not reported.
            self._cut_reply()
            await session.interrupt()
        # The reply is one model request for the run budget.
        admit_run_operation("request")
        text = await self._submitted(text)
        self._log.say("user", text)
        self._prompt_chars = len(text)
        self._replies += 1
        await session.send(text)

    @property
    def _answering(self) -> bool:
        """Whether the model is giving a reply that was not cut short."""

        return self._replies > self._cuts

    def _cut_reply(self) -> None:
        """The running reply is cut short: what the model said of it so far stays in the
        transcript, and nothing more of it is reported."""

        if self._said:
            self._log.say("model", "".join(self._said))
        self._said.clear()
        self._cuts += 1
        self._log.emit(SessionEvent("interrupted"))

    async def _read(self, session: Any, usage: Any) -> None:
        from contextlib import ExitStack

        from pydantic_ai.messages import (
            FunctionToolResultEvent,
            PartStartEvent,
            RealtimeSessionErrorEvent,
            RealtimeTurnCompleteEvent,
        )

        from .run_budget import admit_run_operation

        rate = session.audio_output_sample_rate
        continues = False  # A tool result went back: the model's next response continues.
        with ExitStack() as reply_span:
            reply: Any = None
            async for event in session:
                if reply is None and self._replies:
                    # Kedi traces each reply itself: it runs outside an agent run, where no
                    # native instrumentor sees it.
                    reply = reply_span.enter_context(self._reply_span())
                if isinstance(event, FunctionToolResultEvent):
                    continues = True
                elif continues and isinstance(event, PartStartEvent):
                    continues = False
                    try:
                        # A tool round's next response is a model request, as in an agent run.
                        admit_run_operation("request")
                    except BaseException as exc:
                        self._log.fail(exc)
                        self._commands.put_nowait(_CLOSE)
                        return
                # A provider error during a reply ends it, as a failed turn ends a text turn.
                ended = isinstance(event, RealtimeTurnCompleteEvent) or (
                    isinstance(event, RealtimeSessionErrorEvent) and self._answering
                )
                self._on_event(event, rate)
                if ended:
                    if isinstance(event, RealtimeTurnCompleteEvent):
                        self._cuts = max(0, self._cuts - 1)
                    self._replies = max(0, self._replies - 1)
                    gained, self._reported = _report_usage(usage, self._reported)
                    # A reply the model starts unasked, which none of the known models does,
                    # ends untraced.
                    if reply is not None:  # pragma: no branch
                        reply.observe(gained)
                        reply_span.close()
                        reply = None

    def _reply_span(self) -> Any:
        from .agent_adapter.telemetry import agent_call_span

        profile = self._profile
        return agent_call_span(
            self._adapter,
            profile_name=profile.name,
            call_kind="invoke",
            prompt_chars=self._prompt_chars,
            output_field_count=0,
            tool_count=len(self._tools),
            mcp_server_count=len(profile.mcp_servers),
            artifacts_enabled=bool(profile.artifacts and profile.artifacts.enabled),
            configured_model=profile.model,
            native=False,
        )

    def _on_event(self, event: Any, rate: int) -> None:
        """Report one event of the session as a SessionEvent."""

        from pydantic_ai.messages import (
            FunctionToolCallEvent,
            PartDeltaEvent,
            PartEndEvent,
            RealtimeSessionErrorEvent,
            RealtimeTurnCompleteEvent,
            SpeechPart,
            SpeechPartDelta,
            TextPart,
        )

        from .streams import AudioChunk

        if isinstance(event, PartDeltaEvent) and isinstance(event.delta, SpeechPartDelta):
            if self._cuts:
                return
            delta = event.delta
            if delta.transcript_delta:
                self._said.append(delta.transcript_delta)
                self._log.emit(SessionEvent("speech", transcript=delta.transcript_delta))
            if delta.audio_chunk:
                self._log.emit(
                    SessionEvent("speech", audio=AudioChunk(delta.audio_chunk, rate, "pcm16"))
                )
        elif isinstance(event, PartEndEvent) and isinstance(event.part, (SpeechPart, TextPart)):
            said = (
                event.part.transcript if isinstance(event.part, SpeechPart) else event.part.content
            )
            if said and not self._cuts:
                self._said.clear()
                self._log.say("model", said)
                self._log.emit(SessionEvent("text", text=said))
        elif isinstance(event, FunctionToolCallEvent):
            self._log.emit(SessionEvent("tool_call", tool=event.part.tool_name))
        elif isinstance(event, RealtimeTurnCompleteEvent) and not self._cuts:
            self._log.emit(SessionEvent("turn_complete"))
        elif isinstance(event, RealtimeSessionErrorEvent):
            self._log.emit(SessionEvent("error", error=event.message))


def _report_usage(usage: Any, reported: Any) -> tuple[Any, Any]:
    """Report what ``usage`` gained since ``reported`` (a copy of it); return what it gained and
    a new copy."""

    from .agent_adapter.invocation import InvocationUsage, report_invocation

    previous = reported if reported is not None else type(usage)()
    gained = InvocationUsage(
        requests=usage.requests - previous.requests,
        tool_calls=usage.tool_calls - previous.tool_calls,
        input_tokens=usage.input_tokens - previous.input_tokens,
        cache_read_tokens=usage.cache_read_tokens - previous.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens - previous.cache_write_tokens,
        output_tokens=usage.output_tokens - previous.output_tokens,
        total_tokens=usage.total_tokens - previous.total_tokens,
    )
    report_invocation(gained)
    return gained, copy.copy(usage)


def open_session_backend(
    rt: KediRuntime, name: str, profile: AgentProfile, log: SessionLog, adapter: Any
) -> SessionBackend:
    """The backend for a session with ``profile`` on ``adapter``: realtime when the profile's
    model is a realtime model, text turns otherwise. There is no fallback between them."""

    from .errors import KediExecutionError

    if session_is_realtime(profile.model):
        if not adapter.capabilities.supports("sessions"):
            raise KediExecutionError(
                f"Adapter {adapter.shortname!r} cannot hold a realtime session with "
                f"{profile.model}: realtime sessions run on Pydantic AI"
            )
        return RealtimeTurns(rt, name, profile, log, adapter)
    require_session_support(adapter)
    return TextTurns(rt, name, profile, log, parallel=bool(getattr(rt._engine, "parallel", False)))


def session_is_realtime(model: str | None) -> bool:
    """Whether a session with a profile whose ``> model:`` is ``model`` is a realtime session:
    the model is one Pydantic AI knows as a realtime model."""

    from .agent_adapter.adapters.pydantic.realtime import is_realtime_model

    return model is not None and is_realtime_model(model)


def _drain(inputs: queue.Queue[Any]) -> None:
    """Drop the inputs waiting in ``inputs``. An open session's queue never holds its close:
    the session is marked closed, under the same lock, before the close is queued."""

    while True:
        try:
            inputs.get_nowait()
        except queue.Empty:
            return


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
        if primary_error is not None:
            return
        for session in sessions:
            session.raise_failure()  # What ended a session the program did not close.
        if open_names:
            from .errors import KediExecutionError

            raise KediExecutionError(
                f"Session {', '.join(repr(name) for name in open_names)} was not closed: end a "
                "session with > close"
            )
