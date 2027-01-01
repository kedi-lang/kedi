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
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from kedi.agent_adapter.request.media import MediaSummary
    from kedi.agent_profile import AgentProfile
    from kedi.core.runtime import KediRuntime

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
    after which the session stays open. Realtime sessions add ``speech`` (an ``audio`` chunk of
    the model's voice, or the next words of what it says in ``transcript``), ``transcript``
    (what the user said, heard from audio input) and ``tool_call`` (the model called ``tool``).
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

    def send(self, parts: list[Any], *, interrupt: bool) -> None:
        """Take ``parts`` (text, and media references) as the next turn; ``interrupt`` cuts the
        running turn short first and drops input waiting behind it."""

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

    def keep_transcript(self, turns: list[SessionTurn]) -> None:
        """Replace what was recorded as it happened with the backend's own account of it."""

        with self.lock:
            self._transcript = list(turns)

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

        from kedi.agent_adapter.cancellation import check_run_cancelled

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

    def send(self, parts: str | list[Any], *, interrupt: bool = False) -> None:
        """Give the session its next turn: text, or the parts of ``> send`` input (text and
        references, ``<<clip>>``); ``interrupt`` cuts the running turn short first."""

        if self.closed:
            self.raise_failure()  # A session something else ended says why.
            raise SessionClosed(f"Session {self.name!r} is closed")
        self._backend.send([parts] if isinstance(parts, str) else list(parts), interrupt=interrupt)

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
        from kedi.agent_adapter.conversation import ConversationState
        from kedi.core.scopes import ProcessingScope
        from kedi.engine import leave_job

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
        self._context.run(leave_job)
        self._worker: threading.Thread | None = None
        if parallel:
            self._worker = threading.Thread(
                target=self._context.run,
                args=(self._serve,),
                name=f"kedi-session-{name}",
                daemon=True,
            )
            self._worker.start()

    def send(self, parts: list[Any], *, interrupt: bool) -> None:
        with self._log.lock:
            if interrupt:
                # New input replaces what was waiting, and the running turn stops.
                _drain(self._inputs)
                if self._turn is not None:
                    self._turn.cancel()
        if self._parallel:
            self._inputs.put(parts)
        else:
            self._context.run(self._take_turn, parts)

    def stop(self) -> None:
        with self._log.lock:
            if self._turn is not None:
                self._turn.cancel()
        self._inputs.put(_CLOSE)

    def join(self) -> None:
        if self._worker is not None:
            self._worker.join()

    def _serve(self) -> None:
        while (parts := self._inputs.get()) is not _CLOSE:
            self._take_turn(parts)

    def _take_turn(self, parts: list[Any]) -> None:
        from kedi.agent_adapter.cancellation import (
            RunCancellation,
            current_run_cancellations,
            use_run_cancellation,
        )
        from kedi.agent_profile import block_agent_profile_scope
        from kedi.core.conversation import session_conversation
        from kedi.core.expressions import binding_reference
        from kedi.promise import KediPromise
        from kedi.realtime.streams import KediStream

        program = current_run_cancellations()  # The program's own: an interruption of it.
        cancellation = RunCancellation()
        with self._log.lock:
            if self._log.closed:
                return
            self._turn = cancellation
        self._log.say("user", input_text(parts))
        token = self._rt._processing_scope.set(self._scope)
        try:
            # A text session attaches a referenced stream's value, once it has ended.
            turn = [
                binding_reference(part._key or "stream", part)
                if isinstance(part, KediStream)
                else part
                for part in parts
            ]
            with (
                block_agent_profile_scope(self._profile),
                session_conversation(self._conversation),
                use_run_cancellation(cancellation),
            ):
                view = self._rt._invoke_text_parts(turn, [], {}, capture_key=_TURN_KEY)[_TURN_KEY]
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

    Pydantic AI ends a turn (``RealtimeTurnCompleteEvent``) once the model has answered all the
    input given so far, so the session tracks whether the model is busy, not how many inputs it
    owes. A reply cut short is not reported further until the next reply starts.
    """

    def __init__(
        self, rt: KediRuntime, name: str, profile: AgentProfile, log: SessionLog, adapter: Any
    ) -> None:
        import asyncio
        from concurrent.futures import Future

        from kedi.agent_adapter.adapters.lazy import LazyAdapter
        from kedi.agent_adapter.execution import _resolve_deadline, _shared_execution_loop
        from kedi.errors import KediExecutionError

        left_out = [
            directive
            for directive, used in (
                ("> output:", profile.output_type is not None),
                ("> codemode:", bool(getattr(profile.codemode, "enabled", profile.codemode))),
                ("> fallback:", bool(profile.fallback_models)),
                ("an output guard", profile.guards is not None and bool(profile.guards.output)),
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
        self._name = name
        self._log = log
        self._profile = profile
        # `kedi run` hands out adapters that build themselves on first use.
        self._adapter = adapter.resolve() if isinstance(adapter, LazyAdapter) else adapter
        self._tools = rt._resolve_agent_tool_specs(profile, self._adapter)
        self._commands: asyncio.Queue[Any] = asyncio.Queue()
        self._busy = False  # The model owes an answer, or is giving one.
        self._cutting = False  # A reply was cut short; its rest is not reported.
        self._closing = False
        self._hearing: set[asyncio.Task[None]] = set()  # Tasks sending spoken input.
        self._lane: asyncio.Task[None] | None = None  # The last of them.
        self._tools_running = 0
        self._notes: set[str] = set()  # Referenced text values sent as notes, not words.
        self._interruptible = False
        self._image_needs_reply = False
        self._prompt_chars = 0
        # The run budget: inputs admitted before they went out in the current exchange, and
        # the model responses in the session's history when last counted.
        self._inputs = 0
        self._responses = 0
        self._reported: Any = None
        opened: Future[None] = Future()
        # The caller's context (profile, budget, cancellation) reaches the task.
        self._owner = asyncio.run_coroutine_threadsafe(_resolve_deadline(self._own(opened)), loop)
        opened.result()

    # ------------------------------------------------------------------ the program's side

    def send(self, parts: list[Any], *, interrupt: bool) -> None:
        from kedi.errors import KediExecutionError

        if interrupt and not self._interruptible:
            raise KediExecutionError(
                f"Model {self._profile.model} cannot be interrupted: `> interrupt` needs a "
                "realtime model that supports interruption; use `> send`"
            )
        self._command((parts, interrupt))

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

        from kedi.agent_adapter.cancellation import RunCancelled, current_run_cancellations
        from kedi.agent_profile import block_agent_profile_scope
        from kedi.agent_profile.settings import speech_voice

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
                    self._image_needs_reply = bool(
                        session.profile.get("image_input_requires_response")
                    )
                    reader = asyncio.create_task(self._read(session, usage))
                    opened.set_result(None)
                    try:
                        while (command := await self._commands.get()) is not _CLOSE:
                            await self._take(session, *command)
                    finally:
                        self._closing = True
                        if self._busy and self._log.failure is None:
                            self._cut_reply()  # Closed while the model was answering.
                        for task in (*self._hearing, reader):
                            task.cancel()
                        await asyncio.gather(*self._hearing, reader, return_exceptions=True)
                # The session has closed: what the provider reports as it ends counts too, and
                # its history holds what was said in order, cut replies settled.
                _report_usage(usage, self._reported)
                self._log.keep_transcript(_spoken_transcript(session.all_messages(), self._notes))
        except BaseException as exc:
            if not opened.done():
                opened.set_exception(exc)
            elif any(owner.cancelled for owner in current_run_cancellations()):
                # The program was interrupted: the session ends, and the program sees why.
                self._log.fail(RunCancelled("adapter execution was interrupted"))
            else:
                self._log.fail(exc)
            raise

    async def _take(self, session: Any, parts: list[Any], interrupt: bool) -> None:
        """Give the model one turn: its text, then its media. A turn with audio is a spoken
        turn: its text and images go first as context, and voice activity detection ends it.

        `> interrupt` cuts the reply the model is giving. While no reply is being given (a tool
        runs, or an earlier cut has not settled), it gives its input as `> send` does.
        """

        import asyncio

        from kedi.media import MediaError
        from kedi.realtime.streams import KediStream
        from kedi.run_budget import admit_run_operation

        rate = session.audio_input_sample_rate
        # What can be refused is refused before anything happens; decoding audio runs off
        # the loop.
        context, speech = await asyncio.to_thread(_turn_input, parts, rate)
        streams = [part for part in parts if isinstance(part, KediStream)]
        text = "".join(part for part in parts if isinstance(part, str)).strip()
        images = [item for item in context if not isinstance(item, str)]
        notes = [item for item in context if isinstance(item, str)]
        spoken = bool(speech or streams)
        if self._image_needs_reply and images and (spoken or len(images) > 1):
            raise MediaError(
                f"Model {self._profile.model} takes an image only to answer it: one image per "
                "turn, and not with audio"
            )
        if images and not (text or notes or spoken or self._image_needs_reply):
            raise MediaError("A realtime turn needs words or audio beside its images to answer")
        if not (text or notes or images or spoken):
            raise ValueError(f"Session {self._name!r} was given an empty turn")
        if interrupt and self._busy and not self._cutting and not self._tools_running:
            # Cut before the interruption: what the cut reply still sends is not reported.
            self._cut_reply()
            await self._stop_hearing(session)
            await session.interrupt()
        # The reply is a model request for the run budget, admitted before its input.
        admit_run_operation("request")
        # Every turn goes through the prompt hooks and guards, with what it attaches: a guard
        # that cannot read an image, a clip or a note does not let it through.
        text = await self._submitted(text, _turn_summaries(parts))
        if text:
            self._log.say("user", text)
        self._prompt_chars = len(text)
        self._notes.update(notes)
        deliver = partial(self._deliver, session, text, notes, images, speech, streams, rate)
        lane = self._lane
        if spoken or (lane is not None and not lane.done()):
            # Spoken input goes in one lane, beside the session's commands: it is heard at the
            # pace it plays, to its end, before the next input, and `> interrupt` and `> close`
            # do not wait behind it.
            self._lane = asyncio.create_task(self._after(lane, deliver))
            self._hearing.add(self._lane)
            self._lane.add_done_callback(self._hearing.discard)
        else:
            await deliver()

    async def _after(self, lane: Any, deliver: Any) -> None:
        import asyncio

        if lane is not None:
            await asyncio.gather(lane, return_exceptions=True)
        try:
            await deliver()
        except Exception as exc:  # noqa: BLE001 - beside the commands; ends the session.
            self._log.fail(exc)
            self._commands.put_nowait(_CLOSE)

    async def _deliver(
        self,
        session: Any,
        text: str,
        notes: list[str],
        images: list[Any],
        speech: list[bytes],
        streams: list[Any],
        rate: int,
    ) -> None:
        # The model owes an answer once the input goes out, not while it waits in the lane.
        self._inputs += 1
        self._busy = True
        words = [*notes, text] if text else notes  # Notes first; the last asks for the reply.
        if not (speech or streams):
            if self._image_needs_reply and images:
                # This model takes an image only to answer it: the image ends the turn.
                for item in words:
                    await session.send(item, respond=False)
                await session.send(images[0], respond=True)
                return
            for image in images:
                await session.send(image, respond=False)
            for item in words[:-1]:
                await session.send(item, respond=False)
            await session.send(words[-1])
            return
        for item in words:
            await session.send(item, respond=False)
        for image in images:
            await session.send(image, respond=False)
        await self._hear(session, speech, streams, rate)

    async def _hear(self, session: Any, speech: list[bytes], streams: list[Any], rate: int) -> None:
        """Send a spoken turn: its clips, then its streams as they arrive, then the silence that
        ends it, no faster than they play."""

        from kedi.agent_adapter.adapters.pydantic.realtime import paced, resample_pcm16, silence
        from kedi.media import MediaError

        async def pcm() -> AsyncIterator[bytes]:
            for clip in speech:
                yield clip
            for stream in streams:
                async for chunk in _live_chunks(stream):
                    if chunk.format != "pcm16":
                        raise MediaError(
                            f"A realtime session hears PCM16 audio, not {chunk.format}"
                        )
                    yield resample_pcm16(chunk.data, source=chunk.sample_rate, target=rate)
            yield silence(rate=rate)

        try:
            await session.send_audio(paced(pcm(), rate=rate))
        except Exception as exc:  # noqa: BLE001 - the stream's failure is the session's event.
            # The turn failed: no reply comes for it, as for a failed text turn.
            self._busy = False
            self._log.emit(SessionEvent("error", error=f"{type(exc).__name__}: {exc}"))

    async def _stop_hearing(self, session: Any) -> None:
        """Stop the spoken input going out and drop what waits behind it. Audio a cut turn had
        sent is discarded where the model takes manual turn control, so the next spoken turn is
        not heard joined to it."""

        import asyncio

        hearing = list(self._hearing)
        for task in hearing:
            task.cancel()
        await asyncio.gather(*hearing, return_exceptions=True)
        if hearing and session.profile.get("supports_manual_turn_control"):
            await session.clear_audio()

    def _cut_reply(self) -> None:
        """The reply under way is cut short: nothing more of it is reported."""

        self._cutting = True
        self._log.emit(SessionEvent("interrupted"))

    async def _read(self, session: Any, usage: Any) -> None:
        """Report the session's events. If the connection ends, or fails, while the program
        still holds the session, the session ends and the program sees why."""

        import asyncio
        from contextlib import ExitStack

        from pydantic_ai.messages import PartStartEvent, RealtimeTurnCompleteEvent

        from kedi.errors import KediExecutionError

        rate = session.audio_output_sample_rate
        try:
            with ExitStack() as reply_span:
                reply: Any = None
                async for event in session:
                    if isinstance(event, PartStartEvent) and _from_model(event.part):
                        if self._cutting or reply is None:
                            # The next reply starts. Kedi traces each reply itself: it runs
                            # outside an agent run, where no native instrumentor sees it.
                            self._cutting = False
                            reply_span.close()
                            reply = reply_span.enter_context(self._reply_span())
                        self._busy = True  # Also for a reply the model starts itself.
                    if isinstance(event, RealtimeTurnCompleteEvent):
                        # The model has answered everything so far. A cut reply that ended
                        # before the next input went out ends no turn of the program's.
                        if not self._cutting:
                            self._busy = False
                            self._log.emit(SessionEvent("turn_complete"))
                        self._cutting = False
                        self._charge(session)
                        gained, self._reported = _report_usage(usage, self._reported)
                        if reply is not None:
                            reply.observe(gained)
                            reply_span.close()
                            reply = None
                        continue
                    self._on_event(event, rate)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - ends the session; the program sees it.
            self._log.fail(exc)
            self._commands.put_nowait(_CLOSE)
            return
        # A connection that ends as the program closes the session leaves nothing to report.
        if not self._closing:  # pragma: no branch
            self._log.fail(
                KediExecutionError(f"Session {self._name!r} ended: the model's connection closed")
            )
            self._commands.put_nowait(_CLOSE)

    def _charge(self, session: Any) -> None:
        """Each model response is a request for the run budget, as in an agent run. Responses
        the program's input asked for were admitted before it went out; the rest (after a
        tool's result, to speech the model heard, a cut reply's successor) are admitted now,
        and a refusal ends the session."""

        from pydantic_ai.messages import ModelResponse

        from kedi.run_budget import admit_run_operation

        responses = sum(isinstance(message, ModelResponse) for message in session.all_messages())
        extra = responses - self._responses - self._inputs
        # An input whose response is not in the history yet keeps its credit for the next turn.
        self._responses, self._inputs = responses, max(0, -extra)
        for _ in range(extra):
            admit_run_operation("request")

    def _reply_span(self) -> Any:
        from kedi.agent_adapter.telemetry import agent_call_span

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
            FunctionToolResultEvent,
            PartDeltaEvent,
            PartEndEvent,
            RealtimeResponseInterruptedEvent,
            RealtimeSessionErrorEvent,
            SpeechPart,
            SpeechPartDelta,
            TextPart,
        )

        from kedi.realtime.streams import AudioChunk

        if isinstance(event, PartDeltaEvent) and isinstance(event.delta, SpeechPartDelta):
            if self._cutting or event.delta.speaker == "user":
                return  # What the user said arrives whole, at its part's end.
            delta = event.delta
            if delta.transcript_delta:
                self._log.emit(SessionEvent("speech", transcript=delta.transcript_delta))
            if delta.audio_chunk:
                self._log.emit(
                    SessionEvent("speech", audio=AudioChunk(delta.audio_chunk, rate, "pcm16"))
                )
        elif (
            isinstance(event, PartEndEvent)
            and isinstance(event.part, SpeechPart)
            and not _from_model(event.part)
        ):
            # Audio heard without transcription leaves no words to keep.
            if event.part.transcript:  # pragma: no branch
                self._log.say("user", event.part.transcript)
                self._log.emit(SessionEvent("transcript", transcript=event.part.transcript))
        elif isinstance(event, PartEndEvent) and isinstance(event.part, (SpeechPart, TextPart)):
            said = (
                event.part.transcript if isinstance(event.part, SpeechPart) else event.part.content
            )
            if said and not self._cutting:
                self._log.say("model", said)
                self._log.emit(SessionEvent("text", text=said))
        elif isinstance(event, FunctionToolCallEvent):
            self._tools_running += 1
            self._log.emit(SessionEvent("tool_call", tool=event.part.tool_name))
        elif isinstance(event, FunctionToolResultEvent):
            self._tools_running = max(0, self._tools_running - 1)
        elif (
            isinstance(event, RealtimeResponseInterruptedEvent) and self._busy and not self._cutting
        ):
            self._cut_reply()  # The user spoke over the model.
        elif isinstance(event, RealtimeSessionErrorEvent):
            self._log.emit(SessionEvent("error", error=event.message))


def _from_model(part: Any) -> bool:
    """Whether a part is the model's, not the user's speech heard back as a transcript."""

    return getattr(part, "speaker", "assistant") != "user"


def _turn_input(parts: list[Any], rate: int) -> tuple[list[Any], list[bytes]]:
    """A realtime turn's referenced values: context (images, and text values as notes) and
    speech (mono PCM16 at ``rate``)."""

    from kedi.agent_adapter.adapters.pydantic.realtime import turn_media
    from kedi.media import Reference

    context: list[Any] = []
    speech: list[bytes] = []
    for part in parts:
        if isinstance(part, Reference):
            for item in turn_media(part, rate=rate):
                (speech if isinstance(item, bytes) else context).append(item)
    return context, speech


def _turn_summaries(parts: list[Any]) -> tuple[MediaSummary, ...]:
    """What a turn attaches, for its hooks: each referenced value, and each live stream."""

    from kedi.agent_adapter.request.media import MediaAttachment, MediaSummary
    from kedi.media import Reference
    from kedi.realtime.streams import KediStream

    summaries: list[MediaSummary] = []
    for part in parts:
        if isinstance(part, Reference):
            name = part.binding or f"{part.call}(...)"
            summaries.extend(MediaAttachment(name, item).summary for item in part.items)
        elif isinstance(part, KediStream):
            summaries.append(
                MediaSummary(name="stream", kind="audio", media_type=None, source="data")
            )
    return tuple(summaries)


async def _live_chunks(stream: Any) -> AsyncIterator[Any]:
    """A stream's chunks as they arrive, read on a thread of their own, a daemon that never
    holds up the loop's end. A failure of the stream is raised here; when the listener stops
    (a cut turn, a closed session), the thread posts nothing more."""

    import asyncio

    loop = asyncio.get_running_loop()
    chunks: asyncio.Queue[Any] = asyncio.Queue()
    stopped = threading.Event()

    def post(item: Any) -> None:
        if not stopped.is_set():
            loop.call_soon_threadsafe(chunks.put_nowait, item)

    def read() -> None:
        try:
            for chunk in stream.chunks():
                post(chunk)
        except BaseException as exc:  # noqa: BLE001 - raised by the listener.
            post(_Failed(exc))
        post(_END)

    threading.Thread(target=read, name="kedi-session-stream", daemon=True).start()
    try:
        while (item := await chunks.get()) is not _END:
            if isinstance(item, _Failed):
                raise item.error
            yield item
    finally:
        stopped.set()


@dataclass(frozen=True, slots=True)
class _Failed:
    error: BaseException


def _spoken_transcript(messages: list[Any], notes: set[str]) -> list[SessionTurn]:
    """What was said in a realtime session, in order, from its history. ``notes`` are the
    referenced text values Kedi sent as context: they are not anyone's words."""

    from pydantic_ai.messages import ModelResponse, SpeechPart, TextPart, UserPromptPart

    turns: list[SessionTurn] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, UserPromptPart):
                text = part.content if isinstance(part.content, str) else ""
                text = text or "".join(item for item in part.content if isinstance(item, str))
                if text.strip() and text not in notes:
                    turns.append(SessionTurn("user", text))
            elif isinstance(part, SpeechPart) and part.transcript:
                turns.append(SessionTurn("model" if _from_model(part) else "user", part.transcript))
            elif isinstance(part, TextPart) and part.content and isinstance(message, ModelResponse):
                turns.append(SessionTurn("model", part.content))
    return turns


def input_text(parts: list[Any]) -> str:
    """A turn's input as the transcript keeps it: its text, with each reference as written."""

    from kedi.media import Reference

    def written(part: Any) -> str:
        if isinstance(part, str):
            return part
        if isinstance(part, Reference):
            return f"<<{part.binding or f'{part.call}(...)'}>>"
        return f"<<{part._key}>>"  # A referenced stream: its capture's name.

    return "".join(written(part) for part in parts)


def _report_usage(usage: Any, reported: Any) -> tuple[Any, Any]:
    """Report what ``usage`` gained since ``reported`` (a copy of it); return what it gained and
    a new copy."""

    from kedi.agent_adapter.invocation import InvocationUsage, charge_answered, report_invocation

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
    if gained.requests:
        charge_answered(gained)
    report_invocation(gained)
    return gained, copy.copy(usage)


def open_session_backend(
    rt: KediRuntime, name: str, profile: AgentProfile, log: SessionLog, adapter: Any
) -> SessionBackend:
    """The backend for a session with ``profile`` on ``adapter``: realtime when the profile's
    model is a realtime model, text turns otherwise. There is no fallback between them."""

    from kedi.agent_profile.settings import realtime_setting
    from kedi.errors import KediExecutionError

    if session_is_realtime(profile.model, realtime_setting(profile.settings)):
        if not adapter.capabilities.supports("sessions"):
            raise KediExecutionError(
                f"Adapter {adapter.shortname!r} cannot hold a realtime session with "
                f"{profile.model}: realtime sessions run on Pydantic AI"
            )
        return RealtimeTurns(rt, name, profile, log, adapter)
    require_session_support(adapter)
    return TextTurns(rt, name, profile, log, parallel=bool(getattr(rt._engine, "parallel", False)))


def session_is_realtime(model: str | None, realtime: bool | None = None) -> bool:
    """Whether a session with a profile whose ``> model:`` is ``model`` is a realtime session:
    ``realtime: enabled`` or ``disabled`` decides; unset, the model decides, when it is one
    Pydantic AI knows as a realtime model."""

    from kedi.agent_adapter.adapters.pydantic.realtime import is_realtime_model

    if realtime is not None:
        return realtime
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

    from kedi.agent_adapter.conversation import SupportsConversationState
    from kedi.errors import KediExecutionError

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
            from kedi.errors import KediExecutionError

            raise KediExecutionError(
                f"Session {', '.join(repr(name) for name in open_names)} was not closed: end a "
                "session with > close"
            )
