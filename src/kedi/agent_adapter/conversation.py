from __future__ import annotations

import asyncio
import json
import secrets
import warnings
from collections import deque
from collections.abc import AsyncGenerator, Generator, Iterable, Mapping
from concurrent.futures import Future
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from threading import Condition, RLock
from typing import TYPE_CHECKING, Any, Callable, Literal, Protocol, cast, runtime_checkable

from kedi.artifacts import ArtifactHistory, ArtifactManager
from kedi.promise import DependentFuture

if TYPE_CHECKING:
    from .request import AdapterRunOutcome

ConversationRole = Literal["user", "assistant"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ConversationTurn:
    role: ConversationRole
    content: str


@dataclass(slots=True, kw_only=True)
class AdapterConversationContext:
    session_id: str = ""
    cache_epoch: int = 0
    cache_key: str = ""
    resume_state: dict[str, Any] = field(default_factory=dict)
    result_state: dict[str, Any] = field(default_factory=dict)
    cache_prefix_changed: bool = False
    cleanup: Callable[[], None] | None = None
    lane_identity: str = ""
    tools_changed: bool = False
    """The turn before this one offered other tools."""
    moved: bool = False
    """The turn before this one ran on another model or agent."""
    turn_sequence: int = 0
    _exchange_prompt: str | None = field(default=None, repr=False)
    _exchange_result: Any = field(default=None, repr=False)
    _has_exchange: bool = field(default=False, repr=False)
    _requires_explicit_completion: bool = field(default=False, repr=False)
    _completed: bool = field(default=False, repr=False)

    def record_exchange(self, prompt: str, result: Any) -> None:
        self._exchange_prompt = prompt
        self._exchange_result = result
        self._has_exchange = True

    def apply_outcome(self, prompt: str, outcome: AdapterRunOutcome) -> None:
        """Stage one completed adapter outcome for atomic transaction commit."""

        self.result_state = dict(outcome.continuation_state)
        self.cleanup = outcome.cleanup
        self.cache_prefix_changed = outcome.cache_prefix_changed
        self.record_exchange(prompt, outcome.portable_result)
        self.mark_completed()

    def warn_if_moved(self) -> None:
        """Tell the program that the turn before this one is not carried."""

        if self.moved:
            warnings.warn(
                "This call runs on another model or agent than the last call of its conversation. "
                "Kedi carries no messages between them, so the model does not see what was said "
                "there.",
                UserWarning,
                stacklevel=2,
            )

    def require_explicit_completion(self) -> None:
        """Commit this context only after its adapter reports a completed native run."""

        self._requires_explicit_completion = True

    def mark_completed(self) -> None:
        """Mark native continuation changes as safe to commit."""

        self._completed = True

    def advance_cache_generation(self) -> int:
        """Stage a provider-prefix generation change for this active turn."""

        self.cache_epoch += 1
        self.cache_prefix_changed = True
        if self.session_id and self.lane_identity:
            self.cache_key = _conversation_cache_key(
                self.session_id,
                self.lane_identity,
                self.cache_epoch,
            )
        return self.cache_epoch


def warn_session_starts_anew(reason: str) -> None:
    """Tell the program that a call with history knows nothing of the calls before it."""

    warnings.warn(
        f"{reason} This call starts without the conversation so far.", UserWarning, stacklevel=2
    )


SESSION_INSTRUCTIONS = "session_instructions"
"""Where a conversation keeps which instructions its harness session last got."""


def session_instructions(instructions: str | None, *, compacted: bool = False) -> str | None:
    """What :data:`SESSION_INSTRUCTIONS` keeps of ``instructions`` after a turn. A turn that
    ``compacted`` the session may have left them out, so the next one gives them again."""

    if compacted and instructions:
        return None
    return sha256((instructions or "").encode()).hexdigest()


def prompt_in_session(state: Mapping[str, Any], prompt: str, instructions: str | None) -> str:
    """``prompt`` for a harness session, which keeps the system prompt it started with: behind
    ``instructions`` when the session last got others."""

    told = state.get(SESSION_INSTRUCTIONS, session_instructions(None))
    if told == session_instructions(instructions):
        return prompt
    change = (
        f"These instructions replace the ones this program gave before:\n\n{instructions}"
        if instructions
        else "The instructions this program gave before no longer apply."
    )
    return f"<Instructions>\n{change}\n</Instructions>\n\n{prompt}"


def _lane_model(lane: str) -> str:
    """The part of a lane's identity that must not change for its conversation to go on."""

    return lane.partition("/")[0]


_SANDBOX_SNAPSHOTS = "sandbox_snapshots"


def drop_sandbox_snapshots(exported: dict[str, Any]) -> bool:
    """Take the sandbox snapshots out of an exported conversation that has no room for them.

    Their ids expire in the restored conversation; everything else is kept. Returns whether
    there were any.
    """

    return exported.pop(_SANDBOX_SNAPSHOTS, None) is not None


@dataclass(frozen=True, slots=True, kw_only=True)
class ConversationTurnTicket:
    sequence: int
    reached: Future[None] = field(compare=False, repr=False)
    """Settled when the turns before this one are over, or none begins any more."""
    over: DependentFuture[None] = field(default_factory=DependentFuture, compare=False, repr=False)
    """The same for the turns up to this one: the next ticket's ``reached``."""


class _ConversationTurnCancelled(RuntimeError):
    """Internal signal for a reserved turn retired before adapter execution."""


_open_turns: ContextVar[tuple[tuple[ConversationState, int], ...]] = ContextVar(
    "kedi_open_conversation_turns", default=()
)
"""The turns this code runs in, each with its ticket: a turn's tools and hooks run in its context,
whatever thread or task they run on."""


def in_turn() -> bool:
    """Whether this code runs inside a turn of some conversation, as its tools and hooks do."""
    return bool(_open_turns.get())


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterStateSnapshot:
    """Immutable lane coordinates plus a shallow copy of adapter-owned state."""

    adapter_shortname: str
    lane_identity: str
    cache_epoch: int
    state: dict[str, Any]


@runtime_checkable
class SupportsConversationState(Protocol):
    def conversation_scope(
        self,
        conversation: AdapterConversationContext | None,
    ) -> AbstractContextManager[None]:
        """Bind continuation state and mark it completed only after a terminal result. None: the
        call has no conversation, whichever turn's tool makes it."""
        ...


class ConversationState:
    """Explicit process-local conversation and artifact session state."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        artifacts: ArtifactManager | None = None,
    ) -> None:
        if artifacts is not None and session_id is not None and session_id != artifacts.session_id:
            raise ValueError("conversation and artifact session IDs must match")
        self.session_id = (
            artifacts.session_id
            if artifacts is not None
            else session_id or f"conversation_{secrets.token_urlsafe(18)}"
        )
        self._owns_artifacts = artifacts is None
        self.history = artifacts.history if artifacts is not None else ArtifactHistory()
        self.artifacts = artifacts or ArtifactManager(
            session_id=self.session_id,
            history=self.history,
        )
        from kedi.agent_adapter.request.media import MediaNamer

        # One namer for every request of the conversation: a name never means two media.
        self.media_namer = MediaNamer()
        from kedi.agent_adapter.codemode.snapshots import SandboxSnapshots

        # CodeMode sandboxes that turns continue by id. A checkpoint holds those that fit.
        self.sandbox_snapshots = SandboxSnapshots()
        self._lock = RLock()
        self._turn_condition = Condition(self._lock)
        self._turns: list[ConversationTurn] = []
        self._adapter_states: dict[str, dict[str, Any]] = {}
        self._adapter_lane_identities: dict[str, str] = {}
        self._adapter_cleanups: dict[str, Callable[[], None]] = {}
        self._cache_epoch = 0
        self._closed = False
        self._next_ticket = 0
        self._next_turn = 0
        self._active_ticket: int | None = None
        self._cancelled_tickets: set[int] = set()
        self._open_tickets: deque[ConversationTurnTicket] = deque()
        self._last_over: Future[None] = Future()
        self._last_over.set_result(None)

    @property
    def cache_epoch(self) -> int:
        with self._lock:
            return self._cache_epoch

    @contextmanager
    def adapter_turn(
        self,
        adapter_shortname: str,
        *,
        ticket: ConversationTurnTicket | None = None,
        lane_identity: str | None = None,
        retain_failed_turn: bool = False,
    ) -> Generator[AdapterConversationContext, None, None]:
        active_ticket = ticket or self.reserve_turn()
        lane = lane_identity or adapter_shortname
        try:
            context = self._begin_turn(active_ticket, adapter_shortname, lane)
        except BaseException:
            self.cancel_turn(active_ticket)
            raise
        open_turns = _open_turns.set((*_open_turns.get(), (self, active_ticket.sequence)))
        succeeded = False
        try:
            context.warn_if_moved()
            yield context
            succeeded = True
        finally:
            _open_turns.reset(open_turns)
            _run_cleanups(
                self._finish_turn(
                    context,
                    adapter_shortname,
                    lane,
                    succeeded=succeeded,
                    retain_failed_turn=retain_failed_turn,
                )
            )

    @asynccontextmanager
    async def adapter_turn_async(
        self,
        adapter_shortname: str,
        *,
        ticket: ConversationTurnTicket | None = None,
        lane_identity: str | None = None,
    ) -> AsyncGenerator[AdapterConversationContext, None]:
        """Task-safe async form that never blocks the event-loop thread while queued."""

        active_ticket = ticket or self.reserve_turn()
        lane = lane_identity or adapter_shortname
        begin_task = asyncio.create_task(
            asyncio.to_thread(
                self._begin_turn,
                active_ticket,
                adapter_shortname,
                lane,
            )
        )
        try:
            context = await asyncio.shield(begin_task)
        except asyncio.CancelledError as cancellation:
            self.cancel_turn(active_ticket)
            try:
                # A second cancellation must not abandon a turn already
                # acquired by the worker before its context reached this task.
                while not begin_task.done():
                    try:
                        await asyncio.shield(begin_task)
                    except asyncio.CancelledError:
                        continue
                context = begin_task.result()
            except _ConversationTurnCancelled:
                pass
            else:
                _run_cleanups(
                    self._finish_turn(
                        context,
                        adapter_shortname,
                        lane,
                        succeeded=False,
                    )
                )
            raise cancellation
        open_turns = _open_turns.set((*_open_turns.get(), (self, active_ticket.sequence)))
        succeeded = False
        try:
            context.warn_if_moved()
            yield context
            succeeded = True
        finally:
            try:
                cleanups = self._finish_turn(
                    context,
                    adapter_shortname,
                    lane,
                    succeeded=succeeded,
                )
                _run_cleanups(cleanups)
            finally:
                _open_turns.reset(open_turns)

    def reserve_turn(self) -> ConversationTurnTicket:
        """Reserve source order before a possibly deferred model job is scheduled.

        A request made by a tool or hook of a running turn would wait for that turn, and the turn
        for it: it is refused where it is made."""

        with self._turns_move_on():
            self._ensure_open()
            if (self, self._active_ticket) in _open_turns.get():
                raise RuntimeError(
                    "nested turns on the same conversation are not supported: a tool or hook of a "
                    "running turn made this request, which would wait for the turn to end. Set "
                    "`> history: disabled` in its procedure"
                )
            ticket = ConversationTurnTicket(sequence=self._next_ticket, reached=self._last_over)
            self._next_ticket += 1
            self._open_tickets.append(ticket)
            self._last_over = ticket.over
            return ticket

    def cancel_turn(self, ticket: ConversationTurnTicket) -> None:
        """Retire a reserved turn that will never enter adapter execution."""

        with self._turns_move_on():
            if ticket.sequence < self._next_turn:
                return
            if ticket.sequence == self._active_ticket:
                return
            self._cancelled_tickets.add(ticket.sequence)
            self._advance_cancelled_tickets()

    def advance_cache_epoch(self) -> int:
        """Start a fresh provider-continuation epoch without changing the session."""

        with self._turn_condition:
            self._ensure_open()
            if self._active_ticket is not None:
                raise RuntimeError("cannot advance cache epoch during an active conversation turn")
            self._cache_epoch += 1
            self._adapter_states.clear()
            self._adapter_lane_identities.clear()
            cleanups = tuple(self._adapter_cleanups.values())
            self._adapter_cleanups.clear()
            cache_epoch = self._cache_epoch
        _run_cleanups(cleanups)
        return cache_epoch

    def adapter_state_snapshot(self, adapter_shortname: str) -> AdapterStateSnapshot:
        """Read one continuation lane without entering or committing an adapter turn."""

        with self._lock:
            self._ensure_open()
            return AdapterStateSnapshot(
                adapter_shortname=adapter_shortname,
                lane_identity=self._adapter_lane_identities.get(
                    adapter_shortname,
                    adapter_shortname,
                ),
                cache_epoch=self._cache_epoch,
                state=dict(self._adapter_states.get(adapter_shortname, {})),
            )

    def record_exchange(self, prompt: str, result: Any) -> None:
        assistant = _portable_content(result)
        with self._turn_condition:
            self._ensure_open()
            if self._active_ticket is not None:
                raise RuntimeError(
                    "record an active conversation exchange on AdapterConversationContext"
                )
            self._turns.extend(
                (
                    _conversation_turn("user", prompt),
                    _conversation_turn("assistant", assistant),
                )
            )

    def snapshot(self) -> tuple[ConversationTurn, ...]:
        with self._lock:
            return tuple(self._turns)

    def as_jsonable(self) -> dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "cache_epoch": self._cache_epoch,
                "turns": [asdict(turn) for turn in self._turns],
                "artifact_history": self.history.as_jsonable(),
            }

    def export_checkpoint(self, adapter_shortname: str) -> dict[str, Any]:
        """Export a completed native lane, excluding live transport and cleanup objects."""

        with self._turn_condition:
            self._ensure_open()
            if self._active_ticket is not None:
                raise RuntimeError("cannot checkpoint during an active conversation turn")
            other_lanes = self._adapter_states.keys() - {adapter_shortname}
            if other_lanes:
                raise ValueError("A2A checkpoint cannot contain another adapter lane")
            state = _checkpoint_lane_state(
                adapter_shortname, self._adapter_states.get(adapter_shortname, {})
            )
            checkpoint = {
                "session_id": self.session_id,
                "cache_epoch": self._cache_epoch,
                "turns": [asdict(turn) for turn in self._turns],
                "lane_identity": self._adapter_lane_identities.get(
                    adapter_shortname, adapter_shortname
                ),
                "state": state,
                # Names only: a restored conversation gives new media new names.
                "media_names": sorted(self.media_namer.names),
                **self._exported_sandbox_snapshots(),
            }
            json.dumps(checkpoint, allow_nan=False)
            return checkpoint

    @classmethod
    def from_checkpoint(
        cls,
        data: dict[str, Any],
        *,
        adapter_shortname: str,
        artifacts: ArtifactManager,
    ) -> ConversationState:
        if not isinstance(data, dict) or data.get("session_id") != artifacts.session_id:
            raise ValueError("conversation checkpoint session ID is invalid")
        cache_epoch = data.get("cache_epoch")
        lane_identity = data.get("lane_identity")
        if type(cache_epoch) is not int or cache_epoch < 0:
            raise ValueError("conversation checkpoint cache epoch is invalid")
        if not isinstance(lane_identity, str) or not lane_identity:
            raise ValueError("conversation checkpoint lane identity is invalid")
        state = _restore_lane_state(adapter_shortname, data.get("state"))
        conversation = cls(artifacts=artifacts)
        conversation._turns = _parse_turns(data.get("turns"))
        conversation._cache_epoch = cache_epoch
        conversation.media_namer.restore(_parse_media_names(data.get("media_names", [])))
        # A checkpoint is the application's own storage, or a Python snapshot the caller trusts.
        conversation.sandbox_snapshots.restore(data.get(_SANDBOX_SNAPSHOTS))
        if state:
            conversation._adapter_states[adapter_shortname] = state
            conversation._adapter_lane_identities[adapter_shortname] = lane_identity
        return conversation

    def portable_issues(self) -> list[str]:
        """State a portable session snapshot cannot carry; empty when `export_portable` works."""

        with self._lock:
            issues: list[str] = []
            if self._closed:
                issues.append("conversation state is closed")
            if self._active_ticket is not None:
                issues.append("conversation has an active turn")
            if self._adapter_cleanups:
                issues.append("conversation owns process-local adapter cleanup callbacks")
            for adapter_shortname, state in self._adapter_states.items():
                try:
                    _checkpoint_lane_state(adapter_shortname, state)
                except ValueError as exc:
                    issues.append(
                        f"conversation contains adapter-native continuation state "
                        f"for {adapter_shortname!r}: {exc}"
                    )
            return issues

    def export_portable(self) -> dict[str, Any]:
        """Export the committed turns and every native lane for a portable session snapshot."""

        with self._lock:
            issues = self.portable_issues()
            if issues:
                raise ValueError("; ".join(issues))
            data = {
                "session_id": self.session_id,
                "cache_epoch": self._cache_epoch,
                "turns": [asdict(turn) for turn in self._turns],
                "lanes": {
                    adapter_shortname: {
                        "identity": self._adapter_lane_identities.get(
                            adapter_shortname, adapter_shortname
                        ),
                        "state": _checkpoint_lane_state(adapter_shortname, state),
                    }
                    for adapter_shortname, state in self._adapter_states.items()
                },
                "media_names": sorted(self.media_namer.names),
                **self._exported_sandbox_snapshots(),
            }
            json.dumps(data, allow_nan=False)
            return data

    def _exported_sandbox_snapshots(self) -> dict[str, Any]:
        """The checkpoint's sandbox snapshots; no key without any, so other checkpoints keep
        their form."""
        exported = self.sandbox_snapshots.export()
        return {_SANDBOX_SNAPSHOTS: exported} if exported else {}

    @classmethod
    def from_portable(cls, data: Any, *, trusted: bool = False) -> ConversationState:
        """Rebuild a conversation exported by `export_portable`.

        A portable file can come from anywhere, and Monty does not authenticate a sandbox dump:
        its sandbox snapshots are restored only when the caller trusts the file. Otherwise
        their ids are expired.
        """

        if not isinstance(data, dict) or not isinstance(data.get("session_id"), str):
            raise ValueError("conversation session ID is invalid")
        cache_epoch = data.get("cache_epoch")
        if type(cache_epoch) is not int or cache_epoch < 0:
            raise ValueError("conversation cache epoch is invalid")
        lanes = data.get("lanes")
        if not isinstance(lanes, dict):
            raise ValueError("conversation lanes must be an object")
        conversation = cls(session_id=data["session_id"])
        conversation._turns = _parse_turns(data.get("turns"))
        conversation._cache_epoch = cache_epoch
        conversation.media_namer.restore(_parse_media_names(data.get("media_names")))
        if trusted is True:
            conversation.sandbox_snapshots.restore(data.get(_SANDBOX_SNAPSHOTS))
        for adapter_shortname, lane in lanes.items():
            if not isinstance(lane, dict) or not isinstance(lane.get("identity"), str):
                raise ValueError(f"conversation lane {adapter_shortname!r} is invalid")
            conversation._adapter_states[adapter_shortname] = _restore_lane_state(
                adapter_shortname, lane.get("state")
            )
            conversation._adapter_lane_identities[adapter_shortname] = lane["identity"]
        return conversation

    def close(self) -> None:
        with self._turns_move_on():
            if self._closed:
                return
            if self._active_ticket is not None:
                raise RuntimeError("cannot close conversation state during an active turn")
            self._closed = True
            self._adapter_states.clear()
            self._adapter_lane_identities.clear()
            cleanups = tuple(self._adapter_cleanups.values())
            self._adapter_cleanups.clear()
            self._turns.clear()
            self.sandbox_snapshots.clear()
        _run_cleanups(cleanups)
        if self._owns_artifacts:
            self.artifacts.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("conversation state is closed")

    def _cache_key(self, adapter_shortname: str) -> str:
        return _conversation_cache_key(
            self.session_id,
            adapter_shortname,
            self._cache_epoch,
        )

    def _begin_turn(
        self,
        ticket: ConversationTurnTicket,
        adapter_shortname: str,
        lane: str,
    ) -> AdapterConversationContext:
        from kedi.engine import waiting

        with self._turn_condition:
            self._ensure_open()
            while ticket.sequence != self._next_turn:
                if ticket.sequence in self._cancelled_tickets:
                    raise _ConversationTurnCancelled(
                        "conversation turn was cancelled before adapter execution"
                    )
                if ticket.sequence < self._next_turn:
                    raise _ConversationTurnCancelled(
                        "conversation turn ticket has already been retired"
                    )
                with waiting(ticket.reached):
                    self._turn_condition.wait()
                self._ensure_open()
            self._active_ticket = ticket.sequence
            stored_lane = self._adapter_lane_identities.get(adapter_shortname)
            # An earlier Kedi saved a lane in one part, which does not tell the model.
            unnamed = stored_lane is None or "/" not in stored_lane
            same_model = unnamed or _lane_model(cast("str", stored_lane)) == _lane_model(lane)
            last_used = next(reversed(self._adapter_lane_identities), adapter_shortname)
            return AdapterConversationContext(
                session_id=self.session_id,
                cache_epoch=self._cache_epoch,
                cache_key=self._cache_key(lane),
                resume_state=(
                    dict(self._adapter_states.get(adapter_shortname, {})) if same_model else {}
                ),
                cleanup=(self._adapter_cleanups.get(adapter_shortname) if same_model else None),
                lane_identity=lane,
                tools_changed=same_model and stored_lane not in {None, lane},
                moved=last_used != adapter_shortname or not same_model,
                turn_sequence=ticket.sequence,
            )

    def _finish_turn(
        self,
        context: AdapterConversationContext,
        adapter_shortname: str,
        lane: str,
        *,
        succeeded: bool,
        retain_failed_turn: bool = False,
    ) -> tuple[Callable[[], None], ...]:
        retired_cleanups: list[Callable[[], None]] = []
        with self._turns_move_on():
            previous_cleanup = self._adapter_cleanups.get(adapter_shortname)
            should_commit = succeeded and (
                not context._requires_explicit_completion or context._completed
            )
            if should_commit:
                if context._has_exchange:
                    assert context._exchange_prompt is not None
                    self._turns.extend(
                        (
                            _conversation_turn("user", context._exchange_prompt),
                            _conversation_turn(
                                "assistant",
                                _portable_content(context._exchange_result),
                            ),
                        )
                    )
                if context.cache_prefix_changed:
                    self._cache_epoch = max(self._cache_epoch + 1, context.cache_epoch)
                    self._adapter_states.clear()
                    self._adapter_lane_identities.clear()
                    retired_cleanups.extend(
                        cleanup
                        for cleanup in self._adapter_cleanups.values()
                        if cleanup is not context.cleanup
                    )
                    self._adapter_cleanups.clear()
                else:
                    if previous_cleanup is not None and previous_cleanup is not context.cleanup:
                        retired_cleanups.append(previous_cleanup)
                self._adapter_states[adapter_shortname] = dict(context.result_state)
                # Last in the mapping: the lane of the conversation's last turn.
                self._adapter_lane_identities.pop(adapter_shortname, None)
                self._adapter_lane_identities[adapter_shortname] = lane
                if context.cleanup is None:
                    self._adapter_cleanups.pop(adapter_shortname, None)
                else:
                    self._adapter_cleanups[adapter_shortname] = context.cleanup
            elif context.cleanup is not None and context.cleanup is not previous_cleanup:
                # The failed turn may have opened a replacement native session before raising.
                # Keep the last committed session, but retire the uncommitted replacement.
                retired_cleanups.append(context.cleanup)
            self._active_ticket = None
            # A scheduled model job owns retirement until its retry policy settles.
            # Keep its source-order slot while discarding this attempt's staged state.
            if succeeded or not retain_failed_turn:
                self._next_turn += 1
            self._advance_cancelled_tickets()
        return tuple(retired_cleanups)

    @contextmanager
    def _turns_move_on(self) -> Generator[None, None, None]:
        """Around a change of whose turn it is: those whose turn has come are told of it."""
        over: list[ConversationTurnTicket] = []
        with self._turn_condition:
            yield
            self._turn_condition.notify_all()
            while self._open_tickets and (
                self._closed or self._open_tickets[0].sequence < self._next_turn
            ):
                over.append(self._open_tickets.popleft())
        for ticket in over:
            ticket.over.set_result(None)

    def _advance_cancelled_tickets(self) -> None:
        while self._active_ticket is None and self._next_turn in self._cancelled_tickets:
            self._cancelled_tickets.remove(self._next_turn)
            self._next_turn += 1


def _conversation_turn(role: ConversationRole, content: str) -> ConversationTurn:
    return ConversationTurn(role=role, content=content)


def _conversation_cache_key(session_id: str, lane_identity: str, cache_epoch: int) -> str:
    material = f"{session_id}\0{_lane_model(lane_identity)}\0{cache_epoch}".encode()
    digest = sha256(material).hexdigest()[:24]
    return f"kedi_cache_{digest}_e{cache_epoch}"


def _portable_content(value: Any) -> str:
    """Stored assistant content: text, or JSON; an object without a JSON form shows its type.

    No ``__str__`` or ``__repr__`` runs, so a client object never lands in stored history.
    """
    from pydantic_core import PydanticSerializationError, to_jsonable_python

    if isinstance(value, str):
        return value
    try:
        jsonable = to_jsonable_python(value, fallback=lambda item: f"<{type(item).__name__}>")
    except (ValueError, PydanticSerializationError):  # a cyclic value
        return f"<{type(value).__name__}>"
    return json.dumps(jsonable, ensure_ascii=False, sort_keys=True)


def _run_cleanups(cleanups: Iterable[Callable[[], None]]) -> None:
    for cleanup in cleanups:
        try:
            cleanup()
        except Exception:  # noqa: BLE001 - native harness cleanup is best-effort; it must not replace a result
            # Native harness cleanup is best-effort and must not replace a completed model result.
            continue


def _lineage_adapter() -> Any:
    from pydantic import TypeAdapter

    from kedi.agent_adapter.history.provenance import HistoryLineage
    from kedi.lang.ast import Span

    adapter = TypeAdapter(HistoryLineage)
    adapter.rebuild(_types_namespace={"Span": Span})
    return adapter


def _parse_turns(turns: Any) -> list[ConversationTurn]:
    if not isinstance(turns, list):
        raise ValueError("conversation turns must be a list")
    parsed = []
    for value in turns:
        if not isinstance(value, dict) or value.get("role") not in {"user", "assistant"}:
            raise ValueError("conversation turn is invalid")
        if not isinstance(value.get("content"), str):
            raise ValueError("conversation turn content is invalid")
        parsed.append(ConversationTurn(role=value["role"], content=value["content"]))
    return parsed


def _parse_media_names(names: Any) -> list[str]:
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("conversation media names must be a list of strings")
    return names


def _checkpoint_lane_state(adapter_shortname: str, state: dict[str, Any]) -> dict[str, Any]:
    from kedi.agent_adapter.request.budget import HISTORY_USAGE_KEY, encode_history_usage_state

    native_key = {
        "pydantic": "pydantic_messages",
        "langchain": "langchain_messages",
    }.get(adapter_shortname)
    if native_key is None:
        raise ValueError(f"durable history does not support adapter {adapter_shortname!r}")
    allowed = {
        native_key,
        "history_processor_origins",
        "history_processor_rewritten",
        HISTORY_USAGE_KEY,
    }
    if adapter_shortname == "langchain":
        allowed.add("langchain_instruction_digest")
    if state.keys() - allowed:
        raise ValueError("native history has unsupported continuation fields")
    result = encode_history_usage_state(state)
    if "langchain_instruction_digest" in result:
        digest = result["langchain_instruction_digest"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError("native history instruction digest is invalid")
    if native_key in result:
        if adapter_shortname == "pydantic":
            from pydantic_ai.messages import ModelMessagesTypeAdapter

            messages = ModelMessagesTypeAdapter.validate_python(result[native_key])
            result[native_key] = ModelMessagesTypeAdapter.dump_python(messages, mode="json")
        else:
            from langchain_core.messages import message_to_dict, messages_from_dict

            result[native_key] = [
                message_to_dict(message) for message in messages_from_dict(result[native_key])
            ]
    if "history_processor_origins" in result:
        result["history_processor_origins"] = _lineage_adapter().dump_python(
            result["history_processor_origins"], mode="json"
        )
    if (
        "history_processor_rewritten" in result
        and type(result["history_processor_rewritten"]) is not bool
    ):
        raise ValueError("native history rewrite marker is invalid")
    return result


def _restore_lane_state(adapter_shortname: str, state: Any) -> dict[str, Any]:
    from kedi.agent_adapter.request.budget import decode_history_usage_state

    if not isinstance(state, dict):
        raise ValueError("native history state must be an object")
    result = _checkpoint_lane_state(adapter_shortname, state)
    if "history_processor_origins" in result:
        result["history_processor_origins"] = _lineage_adapter().validate_python(
            result["history_processor_origins"]
        )
    return decode_history_usage_state(result)
