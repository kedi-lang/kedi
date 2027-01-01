"""Private seam for durable execution (#119).

Not public API: the durability contract is not decided, and this module may change or go away.
A package installs one hook with :func:`_install`. While it is installed:

- every model request (direct and agent mode, Pydantic AI and LangChain, and a decision model's
  ``decide``) is handed to the hook with ``send``, which sends it; the hook returns the response,
  sent or replayed. The request names the model the program wrote it for, so a hook can tell a
  request moved to another model from the one it has an answer for. The hook sits inside Kedi's
  admission and usage reporting, so a replayed request is admitted and counted like a sent one;
- every tool call is handed to the hook the same way: an agent run's, and the ``@`` calls a
  direct-mode answer asks for;
- every Python execution in the program body is handed to the hook with ``python``: an inline
  expression (a template's segment, ``[x] = `…```, a condition, a loop's values), a value block,
  a statement run for its effects, and a directive's value (``> model:``, ``> effort:``,
  ``> settings:`` and its kin, a profile's condition). The hook runs it, or answers with a
  recorded value and writes recorded bindings back. Not handed over, so run on every attempt:
  definitions (the prelude, type expressions, defaults), Python inside a history processor or
  its condition, even one written as a Kedi procedure (``_running_live``), and connections (MCP
  servers, an agent's connection);
- what a prompt or an output shows of a list, a dict or a model that the program has is handed to
  the hook with ``text``: other code can change the value by the time a resume makes that text
  again. What a request shows of a value that is still to come (``_as_it_comes``) is not;
- ``KediRuntime.run_main`` reports its start and end, and requests, tool calls and Python carry
  the running program's trace frames, which name the Kedi statement that made them. A procedure
  imported from another module runs on that module's runtime: its frames follow the caller's.
  A loop iteration has a frame of its own (``kind="iteration"``, with its index), so the units of
  one iteration are told apart from another's whatever order the iterations run in;
- the hook runs the bodies of a ``> map:`` (``bodies``, :class:`_Bodies`): one after another, as a
  resume has to make the changes that they make to shared values in the order they were made;
- an approval a dynamic handler decides (a Python handler, a judge, the CLI's question) is handed
  to the hook with ``approval``, which asks the handler or answers with a recorded decision. A
  handler that keeps state across calls is told of a recorded answer (``restore``);
- a hook event whose chain has handlers (``> hooks:`` and Python-registered handlers, and the
  guards of ``> guards:``) is handed to the hook with ``hook_event``, which runs the chain or
  answers with the recorded result: a denial, an edit, or nothing;
- a harness turn (one ``run`` request to a JSON-RPC bridge, a Codex turn, a prompt to an ACP
  agent, a message to an A2A agent) is handed to the hook with ``harness_turn``, which runs it
  or answers with its record. What the turn did in Kedi while it ran, run budget admissions and
  usage reports, is part of the record and done again on
  replay (``_TurnNotes``). Each Kedi tool the turn calls is handed to the hook with
  ``harness_tool``, one call at a time, and runs as Kedi's tools run outside a turn: what it does
  in Kedi passes the hook too. The turn carries a way to call its tools by name (``_Turn.call``),
  so a hook can run a recorded call again: a Kedi procedure's units replaying, its writes to the
  program are made again. A turn that resumes an earlier attempt the harness kept says so
  (``_TurnNotes.kept``), and finds it by the name the hook gives the turn (``_TurnNotes.name``:
  a Claude session of its own for every attempt). A turn whose agent names its work (an A2A task)
  hands the name to the hook as soon as it is known (``turn_work``), and an attempt that is given
  it follows that work instead of sending the request again (``_TurnNotes.work``), or says that
  the agent does not know it any more (``_LostWork``). Kedi's other steps inside a turn (the
  approvals and hooks of the harness's own tools, a judge's requests) are part of the turn, not
  units of their own; the approvals and hooks run through ``turn_step``, so a hook can see what
  they do;
- a tool call, a hook event, an approval and a turn's step name the program's Python they run (the
  tool's function, the handlers): a hook can tell which of the program's values that code reaches;
- a hook can look at the program's values around a call (``_scopes``: the bindings the running
  statement sees), and is told of every assignment to an existing binding (``assigned``). It is
  asked for a context (``binding``) around a statement that runs one line of Python and then gives
  its value to a binding: what runs beside it finds the value there only once that is over;
- a hook is told of every request the program makes (``requested``), with the future that ends with
  it. The code that made it waits for it only where it uses the answer, and Kedi for the rest only
  when the program ends: a tool, a handler or a line can be over before the requests made in it;
- a hook counts the tool attempts a call admits (``_counting_tool_attempts``), so a replayed
  call can charge the run's ``tool_attempt_limit`` the same (``_admit_tool_attempts``);
- an artifact inventory Kedi opens without a session of its own (a runtime's, a conversation's,
  an evaluation row's) is handed to the hook with ``artifact_inventory``, which can place it
  (``_ArtifactPlace``): its files under the run's directory, its session named by the run, and on
  resume its state as the run recorded it last. A placed inventory keeps its files when it is
  discarded;
- a hook can collect the ids of the artifacts a call makes in an inventory it did not place
  (``_collecting_artifacts``): a replayed call would not make them again.

With no hook installed, every call site goes straight to ``send``.

Request paths (the ``admit_run_operation("request")`` sites) and where each stands:

- **Through the hook:**
  - direct mode, ``pydantic/direct.py`` and ``langchain/direct.py`` (``_provider_request``);
  - agent mode on Pydantic AI, ``pydantic/budget.py``'s ``BudgetedModel``, which wraps the
    durability ``DurableModel``;
  - agent mode on LangChain, ``langchain/runtime.py``, outside the durability middleware;
  - a decision model's ``decide``, which has no admission.
- **Refused while a hook is installed:** a streamed agent request
  (``DurableModel.request_stream``).
- **Not through the hook,** so a durability package must refuse them: speech
  (``pydantic/speech.py``, two sites, and ``agent_adapter/speech_stream.py``) and realtime
  sessions (``realtime/sessions.py``, two sites).
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Event
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from pathlib import Path

    from kedi.agent_adapter.tools.specs import ToolSpec
    from kedi.artifacts.manager import ArtifactManager
    from kedi.core.runtime import KediRuntime
    from kedi.engine import Engine
    from kedi.errors import KediTraceFrame

INTERFACE = 1
"""The version of this hook. A change of it that a package's hook has to follow gets a new one, and a
package that was written for another one refuses to run."""

_Framework = Literal["pydantic", "langchain"]


@dataclass(frozen=True)
class _ModelRequest:
    adapter: _Framework
    mode: Literal["agent", "direct", "decision"]
    frames: tuple[KediTraceFrame, ...]
    payload: dict[str, Any]
    """The framework's own request parts (messages, settings, parameters, or LangChain's request).
    On LangChain also the settings Kedi gives the model, which the request itself does not hold."""
    model: str
    """The model the program wrote the request for: its Kedi ID, or the model's own name. A
    fallback model that serves the request does not change it, so a request keeps one name on
    every attempt."""
    streamed: bool = False


@dataclass(frozen=True)
class _ToolCall:
    adapter: _Framework
    mode: Literal["agent", "direct"]
    """``direct``: a direct-mode ``@`` call, whose result is the tool's own value."""
    frames: tuple[KediTraceFrame, ...]
    name: str
    args: Any
    call_id: str | None
    risk: str | None
    """The tool's declared risk: ``read_only``, ``mutating`` or ``sensitive`` (None if unknown)."""
    procedure: bool = False
    """The tool is a Kedi procedure. What it does runs as calls of its own (requests, tool calls,
    Python), so running it again with those answered from a record repeats nothing."""
    settled: bool = True
    """Whether the call has the approval it needs, if it needs one. Pydantic AI finds out by
    starting the call: one that needs an approval raises ``ApprovalRequired`` before its body runs,
    and is started again, settled and with the approved arguments, once it is given."""
    fn: Any = None
    """The function that runs, when Kedi knows the tool."""


@dataclass(frozen=True)
class _Approval:
    """One approval a dynamic handler decides, for the tool call it is about."""

    frames: tuple[KediTraceFrame, ...]
    call_id: str | None
    """The model's id for the call, when the call has one."""
    tool: str
    arguments: Mapping[str, Any]
    risk: str
    handler: Any
    """What decides. One with a ``restore`` method is told of a recorded answer, so it keeps its own
    state."""


@dataclass(frozen=True)
class _Text:
    """What a template shows of a list, a dict or a model."""

    frames: tuple[KediTraceFrame, ...]
    subject: str
    """What stands inside ``<...>``."""


@dataclass(frozen=True)
class _HookEvent:
    """One hook event whose chain has handlers to run."""

    frames: tuple[KediTraceFrame, ...]
    event: str
    call_id: str | None
    """The tool call the event is about, when it is about one."""
    subject: Mapping[str, Any]
    """What the handlers read that does not change between attempts: the tool and its
    arguments, the prompt, the result, the error (not the run's id or the event's sequence)."""
    handlers: tuple[Any, ...]


@dataclass(frozen=True)
class _Turn:
    """One harness turn: a request a harness answers with its own steps."""

    frames: tuple[KediTraceFrame, ...]
    adapter: str
    subject: Mapping[str, Any]
    """The request, without what differs between attempts (the run's id, the session's id)."""
    unrecorded: str | None = None
    """What the turn keeps outside its answer, which a record would lose (Codex's code mode)."""
    notes: _TurnNotes | None = None
    """The turn's notes, which its tool calls (``_TurnCall.notes``) name too."""
    call: Callable[[str, dict[str, Any], str | None], Any] | None = None
    """Calls the turn's Kedi tool by name, with its arguments and call id, as the harness would:
    the value, or an awaitable for it in an async turn."""
    keeps: bool = False
    """The harness can go on with an earlier attempt of the turn (Codex, Claude): the steps of its
    own that the attempt made (``_TurnStep``) are not made again then."""


@dataclass(frozen=True)
class _TurnStep:
    """What Kedi runs inside a harness turn for a tool of the harness's own: the program's hooks, or
    its approval handler."""

    notes: _TurnNotes
    """The notes of the turn the step belongs to (``_Turn.notes``)."""
    label: str
    code: tuple[Any, ...]
    """The handlers that run."""


@dataclass(frozen=True)
class _TurnCall:
    """One Kedi tool a harness calls inside its turn."""

    adapter: str
    tool: str
    arguments: Mapping[str, Any]
    call_id: str | None
    risk: str | None
    procedure: bool
    notes: _TurnNotes
    """The notes of the turn the call belongs to (``_Turn.notes``)."""
    fn: Any
    """The function that runs."""


@dataclass(frozen=True)
class _TurnRecord:
    """What a harness turn gave back, and what it did in Kedi, in order: ``("admit", dimension)``
    for a run budget admission, ``("usage", InvocationUsage)`` for a usage report, and
    ``("artifact", ref_id)`` for an artifact made in an inventory the hook did not place: a
    replay does not make it again."""

    value: Any
    events: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class _EarlierCall:
    """A call of a Kedi tool that an earlier attempt of a harness's turn made."""

    call: str
    """The tool and its arguments, in short."""
    outcome: Literal["returned", "failed", "cut"]
    said: str | None = None
    """What the harness's model was to read of it: the result or the error, None without text."""


@dataclass
class _TurnNotes:
    """What a harness turn does in Kedi while it runs. One per harness run, shared by its
    callbacks, which run in a copy of the context taken before the turn starts."""

    active: bool = False
    adapter: str = ""
    events: list[tuple[str, Any]] = field(default_factory=list)
    kept: bool = False
    """The harness keeps what an earlier attempt of the turn did (Codex goes on with the attempt
    on its thread): it need not make the calls that attempt finished again."""
    name: str | None = None
    """A name for the turn, the same on every attempt of the run and no other turn's. The hook
    gives it when it runs the turn, so a harness can name what it keeps for the turn outside
    Kedi (a Claude session) and find that again after a crash, with nothing recorded first."""
    work: Any = None
    """What goes on outside Kedi for the turn, as its agent names it (an A2A task's id): given by
    the hook when an earlier attempt began it, so the turn follows it, or by the agent
    (:func:`_turn_work`). Empty while the agent may have the message and has not named its work;
    None before that and once the work has ended. A turn that fails with ``work`` set lost sight of
    it."""
    earlier: tuple[_EarlierCall, ...] = ()
    """The turn's calls that earlier attempts recorded, in their order, given by the hook: a harness
    that goes on with the turn may not have read what they returned."""
    stopped: Event = field(default_factory=Event)
    """Set by the hook when the run stops while the turn is open: the turn ends there, cancelled, and
    the hook says why. A harness that keeps its turns (Codex, Claude) gets no answer to the call
    the run stopped in: its model would go on from the error, and the next attempt from what it
    made of that."""


class _LostWork(Exception):
    """The agent does not know the work an earlier attempt of the turn began (``_TurnNotes.work``):
    what became of it is unknown, and the hook decides whether the turn is sent again."""


@dataclass(frozen=True)
class _ArtifactPlace:
    """Where a hook keeps an artifact inventory: its files under ``root``, as the session
    ``session_id``, with the state ``checkpoint`` (``ArtifactManager.export_checkpoint``'s form)
    to restore, or None for a new inventory, whose session holds no files."""

    root: Path
    session_id: str
    checkpoint: dict[str, Any] | None
    lifetime: Literal["default", "keep"] | float = "default"
    """How long its artifacts live. ``default``: only a ``ttl`` or ``idle_ttl`` the program set
    ends one; ``keep``: nothing does; seconds: that long after it was made, whatever the program
    set. A setting restores an artifact the run recorded active by its creation time; one it
    recorded expired stays so."""


@dataclass(frozen=True)
class _PythonRun:
    """One Python execution in the program body, and the program bindings it can change."""

    kind: Literal["inline", "block", "side_effects", "directive"]
    frames: tuple[KediTraceFrame, ...]
    code: str
    runtime: KediRuntime
    env: dict[str, Any]

    def caught(self, error: BaseException) -> bool:
        """Whether the code dealt with the error of a request that it made."""
        from kedi.caught_errors import is_caught

        return is_caught(self.runtime, error)

    def names(self) -> frozenset[str]:
        """The names the code mentions. A binding it changes in place is one of them; a binding
        rebound by a function it calls (``global x``) need not be."""
        return _code_names(self.code)

    def bindings(self) -> dict[str, Any]:
        """Every program binding the code can write, by name, as its raw value: a pending
        promise stays a promise."""
        from kedi.lang.compiler.environment import build_python_env

        env = build_python_env(self.runtime, self.env)
        return {
            name: dict.__getitem__(env, name)
            for name in env.binding_owners()
            if dict.__contains__(env, name)
        }

    def rebind(self, rebound: Mapping[str, Any], changed: Mapping[str, Any]) -> None:
        """Leave the bindings as the code left them, from recorded values: ``rebound`` were
        assigned (a type contract already accepted them), ``changed`` were changed in place."""
        from kedi.lang.compiler.environment import ScopeFrame, build_python_env, write_owned_value

        owners = build_python_env(self.runtime, self.env).binding_owners()
        runtime_env = self.runtime._current_env.get()
        for values, assigned in ((rebound, True), (changed, False)):
            for name, value in values.items():
                owner = owners[name]
                if assigned:
                    write_owned_value(owner, name, value)
                else:
                    dict.__setitem__(owner, name, value)
                if (
                    not isinstance(self.env, ScopeFrame)
                    and isinstance(runtime_env, dict)
                    and runtime_env is not owner
                    and name in runtime_env
                ):
                    runtime_env[name] = value


@lru_cache(maxsize=4096)
def _code_names(code: str) -> frozenset[str]:
    try:
        tree = ast.parse(code.strip(), mode="eval")
    except SyntaxError:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return frozenset()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
    return frozenset(names)


def _model_name(model: Any) -> str:
    """A Pydantic AI model as a request names it: its provider and its own name."""
    return f"{model.system}:{model.model_name}"


class _Bodies(Protocol):
    """Runs the bodies of one ``> map:``."""

    def starts(
        self, index: int, engine: Engine, needs: Sequence[Future[Any]], body: Callable[[], None]
    ) -> Future[None]:
        """Start the body of that iteration after what it ``needs``, and return its future once the
        next one may start."""
        ...


class _Hook(Protocol):
    def run_started(self, runtime: KediRuntime) -> None: ...

    def run_finished(self, runtime: KediRuntime, error: BaseException | None) -> None: ...

    async def model_request(
        self, request: _ModelRequest, send: Callable[[], Awaitable[Any]]
    ) -> Any: ...

    def model_request_sync(self, request: _ModelRequest, send: Callable[[], Any]) -> Any: ...

    async def tool_call(self, call: _ToolCall, send: Callable[[], Awaitable[Any]]) -> Any: ...

    def tool_call_sync(self, call: _ToolCall, send: Callable[[], Any]) -> Any: ...

    def python(self, run: _PythonRun, execute: Callable[[], Any]) -> Any: ...

    def text(self, text: _Text, make: Callable[[], Any]) -> Any: ...

    def approval(self, call: _Approval, decide: Callable[[], Any]) -> Any: ...

    async def harness_turn(
        self, turn: _Turn, run: Callable[[bool, str | None, Any], Awaitable[Any]]
    ) -> Any: ...

    async def turn_work(self, notes: _TurnNotes) -> None: ...

    def harness_turn_sync(self, turn: _Turn, run: Callable[[bool, str | None], Any]) -> Any: ...

    async def harness_tool(self, call: _TurnCall, run: Callable[[], Awaitable[Any]]) -> Any: ...

    def harness_tool_sync(self, call: _TurnCall, run: Callable[[], Any]) -> Any: ...

    def artifact_inventory(self, artifacts: ArtifactManager) -> _ArtifactPlace | None: ...

    def hook_event(self, event: _HookEvent, run: Callable[[], Any]) -> Any: ...

    async def hook_event_async(
        self, event: _HookEvent, run: Callable[[], Awaitable[Any]]
    ) -> Any: ...

    async def approval_async(
        self, call: _Approval, decide: Callable[[], Awaitable[Any]]
    ) -> Any: ...

    def turn_step(self, step: _TurnStep, run: Callable[[], Any]) -> Any: ...

    async def turn_step_async(self, step: _TurnStep, run: Callable[[], Awaitable[Any]]) -> Any: ...

    def writes_back(self) -> None: ...

    def assigned(self, owner: dict[str, Any], name: str, previous: Any) -> None: ...

    def binding(self, frames: tuple[KediTraceFrame, ...]) -> AbstractContextManager[None]: ...

    def requested(self, future: Future[Any]) -> None: ...

    def waits(self) -> AbstractContextManager[None]: ...

    def bodies(self, frames: tuple[KediTraceFrame, ...]) -> _Bodies | None: ...


_hook: _Hook | None = None
_tool_attempts: ContextVar[list[int] | None] = ContextVar(
    "kedi_durability_tool_attempts", default=None
)
"""The tool attempts admitted in the current tool call, while a hook counts them."""
_artifacts_made: ContextVar[list[str] | None] = ContextVar(
    "kedi_durability_artifacts_made", default=None
)
"""The ids of the artifacts made in the current call, while a hook collects them."""
_live: ContextVar[bool] = ContextVar("kedi_durability_live", default=False)
"""Inside a handler Kedi runs live on every attempt (a history processor or its condition)."""
_runtimes: list[KediRuntime] = []
_imported: ContextVar[tuple[KediRuntime, ...]] = ContextVar("kedi_durability_imported", default=())
"""The imported modules' runtimes the current call runs through, outermost first."""


def _install(hook: _Hook) -> None:
    global _hook
    _hook = hook


def _uninstall() -> None:
    global _hook
    _hook = None


_turn_notes: ContextVar[_TurnNotes | None] = ContextVar("kedi_durability_turn", default=None)


def _in_turn() -> bool:
    notes = _turn_notes.get()
    return notes is not None and notes.active


def _active() -> _Hook | None:
    """The hook, unless the code runs inside a harness turn, which is a unit as a whole."""
    return None if _in_turn() else _hook


def _resumable() -> bool:
    """Whether the program may be resumed later, from what a hook recorded. Its requests send the
    whole conversation then, and do not go on from an answer the provider keeps (OpenAI's
    ``previous_response_id``): it may be gone by the time an attempt comes back to it."""
    return _hook is not None


def _turn_notes_in(*contexts: Context) -> _TurnNotes | None:
    """Notes for one harness run, set in each of ``contexts``, where its callbacks run. A harness
    run inside a turn shares the turn's notes: what it does is part of that turn."""
    if _hook is None or not _runtimes:
        return None
    notes = _turn_notes.get() if _in_turn() else _TurnNotes()
    for context in contexts:
        context.run(_turn_notes.set, notes)
    return notes


async def _harness_turn(
    adapter: str,
    subject: Mapping[str, Any],
    notes: _TurnNotes | None,
    send: Callable[[], Awaitable[Any]],
    *,
    unrecorded: str | None = None,
    resume: Callable[[], Awaitable[Any]] | None = None,
    call: Callable[[str, dict[str, Any], str | None], Any] | None = None,
    keeps: bool = False,
) -> Any:
    """One harness turn, through the hook if there is one. ``resume`` runs the turn instead when
    an earlier attempt of the program started it and never finished (the hook says so)."""
    hook = _hook
    if hook is None or notes is None or _in_turn():
        return await send()
    ran: list[bool] = []

    async def run(
        interrupted: bool = False, name: str | None = None, work: Any = None
    ) -> _TurnRecord:
        ran.append(True)
        notes.events.clear()
        notes.adapter = adapter
        notes.name = name
        notes.work = work
        notes.active = True
        token = _turn_notes.set(notes)
        try:
            value = await (resume if interrupted and resume is not None else send)()
        finally:
            _turn_notes.reset(token)
            notes.active = False
        return _TurnRecord(value, tuple(notes.events))

    turn = _Turn(_frames(), adapter, subject, unrecorded, notes, call, keeps)
    record = await hook.harness_turn(turn, run)
    return record.value if ran else _replayed_turn(record)


def _harness_turn_sync(
    adapter: str,
    subject: Mapping[str, Any],
    notes: _TurnNotes | None,
    send: Callable[[], Any],
    *,
    unrecorded: str | None = None,
    resume: Callable[[], Any] | None = None,
    call: Callable[[str, dict[str, Any], str | None], Any] | None = None,
    keeps: bool = False,
) -> Any:
    """The synchronous counterpart of :func:`_harness_turn`."""
    hook = _hook
    if hook is None or notes is None or _in_turn():
        return send()
    ran: list[bool] = []

    def run(interrupted: bool = False, name: str | None = None) -> _TurnRecord:
        ran.append(True)
        notes.events.clear()
        notes.adapter = adapter
        notes.name = name
        notes.active = True
        token = _turn_notes.set(notes)
        try:
            value = (resume if interrupted and resume is not None else send)()
        finally:
            _turn_notes.reset(token)
            notes.active = False
        return _TurnRecord(value, tuple(notes.events))

    turn = _Turn(_frames(), adapter, subject, unrecorded, notes, call, keeps)
    record = hook.harness_turn_sync(turn, run)
    return record.value if ran else _replayed_turn(record)


def _replayed_turn(record: _TurnRecord) -> Any:
    """A replayed turn's value, after what it did in Kedi is done again, in its order."""
    from kedi.agent_adapter.invocation import report_invocation
    from kedi.run_budget import admit_run_operation

    for kind, value in record.events:
        if kind == "admit":
            admit_run_operation(value)
        else:
            report_invocation(value)
    return record.value


def _turn_tool(tool: ToolSpec, call_id: str | None = None) -> ToolSpec:
    """``tool``, as a harness calls it inside its turn (``call_id``: the harness's id for the
    call, when it gives one): with a hook, each call made while the turn runs is handed to it
    (``harness_tool``), and runs outside the turn's notes, so what it does in Kedi passes the
    hook as a tool's steps do outside a turn."""
    if _hook is None:
        return tool
    from dataclasses import replace
    from functools import wraps

    from kedi.agent_adapter.tools.execution import _is_async_callable

    fn = tool.fn

    def turn_call(kwargs: dict[str, Any]) -> _TurnCall | None:
        notes = _turn_notes.get()
        if _hook is None or notes is None or not notes.active:
            return None
        return _TurnCall(
            notes.adapter,
            tool.name,
            kwargs,
            call_id,
            tool.risk,
            tool.proc is not None,
            notes,
            fn,
        )

    if _is_async_callable(fn):

        @wraps(fn)
        async def called_async(**kwargs: Any) -> Any:
            call = turn_call(kwargs)
            if call is None or _hook is None:
                return await fn(**kwargs)

            async def run() -> Any:
                token = _turn_notes.set(None)
                try:
                    return await fn(**kwargs)
                finally:
                    _turn_notes.reset(token)

            return await _hook.harness_tool(call, run)

        return replace(tool, fn=called_async)

    @wraps(fn)
    def called(**kwargs: Any) -> Any:
        call = turn_call(kwargs)
        if call is None or _hook is None:
            return fn(**kwargs)

        def run() -> Any:
            token = _turn_notes.set(None)
            try:
                return fn(**kwargs)
            finally:
                _turn_notes.reset(token)

        return _hook.harness_tool_sync(call, run)

    return replace(tool, fn=called)


_TURN_END_WAIT = 10.0
"""Seconds a stopped turn's callback waits for the turn's end."""


async def _unless_stopped() -> None:
    """Before a harness's callback answers it: when the run stopped inside the turn, this waits for
    the turn's end, which cancels the callback (``_TurnNotes.stopped``). It gives up in the end: a
    query inside a turn (a judge's, in an approval) shares the turn's notes, and nothing may cancel
    its callbacks."""
    notes = _turn_notes.get()
    if notes is not None and notes.stopped.is_set():
        await asyncio.sleep(_TURN_END_WAIT)


async def _turn_work(notes: _TurnNotes | None, work: Any) -> None:
    """The agent named the turn's work, which the hook records before the turn goes on; or, with
    None, that work has ended. Empty, the turn's message is on its way to the agent. ``notes`` are
    the turn's own: a request inside another turn (a judge's) is part of that one, and its work is
    not followed."""
    hook = _hook
    if hook is None or notes is None or not notes.active or notes.work == work:
        return
    notes.work = work
    if work:
        await hook.turn_work(notes)


def _noted_invocation(usage: Any) -> None:
    """``report_invocation`` reported ``usage``."""
    notes = _turn_notes.get()
    if notes is not None and notes.active:
        notes.events.append(("usage", usage))


def _turn_step(step: str, *code: Any) -> _TurnStep | None:
    """A hook's or an approval's step for a tool of a harness's own, inside the harness's turn
    (None outside one)."""
    notes = _turn_notes.get()
    if notes is None or not notes.active:
        return None
    return _TurnStep(notes, f"{step} of the {notes.adapter} turn", code)


def _approval_call(request: Any, handler: Any) -> _Approval | None:
    if _hook is None or not _runtimes:
        return None
    from kedi.agent_adapter.tools.records import current_tool_call_tracker

    tracker = current_tool_call_tracker()
    return _Approval(
        _frames(),
        tracker.tool_call_id if tracker is not None else None,
        request.tool_name,
        dict(request.arguments),
        request.risk,
        handler,
    )


_EVENT_FIELDS = (
    "tool_name",
    "native_tool_name",
    "origin",
    "arguments",
    "content",
    "result",
    "error_type",
    "error_message",
)


def _hook_call(event: Any, handlers: tuple[Any, ...]) -> _HookEvent | None:
    if _hook is None or not _runtimes:
        return None
    subject = {name: getattr(event, name) for name in _EVENT_FIELDS if hasattr(event, name)}
    call_id = getattr(event, "tool_call_id", None)
    return _HookEvent(_frames(), event.event, call_id, subject, handlers)


def _hook_event(event: Any, handlers: tuple[Any, ...], run: Callable[[], Any]) -> Any:
    """A hook event's result: its chain (``handlers``) run, or a recorded result."""
    call = _hook_call(event, handlers)
    hook = _hook
    if call is None or hook is None:
        return run()
    step = _turn_step(f"{call.event} hooks", *handlers)
    return hook.hook_event(call, run) if step is None else hook.turn_step(step, run)


async def _hook_event_async(
    event: Any, handlers: tuple[Any, ...], run: Callable[[], Awaitable[Any]]
) -> Any:
    call = _hook_call(event, handlers)
    hook = _hook
    if call is None or hook is None:
        return await run()
    step = _turn_step(f"{call.event} hooks", *handlers)
    if step is not None:
        return await hook.turn_step_async(step, run)
    return await hook.hook_event_async(call, run)


def _restored(handler: Any, request: Any, decision: Any) -> Any:
    restore = getattr(handler, "restore", None)
    if callable(restore):
        restore(request, decision)
    return decision


def _approval(request: Any, handler: Any, decide: Callable[[], Any]) -> Any:
    """A dynamic handler's approval decision, through the hook if there is one."""
    call = _approval_call(request, handler)
    hook = _hook
    if call is None or hook is None:
        return decide()
    step = _turn_step(f"approval of {call.tool}", handler)
    if step is not None:
        return hook.turn_step(step, decide)
    asked: list[bool] = []

    def ask() -> Any:
        asked.append(True)
        return decide()

    decision = hook.approval(call, ask)
    return decision if asked else _restored(handler, request, decision)


async def _approval_async(request: Any, handler: Any, decide: Callable[[], Awaitable[Any]]) -> Any:
    """The async counterpart of :func:`_approval`."""
    call = _approval_call(request, handler)
    hook = _hook
    if call is None or hook is None:
        return await decide()
    step = _turn_step(f"approval of {call.tool}", handler)
    if step is not None:
        return await hook.turn_step_async(step, decide)
    asked: list[bool] = []

    async def ask() -> Any:
        asked.append(True)
        return await decide()

    decision = await hook.approval_async(call, ask)
    return decision if asked else _restored(handler, request, decision)


@contextmanager
def _counting_tool_attempts() -> Generator[list[int], None, None]:
    """Count the tool attempts admitted inside: ``[n]``, also from a tool body that runs on
    another thread (it holds the same list)."""
    counter = [0]
    token = _tool_attempts.set(counter)
    try:
        yield counter
    finally:
        _tool_attempts.reset(token)


def _noted_admission(dimension: str) -> None:
    """``admit_run_operation`` admitted one operation."""
    counter = _tool_attempts.get()
    if counter is not None and dimension == "tool_attempt":
        counter[0] += 1
    notes = _turn_notes.get()
    if notes is not None and notes.active:
        notes.events.append(("admit", dimension))


@contextmanager
def _collecting_artifacts() -> Generator[list[str], None, None]:
    """Collect the ids of the artifacts Kedi makes inside (a tool result over the artifacts
    threshold, for one) in an inventory the hook did not place: a hook can tell that a call made
    one its record would not restore."""
    made: list[str] = []
    token = _artifacts_made.set(made)
    try:
        yield made
    finally:
        _artifacts_made.reset(token)


def _placed_artifacts(artifacts: ArtifactManager) -> _ArtifactPlace | None:
    """Where the hook keeps ``artifacts``, an inventory opened without a session of its own."""
    return _hook.artifact_inventory(artifacts) if _hook is not None else None


def _noted_artifact(ref_id: str, *, placed: bool) -> None:
    """The artifact manager made the artifact ``ref_id``, in an inventory the hook placed or not.
    A harness turn's tools run in contexts of their own, so the turn's notes name it too."""
    if placed:
        return
    made = _artifacts_made.get()
    if made is not None:
        made.append(ref_id)
    notes = _turn_notes.get()
    if notes is not None and notes.active:
        notes.events.append(("artifact", ref_id))


def _admit_tool_attempts(count: int) -> None:
    """Charge the attempts a replayed tool call made, as when it ran."""
    from kedi.run_budget import admit_run_operation

    for _ in range(count):
        admit_run_operation("tool_attempt")


def _python(
    runtime: KediRuntime,
    kind: Literal["inline", "block", "side_effects", "directive"],
    code: str,
    env: dict[str, Any],
    execute: Callable[[], Any],
    *,
    at: KediTraceFrame | None = None,
) -> Any:
    """Run one Python execution of a running program through the hook, if there is one. ``at``:
    a frame of its own (a directive's value has none on the trace stack), for its name only."""
    hook = _hook
    if (
        hook is None
        or _in_turn()
        or _live.get()
        or (runtime not in _runtimes and runtime not in _imported.get())
    ):
        # Python inside a harness turn (a judge's, a handler's) is part of the turn; Python in a
        # handler that runs live returns live objects (a history processor's messages).
        return execute()
    frames = _frames() + ((at,) if at is not None else ())
    return hook.python(_PythonRun(kind, frames, code, runtime, env), execute)


def _shown(value: Any, subject: str, make: Callable[[], Any]) -> Any:
    """What a template shows of a value, made by ``make``: through the hook, if there is one and
    other code can change the value. (Media are the value itself: what is shown is their name.)"""
    hook = _hook
    if hook is None or not _runtimes or _in_turn() or _live.get():
        return make()
    from .media import contains_media
    from .text_form import is_structured

    frames = _frames()
    if not frames or not is_structured(value) or contains_media(value):
        return make()
    return hook.text(_Text(frames, subject), make)


def _as_it_comes(show: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """``show`` for a value that is still to come: it is shown as the request that gives it ends,
    which is no step of the program."""

    def shown(value: Any) -> Any:
        with _running_live():
            return show(value)

    return shown


def _writes_back() -> None:
    """The Python code that runs here is over, and the bindings it assigned get their values now."""
    if _hook is not None:
        _hook.writes_back()


def _noted_assignment(owner: dict[str, Any], name: str, previous: Any) -> None:
    """A binding of ``owner`` that exists was assigned a value (``[x] := ...``, or Python's) in
    place of ``previous``."""
    if _hook is not None:
        _hook.assigned(owner, name, previous)


def _binding(line: Any) -> AbstractContextManager[None]:
    """Around a statement that gives the value of ``line``, one Python execution, to a binding,
    inside the statement's frame. (A text is no line's value: ``None``.)"""
    return nullcontext() if _hook is None or line is None else _hook.binding(_frames())


def _bodies() -> _Bodies | None:
    """What runs the bodies of the running ``> map:``, if that is not the map itself."""
    hook = _active()
    return None if hook is None or not _runtimes else hook.bodies(_frames())


def _requested(future: Future[Any]) -> None:
    """The running code made a request, which ``future`` ends with, and goes on."""
    if _hook is not None:
        _hook.requested(future)


def _waits() -> AbstractContextManager[None]:
    """Around a wait of the running code for an answer that has not come."""
    return nullcontext() if _hook is None else _hook.waits()


def _scopes() -> list[tuple[KediRuntime, dict[str, Any]]]:
    """The scopes the running statement sees, innermost first, then the top-level scopes of the
    programs it runs in (an imported module's, the main program's), each with its runtime: what
    Python a call runs (a handler, a tool) can reach of the program is bound in them."""
    running = (*reversed(_imported.get()), *_runtimes[-1:])
    found: dict[int, tuple[KediRuntime, dict[str, Any]]] = {}
    starts: list[tuple[KediRuntime, Any]] = [(r, r._current_env.get()) for r in running[:1]]
    for runtime, scope in (*starts, *((r, r._globals_env) for r in running)):
        scope = getattr(scope, "scope", scope)  # a deferred job reads a copy of its scope
        while isinstance(scope, dict) and id(scope) not in found:
            found[id(scope)] = runtime, scope
            scope = getattr(scope, "parent", None)
    return list(found.values())


@contextmanager
def _running_live() -> Generator[None, None, None]:
    """A handler Kedi calls on every attempt, recorded or not, such as a history processor: the
    Python it runs is not handed to the hook, since what it returns must be the live objects."""
    token = _live.set(True)
    try:
        yield
    finally:
        _live.reset(token)


def _directive_value(
    runtime: KediRuntime,
    code: str,
    env: dict[str, Any],
    execute: Callable[[], Any],
    *,
    label: str,
    span: Any = None,
) -> Any:
    """A directive's value computed by Python, through the hook."""
    from kedi.errors import KediTraceFrame

    frame = KediTraceFrame(kind="directive_value", label=label, span=span)
    if runtime in _runtimes or runtime in _imported.get():
        return _python(runtime, "directive", code, env, execute, at=frame)
    # An imported definition's value, read where the program uses it.
    with _entering(runtime):
        return _python(runtime, "directive", code, env, execute, at=frame)


@contextmanager
def _entering(runtime: KediRuntime) -> Generator[None, None, None]:
    """Run an imported module's procedure inside the calling program's units."""
    if _hook is None or not _runtimes:
        yield
        return
    token = _imported.set((*_imported.get(), runtime))
    try:
        yield
    finally:
        _imported.reset(token)


def _frames() -> tuple[KediTraceFrame, ...]:
    """The trace frames of the innermost running program, then those of each imported module the
    call runs through, in the caller's context."""
    if not _runtimes:
        return ()
    frames = _runtimes[-1].current_trace_frames()
    for runtime in _imported.get():
        frames += runtime.current_trace_frames()
    return frames


@contextmanager
def _running(runtime: KediRuntime) -> Generator[None, None, None]:
    hook = _hook
    if hook is None:
        yield
        return
    _runtimes.append(runtime)
    error: BaseException | None = None
    try:
        hook.run_started(runtime)
        yield
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            hook.run_finished(runtime, error)
        finally:
            _runtimes.remove(runtime)
