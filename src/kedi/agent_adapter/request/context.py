from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Generator, Mapping

from .models import AgentRunRequest, InstructionPart, RenderedRequest

if TYPE_CHECKING:
    from kedi.agent_profile import CodeModeSettings

    from ..codemode.snapshots import SandboxSnapshots
    from .media import MediaAttachment, MediaNamer

_CURRENT_AGENT_RUN_REQUEST: ContextVar[AgentRunRequest | None] = ContextVar(
    "kedi_current_agent_run_request",
    default=None,
)


@dataclass(slots=True)
class _PromptMediaClaim:
    media: tuple[MediaAttachment, ...]
    taken: bool = False


_PROMPT_MEDIA: ContextVar[_PromptMediaClaim | None] = ContextVar(
    "kedi_prompt_media",
    default=None,
)


_TOOL_MEDIA_NAMER: ContextVar[MediaNamer | None] = ContextVar(
    "kedi_tool_media_namer",
    default=None,
)
# How many media the namer held when the request began: CodeMode attaches only media that
# tools returned during the request.
_TOOL_MEDIA_START: ContextVar[int] = ContextVar("kedi_tool_media_start", default=0)
_TASK_INSTRUCTIONS: ContextVar[tuple[InstructionPart, ...]] = ContextVar(
    "kedi_task_instructions", default=()
)
_CONVERSATION_NAMER: ContextVar[MediaNamer | None] = ContextVar(
    "kedi_conversation_media_namer",
    default=None,
)
_CONVERSATION_SANDBOXES: ContextVar[SandboxSnapshots | None] = ContextVar(
    "kedi_conversation_sandbox_snapshots",
    default=None,
)


def tool_media_namer() -> MediaNamer:
    """The namer for media that tools return in the current request.

    One namer serves every tool call of a request, so ``snap_result_1`` and
    ``snap_result_2`` stay apart; outside a request each call gets its own.
    """

    from .media import MediaNamer

    return _TOOL_MEDIA_NAMER.get() or MediaNamer()


def request_tool_media() -> tuple[MediaAttachment, ...]:
    """The media tools returned during the current request, named by its namer."""

    return tool_media_namer().attachments[_TOOL_MEDIA_START.get() :]


@contextmanager
def conversation_media_scope(namer: MediaNamer | None) -> Generator[None, None, None]:
    """Name the requests inside this scope with ``namer``: a conversation's, or ``None``.

    Every Kedi request sets it, so a nested call outside the conversation never inherits it.
    """

    token = _CONVERSATION_NAMER.set(namer)
    try:
        yield
    finally:
        _CONVERSATION_NAMER.reset(token)


@contextmanager
def conversation_sandbox_scope(
    snapshots: SandboxSnapshots | None,
) -> Generator[None, None, None]:
    """Keep the sandbox snapshots of requests inside this scope in ``snapshots``: a
    conversation's, or ``None``. Every Kedi request sets it, like its media namer."""

    token = _CONVERSATION_SANDBOXES.set(snapshots)
    try:
        yield
    finally:
        _CONVERSATION_SANDBOXES.reset(token)


def run_sandbox_snapshots(settings: CodeModeSettings) -> SandboxSnapshots | None:
    """Where the CodeMode run an adapter starts here keeps its sandbox snapshots.

    ``None`` unless ``snapshots`` is enabled. Inside a conversation they last as long as it
    does; any other run gets its own, so they last for the call.
    """

    if not settings.snapshots:
        return None
    from ..codemode.snapshots import SandboxSnapshots

    return _CONVERSATION_SANDBOXES.get() or SandboxSnapshots()


def prompt_media() -> tuple[MediaAttachment, ...]:
    """The attachments of the prompt the current native run sends, taken or not.

    A subagent task's child receives its attachments here rather than through a request.
    """

    claim = _PROMPT_MEDIA.get()
    return () if claim is None else claim.media


@contextmanager
def tool_media_scope() -> Generator[None, None, None]:
    """Keep tool media names unique in an adapter run started outside a Kedi request."""

    if _TOOL_MEDIA_NAMER.get() is not None:
        yield
        return
    from .media import MediaNamer

    token = _TOOL_MEDIA_NAMER.set(MediaNamer())
    try:
        yield
    finally:
        _TOOL_MEDIA_NAMER.reset(token)


_REQUEST_OBSERVERS: ContextVar[tuple[Callable[[RenderedRequest], None], ...]] = ContextVar(
    "kedi_request_observers", default=()
)


@contextmanager
def observe_requests(
    callback: Callable[[RenderedRequest], None],
) -> Generator[None, None, None]:
    """Call ``callback`` with each request Kedi hands an adapter inside this scope, as the
    model would see it: Kedi's own calls, and the subagent children it runs.

    It reports one request per call, as Kedi renders it. The model requests an adapter makes
    within that call (an agent's tool round trips, an output retry, a fallback model) are not
    reported again; count those at the model. The conformance kit uses it to compare what Kedi
    rendered with what reached the wire.
    """

    token = _REQUEST_OBSERVERS.set((*_REQUEST_OBSERVERS.get(), callback))
    try:
        yield
    finally:
        _REQUEST_OBSERVERS.reset(token)


@contextmanager
def agent_run_request_scope(
    request: AgentRunRequest, *, output_schema: Mapping[str, Any] | None = None
) -> Generator[None, None, None]:
    """Expose one immutable semantic request while its adapter call is active; observers see
    ``output_schema`` when the call sends a schema of its own (a direct request)."""

    notify_request_observers(lambda: request.render(output_schema=output_schema))
    token = _CURRENT_AGENT_RUN_REQUEST.set(request)
    # A request a subagent child makes through Kedi is a request of its own.
    entry_token = _SUBAGENT_ENTRY.set(False)
    media_token = _PROMPT_MEDIA.set(
        _PromptMediaClaim(request.prompt.media) if request.prompt.media else None
    )
    from .media import MediaNamer

    # A conversation's requests share its namer, so tool media never take an earlier name.
    namer = _CONVERSATION_NAMER.get() or MediaNamer()
    # A tool's media never take a prompt attachment's name: a model names either one.
    namer.reserve(attachment.name for attachment in request.prompt.media)
    namer_token = _TOOL_MEDIA_NAMER.set(namer)
    start_token = _TOOL_MEDIA_START.set(len(namer.attachments))
    try:
        yield
    finally:
        _TOOL_MEDIA_START.reset(start_token)
        _TOOL_MEDIA_NAMER.reset(namer_token)
        _PROMPT_MEDIA.reset(media_token)
        _SUBAGENT_ENTRY.reset(entry_token)
        _CURRENT_AGENT_RUN_REQUEST.reset(token)


def notify_request_observers(render: Callable[[], RenderedRequest]) -> None:
    """Hand a request to the observers of :func:`observe_requests`, rendered only if any."""

    if observers := _REQUEST_OBSERVERS.get():
        rendered = render()
        for observer in observers:
            observer(rendered)


def current_agent_run_request() -> AgentRunRequest | None:
    """Return the semantic request currently being lowered, when available."""

    return _CURRENT_AGENT_RUN_REQUEST.get()


_SUBAGENT_ENTRY: ContextVar[bool] = ContextVar("kedi_subagent_entry", default=False)


def has_current_request() -> bool:
    """Whether :func:`current_request` has a request for the adapter call in progress.

    False outside a Kedi call, and when Kedi calls ``invoke``, ``produce`` or
    ``produce_subagent`` to run a subagent child: use the call's arguments then.
    """

    return not _SUBAGENT_ENTRY.get() and _CURRENT_AGENT_RUN_REQUEST.get() is not None


def current_request() -> AgentRunRequest:
    """The request Kedi is making through the adapter, inside ``produce`` and ``invoke``.

    ``current_request().render()`` gives everything the model sees. Raises outside a Kedi
    call, and when Kedi runs a subagent child (its ``invoke``, ``produce`` or
    ``produce_subagent``), whose request is its parent's; check :func:`has_current_request`
    and use the call's arguments there.
    """

    if _SUBAGENT_ENTRY.get():
        raise RuntimeError(
            "current_request() is not available while Kedi runs a subagent child; check "
            "has_current_request() and use the call's arguments"
        )
    request = _CURRENT_AGENT_RUN_REQUEST.get()
    if request is None:
        raise RuntimeError("current_request() is only available inside an adapter call Kedi makes")
    return request


@contextmanager
def subagent_entry_scope() -> Generator[None, None, None]:
    """Mark a subagent entry point: the parent's request is not the child's."""

    token = _SUBAGENT_ENTRY.set(True)
    try:
        yield
    finally:
        _SUBAGENT_ENTRY.reset(token)


@contextmanager
def prompt_media_scope(media: tuple[MediaAttachment, ...]) -> Generator[None, None, None]:
    """Give ``media`` to the first native run started inside this scope, as a request does.

    A subagent task's attachments travel this way: the child's run starts in a copy of this
    context and takes them; the parent's own runs are outside the scope.
    """

    token = _PROMPT_MEDIA.set(_PromptMediaClaim(media) if media else None)
    try:
        yield
    finally:
        _PROMPT_MEDIA.reset(token)


def take_prompt_media() -> tuple[MediaAttachment, ...]:
    """Claim the current request's attachments for the native run that sends its prompt.

    Adapter methods keep their ``prompt: str`` signatures, so attachments travel through the
    request scope. The first native run inside the scope takes them; runs nested in it (tool
    calls, subagents) get none.
    """

    claim = _PROMPT_MEDIA.get()
    if claim is None or claim.taken:
        return ()
    claim.taken = True
    return claim.media


@contextmanager
def task_instructions_scope(parts: tuple[InstructionPart, ...]) -> Generator[None, None, None]:
    """Give ``parts`` to the subagent child started inside this scope, ahead of its profile's.

    A ``> task`` with captures is a template, and its child gets the template's rules as a
    top-level template request does. The child's run starts in a copy of this context.
    """

    token = _TASK_INSTRUCTIONS.set(parts)
    try:
        yield
    finally:
        _TASK_INSTRUCTIONS.reset(token)


def take_task_instructions() -> tuple[InstructionPart, ...]:
    """Claim the task's instruction parts for the child whose context this is; the children it
    starts in turn get none."""

    parts = _TASK_INSTRUCTIONS.get()
    _TASK_INSTRUCTIONS.set(())
    return parts


__all__ = [
    "agent_run_request_scope",
    "conversation_media_scope",
    "conversation_sandbox_scope",
    "current_agent_run_request",
    "current_request",
    "has_current_request",
    "observe_requests",
    "prompt_media",
    "prompt_media_scope",
    "request_tool_media",
    "run_sandbox_snapshots",
    "subagent_entry_scope",
    "take_prompt_media",
    "take_task_instructions",
    "task_instructions_scope",
    "tool_media_namer",
    "tool_media_scope",
]
