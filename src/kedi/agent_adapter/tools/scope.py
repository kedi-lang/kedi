from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Generator, Mapping, Sequence

from .errors import RequiredToolCallError
from .specs import ToolSpec


@dataclass(slots=True)
class RequiredToolCalls:
    """Track tools that must return before an adapter response can be accepted.

    Each group needs one of its tools to return: a tool marked ``required_before_output`` is a
    group of its own unless it only belongs to ``required_groups`` (the `@a | @b` captures it is a
    choice of); the tools sharing one of those keys are one group.
    """

    groups: tuple[frozenset[str], ...]
    attempted: set[str] = field(default_factory=set)
    returned: set[str] = field(default_factory=set)
    # Tool name -> the error its last failed call raised.
    errors: dict[str, str] = field(default_factory=dict)
    # Tool name -> why an approval denied its last call ("" without a reason).
    denied: dict[str, str] = field(default_factory=dict)

    @property
    def names(self) -> frozenset[str]:
        return frozenset().union(*self.groups)

    def missing(self) -> tuple[frozenset[str], ...]:
        """The groups none of whose tools has returned."""
        return missing_groups(self.groups, self.returned)

    def correction(self) -> str | None:
        """What a correction turn tells the model when required tools are missing."""
        return required_correction(self.groups, returned=self.returned, attempted=self.attempted)


def missing_groups(
    groups: Sequence[frozenset[str]], returned: set[str] | frozenset[str]
) -> tuple[frozenset[str], ...]:
    return tuple(group for group in groups if not group & returned)


def required_correction(
    groups: Sequence[frozenset[str]],
    *,
    returned: set[str] | frozenset[str],
    attempted: set[str] | frozenset[str],
) -> str | None:
    """Kedi's correction turn naming the required groups no call has satisfied, or ``None``."""
    from ..request.prompts import required_tools_correction

    missing = missing_groups(groups, returned)
    if not missing:
        return None
    return required_tools_correction(
        [_listing(group) for group in missing],
        attempted=any(group & attempted for group in missing),
    )


def _listing(group: frozenset[str]) -> str:
    return " or ".join(sorted(group))


def required_alone(tool: ToolSpec) -> bool:
    """Whether ``tool`` is a required group of its own: required, and not only a choice of
    `@a | @b` captures."""
    metadata = tool.metadata or {}
    return metadata.get("required_before_output") is True and (
        metadata.get("required_alone") is True or not metadata.get("required_groups")
    )


def required_groups(tools: Sequence[ToolSpec]) -> tuple[frozenset[str], ...]:
    """The required groups of ``tools``: one per tool required on its own, and one per key of
    ``required_groups`` (the tools of an `@a | @b` capture). A tool may be in several."""
    groups: dict[frozenset[str], None] = {}
    grouped: dict[str, set[str]] = {}
    for tool in tools:
        metadata = tool.metadata or {}
        if metadata.get("required_before_output") is not True:
            continue
        if required_alone(tool):
            groups[frozenset({tool.name})] = None
        for key in metadata.get("required_groups") or ():
            grouped.setdefault(str(key), set()).add(tool.name)
    groups.update((frozenset(names), None) for names in grouped.values())
    return tuple(groups)


_required_tool_calls: ContextVar[RequiredToolCalls | None] = ContextVar(
    "kedi_required_tool_calls",
    default=None,
)

# While a captured tool runs: what its own function returned, reported by the artifact wrapper
# before a large result becomes a reference.
_own_results: ContextVar[list[Any] | None] = ContextVar("kedi_tool_own_results", default=None)

_defer_artifact_admission: ContextVar[bool] = ContextVar(
    "kedi_defer_artifact_admission",
    default=False,
)

_artifact_admission_context: ContextVar[tuple[Any, Any] | None] = ContextVar(
    "kedi_artifact_admission_context",
    default=None,
)


@contextmanager
def collect_own_result() -> Generator[list[Any], None, None]:
    """Collect what the tool called in this block returned itself (an `@` capture holds the
    procedure's value, not the artifact reference the model gets). The last report is the
    tool's own: tools it calls in turn report before it returns."""

    box: list[Any] = []
    token = _own_results.set(box)
    try:
        yield box
    finally:
        _own_results.reset(token)


def report_own_result(result: Any) -> None:
    """Report a tool function's own result to the capture collecting it, if any."""

    box = _own_results.get()
    if box is not None:
        box.append(result)


def results_go_to_code() -> bool:
    """Whether tool results now go to CodeMode code rather than to the model."""

    return _defer_artifact_admission.get()


@contextmanager
def defer_artifact_admission() -> Generator[None, None, None]:
    """Keep nested tool results raw until an owning composite tool returns."""

    token = _defer_artifact_admission.set(True)
    try:
        yield
    finally:
        _defer_artifact_admission.reset(token)


@contextmanager
def artifact_admission_scope(*, manager: Any, policy: Any) -> Generator[None, None, None]:
    """Expose live artifact resources to adapter-native tool middleware."""

    token = _artifact_admission_context.set((manager, policy))
    try:
        yield
    finally:
        _artifact_admission_context.reset(token)


def current_artifact_admission() -> tuple[Any, Any] | None:
    """Return the active process-local artifact boundary, if one exists."""

    return _artifact_admission_context.get()


def current_required_tool_calls() -> RequiredToolCalls | None:
    """Return the required-tool state for the active adapter turn."""

    return _required_tool_calls.get()


def required_tool_calls_for(tools: Sequence[ToolSpec]) -> RequiredToolCalls | None:
    """The required-tool state a run with ``tools`` registered is bound by: the current call's,
    when the run offers its required tools as its own. A run started inside one of the call's
    tools, or a child with tools of its own, is not bound by the call."""

    state = _required_tool_calls.get()
    if state is None or not set(state.groups) <= set(required_groups(tools)):
        return None
    return state


@contextmanager
def required_tool_call_scope(
    tools: Sequence[ToolSpec],
    *,
    inherit: bool = False,
) -> Generator[None, None, None]:
    """Track required tools in an isolated frame, optionally reusing an adapter-owned frame."""

    groups = required_groups(tools)
    current = _required_tool_calls.get()
    if inherit and current is not None and set(current.groups) == set(groups):
        yield
        return

    token = _required_tool_calls.set(RequiredToolCalls(groups) if groups else None)
    try:
        yield
    finally:
        _required_tool_calls.reset(token)


def required_tool_error(
    groups: Sequence[frozenset[str]],
    *,
    returned: set[str] | frozenset[str],
    attempted: set[str] | frozenset[str],
    errors: Mapping[str, str] | None = None,
    denied: Mapping[str, str] | None = None,
) -> RequiredToolCallError | None:
    """The error that ends a call whose required groups no call satisfied, the same on every
    adapter, or ``None``: the tool was not called, was denied, or failed (with its error)."""

    missing = missing_groups(groups, returned)
    if not missing:
        return None
    names = ", ".join(_listing(group) for group in missing)
    failed = sorted({name for group in missing for name in group & attempted})
    refused = sorted({name for group in missing for name in group if name in (denied or {})})
    if not failed and refused:
        reasons = [f"{name}: {denied[name]}" for name in refused if denied and denied[name]]
        detail = f" ({'; '.join(reasons)})" if reasons else ""
        return RequiredToolCallError(
            f"Required tool {names} was denied{detail}; the adapter response cannot be accepted"
        )
    if not failed:
        return RequiredToolCallError(
            f"Required tool {names} was not called; the adapter response cannot be accepted"
        )
    reasons = [f"{name}: {errors[name]}" for name in failed if errors and name in errors]
    detail = f" ({'; '.join(reasons)})" if reasons else ""
    return RequiredToolCallError(
        f"Required tool {names} did not complete successfully{detail}; the adapter response "
        "cannot be accepted"
    )


def note_denied_tool(name: str, reason: str | None) -> None:
    """Record that an approval denied a call of ``name``, for the call's final error."""

    state = _required_tool_calls.get()
    if state is not None and name in state.names:
        state.denied[name] = reason or ""


def validate_required_tool_calls() -> None:
    """Reject an adapter result if a required tool did not return successfully."""

    state = _required_tool_calls.get()
    if state is None:
        return
    error = required_tool_error(
        state.groups,
        returned=state.returned,
        attempted=state.attempted,
        errors=state.errors,
        denied=state.denied,
    )
    if error is not None:
        raise error


class ToolScope:
    def __init__(self) -> None:
        self._scoped_tools: ContextVar[tuple[Any, ...]] = ContextVar(
            "kedi_scoped_tools", default=()
        )

    @contextmanager
    def tool_scope(self, tools: Sequence[Any] = ()) -> Generator[None, None, None]:
        token = self._scoped_tools.set(())
        try:
            for tool in tools:
                self.register_tool(tool)
            yield
        finally:
            self._scoped_tools.reset(token)

    def register_tool(self, tool: Any) -> None:
        current = self._scoped_tools.get()
        name = getattr(tool, "name", None)
        if name is not None:
            current = tuple(
                registered for registered in current if getattr(registered, "name", None) != name
            )
        self._scoped_tools.set((*current, tool))

    @property
    def scoped_tools(self) -> tuple[Any, ...]:
        return self._scoped_tools.get()
