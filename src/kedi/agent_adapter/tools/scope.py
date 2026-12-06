from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Generator, Sequence

from .errors import RequiredToolCallError
from .specs import ToolSpec


@dataclass(slots=True)
class RequiredToolCalls:
    """Track tools that must return before an adapter response can be accepted.

    Each group needs one of its tools to return: a tool marked ``required_before_output`` is a
    group of its own, and tools sharing a ``required_group`` (an `@a | @b` capture) are one group.
    """

    groups: tuple[frozenset[str], ...]
    attempted: set[str] = field(default_factory=set)
    returned: set[str] = field(default_factory=set)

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


def required_groups(tools: Sequence[ToolSpec]) -> tuple[frozenset[str], ...]:
    """The required groups of ``tools``: one per ``required_before_output`` tool, and one per
    ``required_group`` (the tools of an `@a | @b` capture)."""
    singles: list[frozenset[str]] = []
    grouped: dict[str, set[str]] = {}
    for tool in tools:
        metadata = tool.metadata or {}
        if metadata.get("required_before_output") is not True:
            continue
        key = metadata.get("required_group")
        if key is None:
            singles.append(frozenset({tool.name}))
        else:
            grouped.setdefault(str(key), set()).add(tool.name)
    return (*singles, *(frozenset(names) for names in grouped.values()))


_required_tool_calls: ContextVar[RequiredToolCalls | None] = ContextVar(
    "kedi_required_tool_calls",
    default=None,
)

_defer_artifact_admission: ContextVar[bool] = ContextVar(
    "kedi_defer_artifact_admission",
    default=False,
)

_artifact_admission_context: ContextVar[tuple[Any, Any] | None] = ContextVar(
    "kedi_artifact_admission_context",
    default=None,
)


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


def validate_required_tool_calls() -> None:
    """Reject an adapter result if a required tool did not return successfully."""

    state = _required_tool_calls.get()
    if state is None or not state.missing():
        return
    missing_groups = state.missing()
    missing = ", ".join(_listing(group) for group in missing_groups)
    if any(group & state.attempted for group in missing_groups):
        raise RequiredToolCallError(
            f"Required tool {missing} did not complete successfully; the adapter response "
            "cannot be accepted"
        )
    raise RequiredToolCallError(
        f"Required tool {missing} was not called; the adapter response cannot be accepted"
    )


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
