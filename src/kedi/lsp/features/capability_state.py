from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeVar, cast

from kedi.agent_adapter.hooks.models import HOOK_EVENT_NAMES
from kedi.agent_adapter.meta import (
    AdapterCapabilities,
    AdapterCapability,
    AgentAdapterKind,
    HookCapabilityEvent,
)
from kedi.agent_adapter.registry import (
    SelectionDirective,
    adapter_capabilities,
    adapter_factory,
    selection_error,
)
from kedi.lang.ast import (
    ArtifactsField,
    GuardsDirectiveStmt,
    HistoryDirectiveStmt,
    HooksDirectiveStmt,
    ProfileDefStmt,
    ProfileGuardsEntry,
    ProfileHistoryEntry,
    ProfileHooksEntry,
    ProfileRequiresEntry,
    RequiresDirectiveStmt,
    SettingsField,
    Span,
    iter_profile_bodies,
)


@dataclass(frozen=True)
class _AdapterDiagnosticState:
    shortname: str | None = None
    kind: AgentAdapterKind | None = None
    unknown_selection: bool = False
    approval_loc: Span | None = None
    approval_plain_value: str | None = None
    hooks_loc: Span | None = None
    hooks_enabled: bool | None = None
    hook_events: frozenset[HookCapabilityEvent] = frozenset()
    cleared_hook_events: frozenset[HookCapabilityEvent] = frozenset()
    # The events `> guards:` hold (#239), and where the latest one was written.
    guards_loc: Span | None = None
    guard_events: frozenset[HookCapabilityEvent] = frozenset()
    history_loc: Span | None = None
    history_enabled: bool | None = None
    history_processor_loc: Span | None = None
    history_processor_enabled: bool | None = None
    history_condition_loc: Span | None = None
    history_condition_enabled: bool | None = None
    codemode_loc: Span | None = None
    codemode_enabled: bool | None = None
    codemode_submit_outputs: bool = False
    fallback_loc: Span | None = None
    fallback_enabled: bool | None = None
    requirements: tuple[tuple[AdapterCapability, Span | None], ...] = ()
    # #172: the scope's call mode (``> agent:`` agent, ``> adapter:`` direct; ``None`` is the
    # default, direct), its agent-only directives, and the tools it offers whose result a
    # field might need (a direct-mode answer is written before they run): the name `> use:`
    # gives, the name the model sees (a procedure's `> tool: name:`), and where.
    mode: Literal["direct", "agent"] | None = None
    agent_only: tuple[tuple[str, Span], ...] = ()
    result_tools: tuple[tuple[str, str, Span], ...] = ()
    # Every name a `> use:` in scope names, a procedure or a profile: what an `@` capture can
    # bind (``K-CAPTURE-TOOL``).
    used_names: frozenset[str] = frozenset()


def _profile_adapter_state(profile: ProfileDefStmt) -> _AdapterDiagnosticState:
    members: list[
        tuple[
            int,
            SelectionDirective | None,
            str | None,
            Span | None,
        ]
    ] = []
    for member in profile.agent_members:
        if member.loc is not None:
            members.append((member.loc.start_byte, "agent", member.plain_value, None))
    for member in profile.adapter_members:
        if member.loc is not None:
            members.append((member.loc.start_byte, "adapter", member.plain_value, None))
    for member in () if profile.kind == "capability" else profile.approval_members:
        if member.loc is not None:
            members.append((member.loc.start_byte, None, member.plain_value, member.loc))

    state = _AdapterDiagnosticState()
    for _, directive, plain_value, approval_loc in sorted(members):
        if approval_loc is not None:
            state = replace(
                state,
                approval_loc=approval_loc,
                approval_plain_value=plain_value,
            )
            continue
        assert directive is not None
        shortname = plain_value
        selected = _adapter_state_from_plain_value(shortname, directive)
        if selected is not None:
            state = _merge_adapter_state(state, selected)
    hooks_members = sorted(
        (
            member
            for member in profile.hooks_members
            if member.loc is not None and profile.kind != "capability"
        ),
        key=lambda member: member.loc.start_byte if member.loc is not None else -1,
    )
    for member in hooks_members:
        state = _with_hooks_state(state, member)
    for member in profile.guards_members:
        state = with_guards_state(state, member)
    for member in sorted(
        profile.history_members, key=lambda member: member.loc.start_byte if member.loc else -1
    ):
        state = _with_history_state(state, member)
    codemode_members = [member for member in profile.codemode_members if member.loc is not None]
    if codemode_members:
        latest = max(
            codemode_members,
            key=lambda member: member.loc.start_byte if member.loc is not None else -1,
        )
        state = replace(
            state,
            codemode_loc=latest.loc,
            codemode_enabled=_activation_state(latest.enabled, latest.fields),
            codemode_submit_outputs=_submits_outputs(latest.fields),
        )
    for member in profile.requires_members:
        state = _with_requirements_state(state, member)
    selections = sorted(
        (
            (member.loc.start_byte, "agent" if directive == "agent" else "direct")
            for directive, group in (
                ("agent", profile.agent_members),
                ("adapter", profile.adapter_members),
            )
            for member in group
            if member.loc is not None
        ),
    )
    if selections:
        state = replace(state, mode=cast(Literal["direct", "agent"], selections[-1][1]))
    if state.hooks_enabled is True or (state.hooks_enabled is None and state.hook_events):
        state = with_agent_only(state, "> hooks:", state.hooks_loc)
    if state.codemode_enabled:
        state = with_agent_only(state, "> codemode:", state.codemode_loc)
    for member in profile.guards_members:
        state = with_agent_only(state, "> guards:", member.loc)
    agent_only_members: tuple[tuple[str, Sequence[Any]], ...] = (
        ("> mcp:", profile.mcp_members),
        ("> subagent:", profile.subagent_members),
        ("> max_agents:", profile.max_agents_members),
        ("> workflow:", profile.workflow_members),
        ("> output:", profile.output_members),
    )
    for name, entries in agent_only_members:
        for entry in entries:
            state = with_agent_only(state, name, entry.loc)
    for member in profile.skills_members:
        if _activation_state(member.enabled, member.fields):
            state = with_agent_only(state, "> skills:", member.loc)
    for member in profile.artifacts_members:
        if artifacts_enabled(member.fields):
            state = with_agent_only(state, "> artifacts:", member.loc)
    for member in sorted(
        profile.fallback_members, key=lambda member: member.loc.start_byte if member.loc else -1
    ):
        state = replace(
            state,
            fallback_loc=member.loc,
            fallback_enabled=True if any(value.plain_value for value in member.values) else None,
        )
    # Do not execute a Python guard, or choose one of its possible backends,
    # while diagnosing the caller of a reusable configuration bundle.
    latest_selection = max(
        (
            member.loc.start_byte
            for member in (*profile.agent_members, *profile.adapter_members)
            if member.loc is not None
        ),
        default=-1,
    )
    for conditional in profile.conditional_members:
        if conditional.loc is not None and conditional.loc.start_byte < latest_selection:
            continue
        branches = (conditional.consequence, conditional.alternative)
        if any(
            body.agent_members
            or body.adapter_members
            or body.use_members
            or body.approval_members
            or body.hooks_members
            or body.history_members
            or body.codemode_members
            or body.requires_members
            or body.fallback_members
            for branch in branches
            if branch is not None
            for body in iter_profile_bodies(branch)
        ):
            return replace(state, shortname=None, kind=None, unknown_selection=True)
    return state


def _adapter_state_from_plain_value(
    shortname: str | None,
    directive: SelectionDirective,
) -> _AdapterDiagnosticState | None:
    if shortname is None:
        return None
    try:
        factory = adapter_factory(shortname)
    except Exception:  # noqa: BLE001 - the parser and compiler report unknown adapters  # pragma: no cover
        return None
    if selection_error(shortname, factory.kind, directive):
        return None
    return _AdapterDiagnosticState(shortname=shortname, kind=factory.kind)


def _merge_adapter_state(
    outer: _AdapterDiagnosticState,
    inner: _AdapterDiagnosticState,
) -> _AdapterDiagnosticState:
    selected = inner if inner.shortname is not None or inner.unknown_selection else outer
    approval_owner = inner if inner.approval_loc is not None else outer
    hooks_owner = inner if inner.hooks_loc is not None or inner.hooks_enabled is not None else outer
    hook_events = outer.hook_events
    cleared_hook_events = outer.cleared_hook_events
    if inner.hooks_loc is not None or inner.hooks_enabled is not None:
        hook_events = (hook_events - inner.cleared_hook_events) | inner.hook_events
        cleared_hook_events = (cleared_hook_events | inner.cleared_hook_events) - inner.hook_events
    history_owner = (
        inner if inner.history_loc is not None or inner.history_enabled is not None else outer
    )
    processor_owner = inner if inner.history_processor_enabled is not None else outer
    condition_owner = inner if inner.history_condition_enabled is not None else outer
    codemode_owner = (
        inner if inner.codemode_loc is not None or inner.codemode_enabled is not None else outer
    )
    fallback_owner = inner if inner.fallback_loc is not None else outer
    return _AdapterDiagnosticState(
        shortname=selected.shortname,
        kind=selected.kind,
        unknown_selection=selected.unknown_selection,
        approval_loc=approval_owner.approval_loc,
        approval_plain_value=approval_owner.approval_plain_value,
        hooks_loc=hooks_owner.hooks_loc,
        hooks_enabled=hooks_owner.hooks_enabled,
        hook_events=hook_events,
        cleared_hook_events=cleared_hook_events,
        guards_loc=inner.guards_loc or outer.guards_loc,
        guard_events=outer.guard_events | inner.guard_events,
        history_loc=history_owner.history_loc,
        history_enabled=history_owner.history_enabled,
        history_processor_enabled=processor_owner.history_processor_enabled,
        history_processor_loc=processor_owner.history_processor_loc,
        history_condition_enabled=condition_owner.history_condition_enabled,
        history_condition_loc=condition_owner.history_condition_loc,
        codemode_loc=codemode_owner.codemode_loc,
        codemode_enabled=codemode_owner.codemode_enabled,
        codemode_submit_outputs=codemode_owner.codemode_submit_outputs,
        fallback_loc=fallback_owner.fallback_loc,
        fallback_enabled=fallback_owner.fallback_enabled,
        requirements=_merge_requirement_entries(outer.requirements, inner.requirements),
        mode=inner.mode if inner.mode is not None else outer.mode,
        agent_only=_merge_unique(outer.agent_only, inner.agent_only),
        result_tools=_merge_unique(outer.result_tools, inner.result_tools),
        used_names=outer.used_names | inner.used_names,
    )


_Entry = TypeVar("_Entry", bound=tuple[Any, ...])


def _merge_unique(outer: tuple[_Entry, ...], inner: tuple[_Entry, ...]) -> tuple[_Entry, ...]:
    return outer + tuple(entry for entry in inner if entry not in outer)


def with_agent_only(
    state: _AdapterDiagnosticState, name: str, loc: Span | None
) -> _AdapterDiagnosticState:
    """``state`` with the agent-only directive ``name`` at ``loc``."""
    if loc is None or (name, loc) in state.agent_only:
        return state
    return replace(state, agent_only=(*state.agent_only, (name, loc)))


def artifacts_enabled(fields: Sequence[ArtifactsField]) -> bool:
    """Whether an ``> artifacts:`` block enables artifacts (``enabled: false`` turns them off)."""
    return not any(
        field.name == "enabled" and (field.plain_value or "").strip().lower() == "false"
        for field in fields
    )


def _with_history_state(
    state: _AdapterDiagnosticState,
    directive: HistoryDirectiveStmt | ProfileHistoryEntry,
) -> _AdapterDiagnosticState:
    state = replace(
        state,
        history_loc=directive.loc,
        history_enabled=_activation_state(directive.enabled, directive.fields),
    )
    processor = next((field for field in directive.fields if field.name == "processor"), None)
    if processor is not None:
        state = replace(
            state,
            history_processor_loc=processor.loc,
            history_processor_enabled=(
                processor.backtick_code or processor.plain_value or ""
            ).strip()
            != "None",
            history_condition_loc=None,
            history_condition_enabled=False,
        )
        if state.history_processor_enabled:
            state = with_agent_only(state, "> history: processor", processor.loc)
    # Native compaction is the provider's, inside an agent's session, as at run time.
    compaction = next(
        (
            field
            for field in directive.fields
            if field.name in ("compaction_mode", "compaction_threshold")
        ),
        None,
    )
    mode = next((field for field in directive.fields if field.name == "compaction_mode"), None)
    if compaction is not None and (
        mode is None or (mode.backtick_code is None and mode.plain_value != "disabled")
    ):
        state = with_agent_only(state, "> history: compaction", compaction.loc)
    condition = next(
        (field for field in directive.fields if field.name == "processor_condition"), None
    )
    if condition is not None:
        state = replace(
            state,
            history_condition_loc=condition.loc,
            history_condition_enabled=(condition.backtick_code or "").strip() != "None",
        )
    return state


def _merge_requirement_entries(
    left: tuple[tuple[AdapterCapability, Span | None], ...],
    right: tuple[tuple[AdapterCapability, Span | None], ...],
) -> tuple[tuple[AdapterCapability, Span | None], ...]:
    merged = list(left)
    for entry in right:
        if entry not in merged:
            merged.append(entry)
    return tuple(merged)


def _with_requirements_state(
    state: _AdapterDiagnosticState,
    directive: RequiresDirectiveStmt | ProfileRequiresEntry,
) -> _AdapterDiagnosticState:
    entries: tuple[tuple[AdapterCapability, Span | None], ...] = tuple(
        (cast(AdapterCapability, requirement), directive.requirement_locs.get(requirement))
        for requirement in directive.requirements
    )
    return replace(
        state,
        requirements=_merge_requirement_entries(state.requirements, entries),
    )


def _adapter_supports(
    state: _AdapterDiagnosticState,
    feature: AdapterCapability,
) -> bool | None:
    if state.shortname is None:
        return None
    try:
        capabilities = adapter_capabilities(state.shortname)
    except Exception:  # noqa: BLE001 - keep LSP diagnostics resilient  # pragma: no cover
        capabilities = AdapterCapabilities()
    return capabilities.supports(feature)


def _adapter_capability_status(
    state: _AdapterDiagnosticState,
    feature: AdapterCapability,
) -> bool | None:
    if state.shortname is None:
        return None
    try:
        capabilities = adapter_capabilities(state.shortname)
    except Exception:  # noqa: BLE001 - keep LSP diagnostics resilient  # pragma: no cover
        return None
    return capabilities.capability_status(feature)


def _hook_event_changes(
    fields: Sequence[SettingsField],
) -> tuple[frozenset[HookCapabilityEvent], frozenset[HookCapabilityEvent]]:
    enabled: set[HookCapabilityEvent] = set()
    cleared: set[HookCapabilityEvent] = set()
    for field in fields:
        if field.name not in {
            "user_prompt_submit",
            "pre_tool_use",
            "post_tool_use",
            "post_tool_use_failure",
            "post_tool_result_failure",
        }:
            continue
        event = cast(HookCapabilityEvent, field.name)
        if (field.backtick_code or "").strip() == "[]":
            enabled.discard(event)
            cleared.add(event)
        else:
            enabled.add(event)
            cleared.discard(event)
    return frozenset(enabled), frozenset(cleared)


def _with_hooks_state(
    state: _AdapterDiagnosticState,
    directive: HooksDirectiveStmt | ProfileHooksEntry,
) -> _AdapterDiagnosticState:
    enabled, cleared = _hook_event_changes(directive.fields)
    return replace(
        state,
        hooks_loc=directive.loc,
        hooks_enabled=_activation_state(directive.enabled, directive.fields),
        hook_events=(state.hook_events - cleared) | enabled,
        cleared_hook_events=(state.cleared_hook_events | cleared) - enabled,
    )


def with_guards_state(
    state: _AdapterDiagnosticState,
    directive: GuardsDirectiveStmt | ProfileGuardsEntry,
) -> _AdapterDiagnosticState:
    """Guards only add events: a later scope never lifts one."""

    # An output guard holds no hook event: every agent adapter produces an output.
    events = frozenset(
        cast(HookCapabilityEvent, field.event)
        for field in directive.fields
        if field.event in HOOK_EVENT_NAMES
    )
    return replace(state, guards_loc=directive.loc, guard_events=state.guard_events | events)


def _submits_outputs(fields: Sequence[SettingsField]) -> bool:
    """Whether a ``> codemode:`` block sets ``submit_outputs: enabled``."""

    return any(
        field.name == "submit_outputs" and field.plain_value == "enabled" for field in fields
    )


def _activation_state(enabled: bool | None, fields: Sequence[SettingsField]) -> bool | None:
    return (
        None
        if any(field.name == "enabled" and field.backtick_code is not None for field in fields)
        else enabled
    )
