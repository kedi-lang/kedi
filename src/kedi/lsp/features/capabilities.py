from __future__ import annotations

import ast
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any, cast

from lsprotocol import types as lsp

from kedi.agent_adapter.history.processing import HISTORY_PROCESSOR_CACHE_WARNING
from kedi.agent_adapter.meta import AdapterCapability
from kedi.agent_adapter.registry import (
    SelectionDirective,
    adapter_capabilities,
    adapter_factory,
    known_adapter_shortnames,
    selection_error,
)
from kedi.lang.ast import (
    AdapterDirectiveStmt,
    AgentDirectiveStmt,
    ApprovalDirectiveStmt,
    ArtifactsDirectiveStmt,
    BudgetDirectiveStmt,
    CodeModeDirectiveStmt,
    ConditionalLoopStmt,
    FallbackDirectiveStmt,
    GuardsDirectiveStmt,
    HistoryDirectiveStmt,
    HooksDirectiveStmt,
    IfStmt,
    LoopStmt,
    McpDirectiveStmt,
    ModelDirectiveStmt,
    OutputSegment,
    ProcDefStmt,
    ProcedureDef,
    ProfileBudgetEntry,
    ProfileDefStmt,
    Program,
    ProgramWithValidation,
    RawInvokeStmt,
    RequiresDirectiveStmt,
    ReturnStmt,
    Segment,
    SessionStmt,
    SettingsDirectiveStmt,
    SettingsField,
    SkillsDirectiveStmt,
    Span,
    TaskGroupStmt,
    TaskStmt,
    TemplateBlock,
    TemplateLine,
    TypeApply,
    TypeDef,
    TypeExpr,
    TypeLiteral,
    TypePython,
    TypeRef,
    TypeUnion,
    UseDirectiveStmt,
    adapters_agent_wins_over,
)
from kedi.lang.compiler.environment import KEDI_RUNTIME_TYPE_JSON_SCHEMA_FORMATS
from kedi.lang.parser.control_flow_validation import contains_output_captures
from kedi.lsp.coordinates import span_to_range as _span_to_range
from kedi.lsp.features.capability_state import (
    _activation_state,
    _adapter_capability_status,
    _adapter_state_from_plain_value,
    _adapter_supports,
    _AdapterDiagnosticState,
    _merge_adapter_state,
    _profile_adapter_state,
    _submits_outputs,
    _with_history_state,
    _with_hooks_state,
    _with_requirements_state,
    artifacts_enabled,
    with_agent_only,
    with_guards_state,
)
from kedi.lsp.features.media import MediaNames, media_prompt_spans
from kedi.lsp.features.symbols import (
    _approval_value_span,
    _directive_keyword_span,
    _directive_name_span,
    _use_single_target_span,
    _use_tool_entry_spans,
)
from kedi.packages.adapters import PackageAdapterTable, program_package_adapters
from kedi.realtime.sessions import session_is_realtime

_NO_MEDIA = MediaNames()


def _fallback_capability_diagnostics(state: _AdapterDiagnosticState) -> list[lsp.Diagnostic]:
    if state.fallback_enabled is not True:
        return []
    return _unsupported_capability_diagnostics(
        state,
        "model_fallback",
        [state.fallback_loc],
        "model fallback",
        severity=lsp.DiagnosticSeverity.Error,
        code="K-ADAPTER-MODEL-FALLBACK",
    )


def _profile_capability_diagnostics(
    prog: Program | ProgramWithValidation,
    profile: ProfileDefStmt,
    state: _AdapterDiagnosticState,
    warned_approval_spans: set[tuple[str | None, int, int]],
) -> list[lsp.Diagnostic]:
    diagnostics: list[lsp.Diagnostic] = []
    for member in profile.agent_members:
        diagnostics.extend(
            _adapter_selection_diagnostics(
                prog,
                shortname=member.plain_value,
                directive="agent",
                loc=member.loc,
            )
        )
    for member in profile.adapter_members:
        diagnostics.extend(
            _adapter_selection_diagnostics(
                prog,
                shortname=member.plain_value,
                directive="adapter",
                loc=member.loc,
            )
        )
    for member in profile.mcp_members:
        diagnostics.extend(
            _unsupported_capability_diagnostics(
                state,
                "mcp",
                [_directive_keyword_span(prog, member.loc, "mcp") or member.loc],
                "MCP server directives",
            )
        )
    for member in profile.artifacts_members:
        diagnostics.extend(
            _unsupported_capability_diagnostics(
                state,
                "artifacts",
                [_directive_keyword_span(prog, member.loc, "artifacts") or member.loc],
                "model-facing artifact tools",
            )
        )
    for member in profile.budget_members:
        diagnostics.extend(_budget_capability_diagnostics(state, member))
    for member in profile.codemode_members:
        if _activation_state(member.enabled, member.fields):
            diagnostics.extend(
                _codemode_capability_diagnostics(
                    replace(
                        state,
                        codemode_loc=_directive_keyword_span(prog, member.loc, "codemode")
                        or member.loc,
                        codemode_enabled=True,
                        codemode_submit_outputs=_submits_outputs(member.fields),
                    )
                )
            )
    diagnostics.extend(_explicit_requirement_diagnostics(state))
    diagnostics.extend(_fallback_capability_diagnostics(state))
    diagnostics.extend(_hooks_capability_diagnostics(state))
    diagnostics.extend(_guards_capability_diagnostics(state))
    diagnostics.extend(_history_capability_diagnostics(state))
    for member in profile.history_members:
        diagnostics.extend(_compaction_capability_diagnostics(state, member.fields))
        diagnostics.extend(_history_prefix_cache_warning(member.fields))
    diagnostics.extend(
        _unsupported_capability_diagnostics(
            state,
            "subagents",
            [entry.loc for entry in profile.subagent_members],
            "Subagent delegation",
            severity=lsp.DiagnosticSeverity.Error,
            code="K-ADAPTER-SUBAGENTS",
        )
    )
    diagnostics.extend(
        _native_approval_capability_diagnostics(
            prog,
            state,
            warned_approval_spans,
        )
    )
    for conditional in profile.conditional_members:
        for branch in (conditional.consequence, conditional.alternative):
            if branch is not None:
                branch_state = _merge_adapter_state(state, _profile_adapter_state(branch))
                diagnostics.extend(
                    _profile_capability_diagnostics(
                        prog,
                        branch,
                        branch_state,
                        warned_approval_spans,
                    )
                )
    return diagnostics


def _scan_capability_scope(
    prog: Program | ProgramWithValidation,
    statements: Sequence[object],
    state: _AdapterDiagnosticState,
    profile_defs: dict[str, ProfileDefStmt],
    profile_states: dict[str, _AdapterDiagnosticState],
    proc_names: set[str],
    type_defs: dict[str, TypeDef],
    warned_approval_spans: set[tuple[str | None, int, int]] | None = None,
    active_profile_name: str | None = None,
    *,
    media_names: MediaNames = _NO_MEDIA,
) -> list[lsp.Diagnostic]:
    diagnostics: list[lsp.Diagnostic] = []
    active = state
    selected_profile = active_profile_name
    if warned_approval_spans is None:
        warned_approval_spans = set()

    expanded = []
    for stmt in statements:
        if isinstance(stmt, UseDirectiveStmt) and stmt.tool_names:
            entries = dict(_use_tool_entry_spans(prog, stmt))
            expanded.extend(
                UseDirectiveStmt(target=name, loc=entries.get(name, stmt.loc))
                for name in stmt.tool_names
            )
        else:
            expanded.append(stmt)
    model_stmt: ModelDirectiveStmt | None = None
    # `> agent:` wins over an `> adapter:` beside it, as at run time.
    agent_wins_over = adapters_agent_wins_over(expanded)
    agents = [stmt.plain_value for stmt in expanded if isinstance(stmt, AgentDirectiveStmt)]
    for stmt in expanded:
        if isinstance(stmt, ModelDirectiveStmt):
            model_stmt = stmt
            diagnostics.extend(_package_model_diagnostics(prog, stmt, active, loc=stmt.loc))
            continue
        if isinstance(stmt, AgentDirectiveStmt):
            active = replace(active, mode="agent")
            before_selection = active
            diagnostics.extend(
                _adapter_selection_diagnostics(
                    prog,
                    shortname=stmt.plain_value,
                    directive="agent",
                    loc=stmt.loc,
                )
            )
            selected = _adapter_state_from_plain_value(stmt.plain_value, "agent")
            if selected is not None:
                active = _merge_adapter_state(active, selected)
                if model_stmt is not None:
                    diagnostics.extend(
                        _package_model_diagnostics(prog, model_stmt, active, loc=stmt.loc)
                    )
                diagnostics.extend(
                    _newly_unsupported_requirement_diagnostics(before_selection, active)
                )
                diagnostics.extend(
                    _native_approval_capability_diagnostics(
                        prog,
                        active,
                        warned_approval_spans,
                    )
                )
                diagnostics.extend(_history_capability_diagnostics(active))
                diagnostics.extend(_codemode_capability_diagnostics(active))
                diagnostics.extend(_hooks_capability_diagnostics(active))
                diagnostics.extend(_guards_capability_diagnostics(active))
            continue
        if isinstance(stmt, AdapterDirectiveStmt) and id(stmt) in agent_wins_over:
            if stmt.loc is not None and stmt.plain_value not in agents:
                diagnostics.append(
                    lsp.Diagnostic(
                        range=_span_to_range(stmt.loc),
                        severity=lsp.DiagnosticSeverity.Warning,
                        code="K-ADAPTER-KIND",
                        source="kedi",
                        message=(
                            f"> agent: {agents[-1]} in the same scope wins over > adapter: "
                            f"{stmt.plain_value}: calls here run {agents[-1]} in agent mode. "
                            "Keep one of them"
                        ),
                    )
                )
            continue
        if isinstance(stmt, AdapterDirectiveStmt):
            active = replace(active, mode="direct")
            before_selection = active
            diagnostics.extend(
                _adapter_selection_diagnostics(
                    prog,
                    shortname=stmt.plain_value,
                    directive="adapter",
                    loc=stmt.loc,
                )
            )
            selected = _adapter_state_from_plain_value(stmt.plain_value, "adapter")
            if selected is not None:
                active = _merge_adapter_state(active, selected)
                if model_stmt is not None:
                    diagnostics.extend(
                        _package_model_diagnostics(prog, model_stmt, active, loc=stmt.loc)
                    )
                diagnostics.extend(
                    _newly_unsupported_requirement_diagnostics(before_selection, active)
                )
                diagnostics.extend(
                    _native_approval_capability_diagnostics(
                        prog,
                        active,
                        warned_approval_spans,
                    )
                )
                diagnostics.extend(_history_capability_diagnostics(active))
                diagnostics.extend(_codemode_capability_diagnostics(active))
                diagnostics.extend(_hooks_capability_diagnostics(active))
                diagnostics.extend(_guards_capability_diagnostics(active))
            continue
        if isinstance(stmt, ApprovalDirectiveStmt):
            active = replace(
                active,
                approval_loc=stmt.loc,
                approval_plain_value=stmt.plain_value,
            )
            diagnostics.extend(
                _native_approval_capability_diagnostics(
                    prog,
                    active,
                    warned_approval_spans,
                )
            )
            continue
        if isinstance(stmt, GuardsDirectiveStmt):
            active = with_agent_only(with_guards_state(active, stmt), "> guards:", stmt.loc)
            diagnostics.extend(_guards_capability_diagnostics(active))
            continue
        if isinstance(stmt, HooksDirectiveStmt):
            active = _with_hooks_state(active, stmt)
            if active.hooks_enabled is True or (
                active.hooks_enabled is None and active.hook_events
            ):
                active = with_agent_only(active, "> hooks:", stmt.loc)
            diagnostics.extend(_hooks_capability_diagnostics(active))
            continue
        if isinstance(stmt, HistoryDirectiveStmt):
            active = _with_history_state(active, stmt)
            diagnostics.extend(_history_capability_diagnostics(active))
            diagnostics.extend(_compaction_capability_diagnostics(active, stmt.fields))
            diagnostics.extend(_history_prefix_cache_warning(stmt.fields))
            continue
        if isinstance(stmt, SkillsDirectiveStmt):
            if _activation_state(stmt.enabled, stmt.fields):
                active = with_agent_only(active, "> skills:", stmt.loc)
                diagnostics.extend(
                    _unsupported_capability_diagnostics(
                        active,
                        "tool_registration",
                        [_directive_keyword_span(prog, stmt.loc, "skills") or stmt.loc],
                        "skill tool registration",
                    )
                )
            continue
        if isinstance(stmt, CodeModeDirectiveStmt):
            active = replace(
                active,
                codemode_loc=stmt.loc,
                codemode_enabled=_activation_state(stmt.enabled, stmt.fields),
                codemode_submit_outputs=_submits_outputs(stmt.fields),
            )
            if active.codemode_enabled:
                active = with_agent_only(active, "> codemode:", stmt.loc)
            diagnostics.extend(_codemode_capability_diagnostics(active))
            continue
        if isinstance(stmt, RequiresDirectiveStmt):
            active = _with_requirements_state(active, stmt)
            requirement_entries: tuple[tuple[AdapterCapability, Span | None], ...] = tuple(
                (
                    cast(AdapterCapability, requirement),
                    stmt.requirement_locs.get(requirement),
                )
                for requirement in stmt.requirements
            )
            diagnostics.extend(
                _explicit_requirement_diagnostics(active, entries=requirement_entries)
            )
            continue
        if isinstance(stmt, BudgetDirectiveStmt):
            diagnostics.extend(_budget_capability_diagnostics(active, stmt))
            continue
        if isinstance(stmt, McpDirectiveStmt):
            active = with_agent_only(active, "> mcp:", stmt.loc)
            diagnostics.extend(
                _unsupported_capability_diagnostics(
                    active,
                    "mcp",
                    [_directive_keyword_span(prog, stmt.loc, "mcp") or stmt.loc],
                    "MCP server directives",
                )
            )
            continue
        if isinstance(stmt, ArtifactsDirectiveStmt):
            if artifacts_enabled(stmt.fields):
                active = with_agent_only(active, "> artifacts:", stmt.loc)
            diagnostics.extend(
                _unsupported_capability_diagnostics(
                    active,
                    "artifacts",
                    [_directive_keyword_span(prog, stmt.loc, "artifacts") or stmt.loc],
                    "model-facing artifact tools",
                )
            )
            continue
        if isinstance(stmt, FallbackDirectiveStmt):
            active = replace(
                active,
                fallback_loc=stmt.loc,
                fallback_enabled=True if any(value.plain_value for value in stmt.values) else None,
            )
            diagnostics.extend(_fallback_capability_diagnostics(active))
            continue
        if isinstance(stmt, SettingsDirectiveStmt):
            continue
        if isinstance(stmt, UseDirectiveStmt):
            active = replace(
                active,
                used_names=active.used_names | {n for n in (stmt.name, *stmt.tool_names) if n},
            )
            diagnostics.extend(
                _use_capability_diagnostics(
                    prog,
                    stmt,
                    active,
                    profile_defs,
                    profile_states,
                    proc_names,
                )
            )
            if stmt.name and not stmt.tool_names and stmt.name not in profile_defs:
                if stmt.loc is not None and _tool_may_return_value(prog, stmt.name):
                    active = replace(
                        active,
                        result_tools=(
                            *active.result_tools,
                            (stmt.name, _tool_label(prog, stmt.name), stmt.loc),
                        ),
                    )
            if stmt.name and not stmt.tool_names and stmt.name in profile_defs:
                if profile_defs[stmt.name].kind != "capability":
                    selected_profile = stmt.name
                else:
                    active = with_agent_only(active, f"capability {stmt.name!r}", stmt.loc)
                # A capability the profile uses needs agent mode as well.
                for member in profile_defs[stmt.name].use_members:
                    used = profile_defs.get(member.name)
                    if used is not None and used.kind == "capability":
                        active = with_agent_only(active, f"capability {member.name!r}", member.loc)
                active = _merge_adapter_state(
                    active,
                    profile_states.get(stmt.name, _AdapterDiagnosticState()),
                )
                diagnostics.extend(
                    _native_approval_capability_diagnostics(
                        prog,
                        active,
                        warned_approval_spans,
                    )
                )
                diagnostics.extend(_history_capability_diagnostics(active))
            continue
        if isinstance(stmt, TemplateBlock):
            diagnostics.extend(
                _template_call_diagnostics(
                    active,
                    stmt.loc,
                    [seg for line in stmt.lines for seg in line.segments],
                    profile_defs,
                    proc_names,
                )
            )
            diagnostics.extend(_fallback_capability_diagnostics(active))
            diagnostics.extend(_template_capability_diagnostics(active, stmt, type_defs))
            diagnostics.extend(
                _media_capability_diagnostics(
                    active, [seg for line in stmt.lines for seg in line.segments], media_names
                )
            )
            continue
        if isinstance(stmt, TaskStmt):
            diagnostics.extend(
                _unsupported_capability_diagnostics(
                    active,
                    "background_subagents",
                    [stmt.subagent_loc],
                    "background subagents",
                    severity=lsp.DiagnosticSeverity.Error,
                )
            )
            if stmt.subagent not in profile_defs and stmt.subagent_loc is not None:
                diagnostics.append(
                    lsp.Diagnostic(
                        range=_span_to_range(stmt.subagent_loc),
                        severity=lsp.DiagnosticSeverity.Error,
                        code="K-TASK-SUBAGENT",
                        source="kedi",
                        message=f"Unknown subagent profile {stmt.subagent!r}.",
                    )
                )
            elif (
                stmt.subagent_loc is not None
                and selected_profile in profile_defs
                and stmt.subagent
                not in {member.name for member in profile_defs[selected_profile].subagent_members}
            ):
                diagnostics.append(
                    lsp.Diagnostic(
                        range=_span_to_range(stmt.subagent_loc),
                        severity=lsp.DiagnosticSeverity.Error,
                        code="K-TASK-NOT-CHILD",
                        source="kedi",
                        message=(
                            f"Profile {stmt.subagent!r} is not a direct child "
                            f"of {selected_profile!r}."
                        ),
                    )
                )
            child = profile_states.get(stmt.subagent)
            if child is not None:
                # The task prompt's media go to the child, so its adapter must read them.
                diagnostics.extend(
                    _media_capability_diagnostics(
                        child,
                        [seg for line in stmt.template.lines for seg in line.segments],
                        media_names,
                    )
                )
            continue
        if isinstance(stmt, SessionStmt):
            # The runtime's rule: a realtime model's session needs `sessions`; a text session's
            # turns are a conversation on its profile's adapter.
            definition = profile_defs.get(stmt.profile)
            models = [m.plain_value for m in definition.model_members] if definition else []
            chosen = [
                field.plain_value
                for entry in (definition.settings_members if definition else [])
                for field in entry.fields
                if field.name == "realtime"
            ]
            realtime = session_is_realtime(
                models[-1] if models else None,
                {"enabled": True, "disabled": False}.get(chosen[-1] or "") if chosen else None,
            )
            diagnostics.extend(
                _unsupported_capability_diagnostics(
                    profile_states.get(stmt.profile, active),
                    "sessions" if realtime else "stateful_history",
                    [stmt.profile_loc],
                    "realtime sessions" if realtime else "sessions (stateful history)",
                    severity=lsp.DiagnosticSeverity.Error,
                )
            )
            if stmt.profile not in profile_defs and stmt.profile_loc is not None:
                diagnostics.append(
                    lsp.Diagnostic(
                        range=_span_to_range(stmt.profile_loc),
                        severity=lsp.DiagnosticSeverity.Error,
                        code="K-SESSION-PROFILE",
                        source="kedi",
                        message=f"Unknown profile {stmt.profile!r}.",
                    )
                )
            continue
        if isinstance(stmt, ReturnStmt) and contains_output_captures(stmt.segments):
            # `= Time: [now @get_time]` is a model call, as a template is.
            diagnostics.extend(
                _template_call_diagnostics(
                    active, stmt.loc, list(stmt.segments), profile_defs, proc_names
                )
            )
            continue
        if isinstance(stmt, TemplateLine):
            diagnostics.extend(
                _template_call_diagnostics(
                    active, stmt.loc, stmt.segments, profile_defs, proc_names
                )
            )
            diagnostics.extend(_template_line_capability_diagnostics(active, stmt, type_defs))
            diagnostics.extend(_media_capability_diagnostics(active, stmt.segments, media_names))
            continue
        if isinstance(stmt, RawInvokeStmt):
            diagnostics.extend(
                call_mode_diagnostics(
                    active,
                    stmt.loc,
                    fields=stmt.type_annotation is not None or stmt.type_expr is not None,
                    captured=frozenset(stmt.tools),
                )
            )
            diagnostics.extend(
                capture_tool_diagnostics(
                    active, [(stmt.tools, stmt.loc)], profile_defs, proc_names, statement=stmt.loc
                )
            )
            diagnostics.extend(reserved_field_diagnostics([(stmt.name, stmt.loc)]))
            diagnostics.extend(_fallback_capability_diagnostics(active))
            diagnostics.extend(
                _raw_invoke_capability_diagnostics(active, stmt, type_defs, media_names)
            )
            diagnostics.extend(_media_capability_diagnostics(active, stmt.segments, media_names))
            continue
        if isinstance(stmt, TaskGroupStmt):
            for arm in stmt.arms:
                diagnostics.extend(
                    _scan_capability_scope(
                        prog,
                        arm.body or [],
                        active,
                        profile_defs,
                        profile_states,
                        proc_names,
                        type_defs,
                        warned_approval_spans,
                        selected_profile,
                        media_names=media_names,
                    )
                )
            continue
        if isinstance(stmt, IfStmt):
            if stmt.condition_segments:
                diagnostics.extend(call_mode_diagnostics(active, stmt.condition_loc, fields=False))
            diagnostics.extend(
                _media_capability_diagnostics(active, stmt.condition_segments or [], media_names)
            )
            diagnostics.extend(
                _scan_capability_scope(
                    prog,
                    stmt.body,
                    active,
                    profile_defs,
                    profile_states,
                    proc_names,
                    type_defs,
                    warned_approval_spans,
                    selected_profile,
                    media_names=media_names,
                )
            )
            if stmt.else_body is not None:
                diagnostics.extend(
                    _scan_capability_scope(
                        prog,
                        stmt.else_body,
                        active,
                        profile_defs,
                        profile_states,
                        proc_names,
                        type_defs,
                        warned_approval_spans,
                        selected_profile,
                        media_names=media_names,
                    )
                )
            continue
        if isinstance(stmt, LoopStmt):
            loop_statements = list(stmt.body)
            if stmt.map_body is not None:
                loop_statements.extend(stmt.map_body)
            diagnostics.extend(
                _scan_capability_scope(
                    prog,
                    loop_statements,
                    active,
                    profile_defs,
                    profile_states,
                    proc_names,
                    type_defs,
                    warned_approval_spans,
                    selected_profile,
                    media_names=media_names,
                )
            )
            continue
        if isinstance(stmt, ConditionalLoopStmt):
            diagnostics.extend(
                _scan_capability_scope(
                    prog,
                    stmt.body,
                    active,
                    profile_defs,
                    profile_states,
                    proc_names,
                    type_defs,
                    warned_approval_spans,
                    selected_profile,
                    media_names=media_names,
                )
            )
            continue
        if isinstance(stmt, ProcedureDef):
            diagnostics.extend(
                _scan_capability_scope(
                    prog,
                    stmt.body,
                    active,
                    profile_defs,
                    profile_states,
                    proc_names,
                    type_defs,
                    warned_approval_spans,
                    selected_profile,
                    media_names=media_names,
                )
            )
            continue
        if isinstance(stmt, ProcDefStmt) and stmt.proc is not None:
            diagnostics.extend(
                _scan_capability_scope(
                    prog,
                    stmt.proc.body,
                    active,
                    profile_defs,
                    profile_states,
                    proc_names,
                    type_defs,
                    warned_approval_spans,
                    selected_profile,
                    media_names=media_names,
                )
            )
            continue
    return diagnostics


def _budget_capability_diagnostics(
    state: _AdapterDiagnosticState,
    directive: BudgetDirectiveStmt | ProfileBudgetEntry,
) -> list[lsp.Diagnostic]:
    loc = directive.loc
    if loc is None:
        return []
    diagnostics: list[lsp.Diagnostic] = []
    for field, capability in (
        ("request_limit", "request_budget"),
        ("tool_attempt_limit", "tool_attempt_budget"),
    ):
        if getattr(directive, field) is not None:
            diagnostics.extend(
                _unsupported_capability_diagnostics(
                    state,
                    cast(AdapterCapability, capability),
                    [loc],
                    f"{field} run budget",
                    severity=lsp.DiagnosticSeverity.Error,
                    code="K-ADAPTER-BUDGET",
                )
            )
    return diagnostics


def _compaction_capability_diagnostics(
    state: _AdapterDiagnosticState,
    fields: Sequence[SettingsField],
) -> list[lsp.Diagnostic]:
    mode = next((field for field in fields if field.name == "compaction_mode"), None)
    threshold = next(
        (field for field in fields if field.name == "compaction_threshold"),
        None,
    )
    configured = mode or threshold
    if configured is None or configured.loc is None:
        return []
    if mode is not None and mode.plain_value == "disabled":
        return []
    if mode is not None and mode.backtick_code is not None:
        return []
    return _unsupported_capability_diagnostics(
        state,
        "native_compaction",
        [configured.loc],
        "provider-native conversation compaction",
        severity=lsp.DiagnosticSeverity.Error,
        code="K-ADAPTER-COMPACTION",
    )


def _history_capability_diagnostics(
    state: _AdapterDiagnosticState,
) -> list[lsp.Diagnostic]:
    diagnostics: list[lsp.Diagnostic] = []
    if state.history_enabled is True and state.history_loc is not None:
        diagnostics.extend(
            _unsupported_capability_diagnostics(
                state,
                "stateful_history",
                [state.history_loc],
                "stateful conversation history",
                severity=lsp.DiagnosticSeverity.Error,
                code="K-ADAPTER-HISTORY",
            )
        )
    processing_loc = (
        state.history_processor_loc
        if state.history_processor_enabled is True
        else state.history_condition_loc
        if state.history_condition_enabled is True
        else None
    )
    if processing_loc is not None:
        diagnostics.extend(
            _unsupported_capability_diagnostics(
                state,
                "history_processing",
                [processing_loc],
                "native history processing",
                severity=lsp.DiagnosticSeverity.Error,
                code="K-ADAPTER-HISTORY-PROCESSOR",
            )
        )
    return diagnostics


def _history_prefix_cache_warning(fields: Sequence[SettingsField]) -> list[lsp.Diagnostic]:
    processor = next((field for field in fields if field.name == "processor"), None)
    if processor is None or processor.loc is None:
        return []
    if (processor.backtick_code or processor.plain_value or "").strip() == "None":
        return []
    return [
        lsp.Diagnostic(
            range=_span_to_range(processor.loc),
            severity=lsp.DiagnosticSeverity.Warning,
            code="K-HISTORY-PREFIX-CACHE",
            source="kedi",
            message=HISTORY_PROCESSOR_CACHE_WARNING,
        )
    ]


def _codemode_capability_diagnostics(
    state: _AdapterDiagnosticState,
) -> list[lsp.Diagnostic]:
    if state.codemode_enabled is not True or state.codemode_loc is None:
        return []
    diagnostics = _unsupported_capability_diagnostics(
        state,
        "codemode",
        [state.codemode_loc],
        "CodeMode tool execution",
        severity=lsp.DiagnosticSeverity.Error,
        code="K-ADAPTER-CODEMODE",
    )
    if diagnostics or not state.codemode_submit_outputs:
        return diagnostics
    return _unsupported_capability_diagnostics(
        state,
        "codemode_submit_outputs",
        [state.codemode_loc],
        "CodeMode submit_outputs",
        severity=lsp.DiagnosticSeverity.Error,
        code="K-ADAPTER-CODEMODE",
    )


def _hooks_capability_diagnostics(
    state: _AdapterDiagnosticState,
    *,
    span: Span | None = None,
) -> list[lsp.Diagnostic]:
    if state.hooks_enabled is not True or state.hooks_loc is None:
        return []
    diagnostic_span = span or state.hooks_loc
    generic = _unsupported_capability_diagnostics(
        state,
        "hooks",
        [diagnostic_span],
        "agent lifecycle hooks",
        severity=lsp.DiagnosticSeverity.Error,
        code="K-ADAPTER-HOOKS",
    )
    if generic or state.shortname is None or not state.hook_events:
        return generic
    try:
        hook_capabilities = adapter_capabilities(state.shortname).hooks
    except Exception:  # noqa: BLE001 - keep LSP diagnostics resilient  # pragma: no cover
        hook_capabilities = None
    if hook_capabilities is None:
        return generic
    unsupported = hook_capabilities.unsupported(state.hook_events)
    if not unsupported:
        return []
    names = ", ".join(unsupported)
    return [
        lsp.Diagnostic(
            range=_span_to_range(diagnostic_span),
            severity=lsp.DiagnosticSeverity.Error,
            code="K-ADAPTER-HOOKS",
            source="kedi",
            message=(f"Adapter '{state.shortname}' does not support agent hook events: {names}."),
        )
    ]


def _guards_capability_diagnostics(
    state: _AdapterDiagnosticState,
    *,
    span: Span | None = None,
) -> list[lsp.Diagnostic]:
    """A guard runs as its event's last hook: the adapter must support that event."""

    if state.guards_loc is None or state.shortname is None or not state.guard_events:
        return []
    try:
        hook_capabilities = adapter_capabilities(state.shortname).hooks
    except Exception:  # noqa: BLE001 - keep LSP diagnostics resilient  # pragma: no cover
        return []
    unsupported = (
        sorted(state.guard_events)
        if hook_capabilities is None
        else hook_capabilities.unsupported(state.guard_events)
    )
    if not unsupported:
        return []
    return [
        lsp.Diagnostic(
            range=_span_to_range(span or state.guards_loc),
            severity=lsp.DiagnosticSeverity.Error,
            code="K-ADAPTER-GUARDS",
            source="kedi",
            message=(
                f"Adapter '{state.shortname}' cannot hold guards on: {', '.join(unsupported)}."
            ),
        )
    ]


_IMPORTED_ADAPTERS: tuple[tuple[object, ...], PackageAdapterTable] | None = None


def _package_model_diagnostics(
    prog: Program | ProgramWithValidation,
    model_stmt: ModelDirectiveStmt,
    active: _AdapterDiagnosticState,
    *,
    loc: Span | None,
) -> list[lsp.Diagnostic]:
    """Report a literal ``> model:`` of an imported package on an adapter it has no class for."""

    if model_stmt.plain_value is None or active.shortname is None or loc is None:
        return []
    package_model = _imported_adapters(prog).model(model_stmt.plain_value.strip())
    if package_model is None or package_model.class_path(active.shortname) is not None:
        return []
    served = " or ".join(name for name, _ in package_model.classes)
    return [
        lsp.Diagnostic(
            range=_span_to_range(loc),
            severity=lsp.DiagnosticSeverity.Error,
            code="K-PACKAGE-MODEL-ADAPTER",
            source="kedi",
            message=f"package {package_model.package!r} has no {active.shortname} model for "
            f"{package_model.prefix}/: its models run on {served}",
        )
    ]


def _imported_adapters(prog: Program | ProgramWithValidation) -> PackageAdapterTable:
    """The package adapters ``prog`` imports, read once per set of imports."""

    global _IMPORTED_ADAPTERS
    key = (prog.loc.source_path if prog.loc else None, *(item.module for item in prog.imports))
    if _IMPORTED_ADAPTERS is None or _IMPORTED_ADAPTERS[0] != key:
        _IMPORTED_ADAPTERS = (key, program_package_adapters(prog))
    return _IMPORTED_ADAPTERS[1]


def _adapter_selection_diagnostics(
    prog: Program | ProgramWithValidation,
    *,
    shortname: str | None,
    directive: SelectionDirective,
    loc: Span | None,
) -> list[lsp.Diagnostic]:
    """Report invalid literal ``> agent:`` / ``> adapter:`` selections: an unknown name, or a
    harness selected for direct mode (#172).

    Backtick values are resolved by the runtime, so only literal shortnames can
    be diagnosed statically here.
    """
    if shortname is None or loc is None:
        return []

    span = _directive_name_span(prog, loc, shortname) or loc
    imported = _imported_adapters(prog)
    package_adapter = imported.get(shortname)
    if package_adapter is not None:
        kind = package_adapter.adapter_kind
    else:
        try:
            kind = adapter_factory(shortname).kind
        except Exception:  # noqa: BLE001 - an adapter that cannot load is reported as unknown
            known = ", ".join(
                [
                    name
                    for name in known_adapter_shortnames()
                    if not selection_error(name, adapter_factory(name).kind, directive)
                ]
                + [
                    f"{name} (imported)"
                    for name in (
                        *imported.names("agent-framework"),
                        *(imported.names("agent-harness") if directive == "agent" else ()),
                    )
                ]
            )
            return [
                lsp.Diagnostic(
                    range=_span_to_range(span),
                    severity=lsp.DiagnosticSeverity.Error,
                    code="K-ADAPTER-NOT-FOUND",
                    source="kedi",
                    message=f"> {directive}: unknown adapter {shortname!r}. Known: {known}",
                )
            ]
    refused = selection_error(shortname, kind, directive)
    if not refused:
        return []
    return [
        lsp.Diagnostic(
            range=_span_to_range(span),
            severity=lsp.DiagnosticSeverity.Error,
            code="K-ADAPTER-KIND",
            source="kedi",
            message=refused,
        )
    ]


def _use_capability_diagnostics(
    prog: Program | ProgramWithValidation,
    stmt: UseDirectiveStmt,
    state: _AdapterDiagnosticState,
    profile_defs: dict[str, ProfileDefStmt],
    profile_states: dict[str, _AdapterDiagnosticState],
    proc_names: set[str],
) -> list[lsp.Diagnostic]:
    if stmt.tool_names:
        spans = [span for _, span in _use_tool_entry_spans(prog, stmt)]
        return _unsupported_capability_diagnostics(
            state,
            "tool_registration",
            spans or [stmt.loc],
            "agent tool registration",
        )
    if not stmt.name:
        return []

    target_span = _use_single_target_span(prog, stmt)
    if target_span is None:
        target_span = stmt.loc
    if target_span is None:
        return []
    if stmt.name == "skills" and stmt.name not in proc_names and stmt.name not in profile_defs:
        return [
            lsp.Diagnostic(
                range=_span_to_range(target_span),
                severity=lsp.DiagnosticSeverity.Error,
                code="K-SKILLS-USE",
                source="kedi",
                message="Skills use a standalone directive; replace '> use: skills' with '> skills: enabled'.",
            )
        ]
    if stmt.name in proc_names:
        return _unsupported_capability_diagnostics(
            state,
            "tool_registration",
            [target_span],
            "agent tool registration",
        )

    profile = profile_defs.get(stmt.name)
    if profile is None:
        return []
    merged = _merge_adapter_state(state, profile_states.get(stmt.name, _AdapterDiagnosticState()))
    capabilities = _profile_capability_usage(
        profile,
        profile_defs=profile_defs,
        proc_names=proc_names,
    )
    diagnostics: list[lsp.Diagnostic] = []
    for feature, description in (
        ("capabilities", "composable agent capabilities"),
        ("deferred_tools", "on-demand capability loading"),
    ):
        if feature in capabilities:
            diagnostics.extend(
                _unsupported_capability_diagnostics(
                    merged,
                    feature,
                    [target_span],
                    description,
                    severity=lsp.DiagnosticSeverity.Error,
                    code="K-ADAPTER-CAPABILITY",
                )
            )
    diagnostics.extend(
        _newly_unsupported_requirement_diagnostics(
            state,
            merged,
            span_override=target_span,
        )
    )
    if "tool_registration" in capabilities:
        diagnostics.extend(
            _unsupported_capability_diagnostics(
                merged,
                "tool_registration",
                [target_span],
                "agent tool registration from this profile",
            )
        )
    if "mcp" in capabilities:
        diagnostics.extend(
            _unsupported_capability_diagnostics(
                merged,
                "mcp",
                [target_span],
                "MCP server directives from this profile",
            )
        )
    if "subagents" in capabilities:
        diagnostics.extend(
            _unsupported_capability_diagnostics(
                merged,
                "subagents",
                [target_span],
                "subagent delegation from this profile",
                severity=lsp.DiagnosticSeverity.Error,
                code="K-ADAPTER-SUBAGENTS",
            )
        )
    if "codemode" in capabilities:
        codemode = _unsupported_capability_diagnostics(
            merged,
            "codemode",
            [target_span],
            "CodeMode tool execution from this profile",
            severity=lsp.DiagnosticSeverity.Error,
            code="K-ADAPTER-CODEMODE",
        )
        if not codemode and "codemode_submit_outputs" in capabilities:
            codemode = _unsupported_capability_diagnostics(
                merged,
                "codemode_submit_outputs",
                [target_span],
                "CodeMode submit_outputs from this profile",
                severity=lsp.DiagnosticSeverity.Error,
                code="K-ADAPTER-CODEMODE",
            )
        diagnostics.extend(codemode)
    if "hooks" in capabilities:
        local = merged
        if profile.kind == "capability":
            for member in profile.hooks_members:
                local = _with_hooks_state(local, member)
        diagnostics.extend(_hooks_capability_diagnostics(local, span=target_span))
    diagnostics.extend(_guards_capability_diagnostics(merged, span=target_span))
    return diagnostics


def _profile_capability_usage(
    profile: ProfileDefStmt,
    *,
    profile_defs: dict[str, ProfileDefStmt],
    proc_names: set[str],
    active: frozenset[str] = frozenset(),
) -> set[AdapterCapability]:
    """Return capabilities exercised by a profile and composed profiles."""
    if profile.name in active:
        return set()

    capabilities: set[AdapterCapability] = set()
    if profile.kind == "capability":
        capabilities.add("capabilities")
        if profile.defer_members and profile.defer_members[-1].enabled:
            capabilities.add("deferred_tools")
    if profile.mcp_members:
        capabilities.add("mcp")
    if profile.subagent_members:
        capabilities.add("subagents")
    if any(_activation_state(member.enabled, member.fields) for member in profile.skills_members):
        capabilities.add("tool_registration")
    if any(_activation_state(member.enabled, member.fields) for member in profile.codemode_members):
        capabilities.add("codemode")
        if any(_submits_outputs(member.fields) for member in profile.codemode_members):
            capabilities.add("codemode_submit_outputs")
    if any(_activation_state(member.enabled, member.fields) for member in profile.hooks_members):
        capabilities.add("hooks")

    nested_active = active | {profile.name}
    for target in (*profile.use_targets, *profile.tool_names):
        if target in proc_names:
            capabilities.add("tool_registration")
            continue
        nested = profile_defs.get(target)
        if nested is not None:
            capabilities.update(
                _profile_capability_usage(
                    nested,
                    profile_defs=profile_defs,
                    proc_names=proc_names,
                    active=nested_active,
                )
            )
        elif target in profile.tool_names:
            capabilities.add("tool_registration")
    return capabilities


def _media_capability_diagnostics(
    state: _AdapterDiagnosticState,
    segments: Sequence[Segment],
    media_names: MediaNames,
) -> list[lsp.Diagnostic]:
    return _unsupported_capability_diagnostics(
        state,
        "media_input",
        media_prompt_spans(segments, media_names),
        "media input",
        severity=lsp.DiagnosticSeverity.Error,
    )


def _template_capability_diagnostics(
    state: _AdapterDiagnosticState,
    stmt: TemplateBlock,
    type_defs: dict[str, TypeDef],
) -> list[lsp.Diagnostic]:
    diagnostics: list[lsp.Diagnostic] = []
    for line in stmt.lines:
        diagnostics.extend(_template_line_capability_diagnostics(state, line, type_defs))
    return diagnostics


def _template_line_capability_diagnostics(
    state: _AdapterDiagnosticState,
    line: TemplateLine,
    type_defs: dict[str, TypeDef],
) -> list[lsp.Diagnostic]:
    return _structured_output_diagnostics(
        state,
        [
            (seg.type_expr, seg.loc, seg.type_expr.loc if seg.type_expr is not None else seg.loc)
            for seg in line.segments
            if isinstance(seg, OutputSegment)
        ],
        "structured template output fields",
        type_defs,
    )


_STREAM_CAPABILITIES: dict[str | None, tuple[AdapterCapability, str]] = {
    "Commentary": ("stream_events", "streamed commentary"),
    "str": ("text_deltas", "streamed raw text"),
    "Audio": ("audio_deltas", "streamed speech"),
}

_MEDIA_OUTPUTS: dict[str, tuple[AdapterCapability, str]] = {
    "Image": ("image_output", "image output"),
    "Audio": ("audio_output", "speech output"),
}


def _raw_invoke_capability_diagnostics(
    state: _AdapterDiagnosticState,
    stmt: RawInvokeStmt,
    type_defs: dict[str, TypeDef],
    media_names: MediaNames = _NO_MEDIA,
) -> list[lsp.Diagnostic]:
    if stmt.type_annotation in (None, "str"):
        return []
    span = stmt.type_expr.loc if stmt.type_expr is not None else stmt.loc
    if isinstance(stmt.type_expr, TypeApply) and stmt.type_expr.name == "Stream":
        # A stream is a text call whose agent publishes its commentary, or its raw text, while
        # it works; a speech call whose audio streams while the model speaks; or a typed call
        # whose output fields stream as they finish.
        chunk = [getattr(arg, "name", None) for arg in stmt.type_expr.args]
        if chunk == ["Commentary"] and state.mode != "agent" and span is not None:
            # Commentary is what an agent says between its tool calls; a direct call has none.
            return [
                lsp.Diagnostic(
                    range=_span_to_range(span),
                    severity=lsp.DiagnosticSeverity.Error,
                    code="K-AGENT-ONLY",
                    source="kedi",
                    message=(
                        "A Stream[Commentary] capture streams an agent's commentary, and this "
                        "call runs in direct mode (one request). Add > agent: pydantic"
                    ),
                )
            ]
        capability, description = _STREAM_CAPABILITIES.get(
            chunk[0] if len(chunk) == 1 else None, ("partial_outputs", "streamed output fields")
        )
        return _unsupported_capability_diagnostics(
            state, capability, [span], description, severity=lsp.DiagnosticSeverity.Error
        )
    output = _MEDIA_OUTPUTS.get(stmt.type_annotation.strip())
    # With attachments, the model names one: ``[best: Image] << Pick the sharpest of
    # <<photos>>.`` is structured output on an adapter without image output, and
    # ``[clip: Audio] << Which of <<clips>> barks?`` never speaks.
    names_attachment = output is not None and bool(media_prompt_spans(stmt.segments, media_names))
    if output is not None and media_names.calls and not names_attachment:
        # ``[img: Image] << Draw a cat.`` asks the model for an image, and
        # ``[speech: Audio] << Read this aloud.`` for speech, not for structured output.
        capability, description = output
        return _unsupported_capability_diagnostics(
            state,
            capability,
            [span],
            description,
            severity=lsp.DiagnosticSeverity.Error,
        )
    return _structured_output_diagnostics(
        state, [(stmt.type_expr, span, span)], "typed raw invoke captures", type_defs
    )


def _structured_output_diagnostics(
    state: _AdapterDiagnosticState,
    outputs: Sequence[tuple[TypeExpr | None, Span | None, Span | None]],
    description: str,
    type_defs: dict[str, TypeDef],
) -> list[lsp.Diagnostic]:
    """Check outputs, given as (type, capability span, format span), against the adapter."""
    diagnostics = _unsupported_capability_diagnostics(
        state,
        "structured_output",
        [capability_span for _, capability_span, _ in outputs],
        description,
    )
    if diagnostics or state.shortname is None:
        return diagnostics

    try:
        supported_formats = adapter_capabilities(state.shortname).supported_json_schema_formats
    except Exception:  # noqa: BLE001 - keep LSP diagnostics resilient  # pragma: no cover
        supported_formats = None
    if supported_formats is None:
        return diagnostics

    for type_expr, _, span in outputs:
        unsupported = _unsupported_type_formats(type_expr, type_defs, supported_formats)
        if not unsupported or span is None:
            continue
        type_name, schema_format = unsupported[0]
        diagnostics.append(
            lsp.Diagnostic(
                range=_span_to_range(span),
                severity=lsp.DiagnosticSeverity.Error,
                code="K-ADAPTER-SCHEMA-FORMAT",
                source="kedi",
                message=(
                    f"Adapter '{state.shortname}' does not support Kedi type "
                    f"'{type_name}' in structured output (JSON Schema format "
                    f"'{schema_format}'). Use Annotated[str, \"field description\"] "
                    "when a string with semantic guidance is sufficient."
                ),
            )
        )
    return diagnostics


def _unsupported_type_formats(
    expr: TypeExpr | None,
    type_defs: dict[str, TypeDef],
    supported_formats: frozenset[str],
    seen_types: frozenset[str] = frozenset(),
) -> list[tuple[str, str]]:
    if expr is None or isinstance(expr, (TypeLiteral, TypePython)):
        return []
    if isinstance(expr, TypeRef):
        schema_format = KEDI_RUNTIME_TYPE_JSON_SCHEMA_FORMATS.get(expr.name)
        if schema_format is not None and schema_format not in supported_formats:
            return [(expr.name, schema_format)]
        typedef = type_defs.get(expr.name)
        if typedef is None or expr.name in seen_types:
            return []
        nested_seen = seen_types | {expr.name}
        return [
            unsupported
            for field in typedef.fields
            for unsupported in _unsupported_type_formats(
                field.type_expr,
                type_defs,
                supported_formats,
                nested_seen,
            )
        ]
    if isinstance(expr, TypeApply):
        return [
            unsupported
            for arg in expr.args
            for unsupported in _unsupported_type_formats(
                arg,
                type_defs,
                supported_formats,
                seen_types,
            )
        ]
    if isinstance(expr, TypeUnion):
        return [
            *_unsupported_type_formats(
                expr.left,
                type_defs,
                supported_formats,
                seen_types,
            ),
            *_unsupported_type_formats(
                expr.right,
                type_defs,
                supported_formats,
                seen_types,
            ),
        ]
    return []


def _unsupported_capability_diagnostics(
    state: _AdapterDiagnosticState,
    feature: AdapterCapability,
    spans: Sequence[Span | None],
    description: str,
    *,
    severity: lsp.DiagnosticSeverity | None = None,
    code: str = "K-ADAPTER-CAPABILITY",
) -> list[lsp.Diagnostic]:
    supported = _adapter_supports(state, feature)
    if supported is not False or state.shortname is None:
        return []
    if severity is None:
        severity = (
            lsp.DiagnosticSeverity.Error
            if feature == "structured_output"
            else lsp.DiagnosticSeverity.Warning
        )
    return [
        lsp.Diagnostic(
            range=_span_to_range(span),
            severity=severity,
            code=code,
            source="kedi",
            message=(
                f"Adapter '{state.shortname}' does not support {description}; "
                "this construct will not be handled by that adapter."
            ),
        )
        for span in spans
        if span is not None
    ]


def _explicit_requirement_diagnostics(
    state: _AdapterDiagnosticState,
    *,
    entries: Sequence[tuple[AdapterCapability, Span | None]] | None = None,
    span_override: Span | None = None,
) -> list[lsp.Diagnostic]:
    if state.shortname is None:
        return []
    diagnostics: list[lsp.Diagnostic] = []
    selected_entries = state.requirements if entries is None else entries
    for requirement, source_span in selected_entries:
        if _adapter_capability_status(state, requirement) is not False:
            continue
        span = span_override or source_span
        if span is None:
            continue
        diagnostics.append(
            lsp.Diagnostic(
                range=_span_to_range(span),
                severity=lsp.DiagnosticSeverity.Error,
                code="K-ADAPTER-REQUIREMENT",
                source="kedi",
                message=(
                    f"Adapter '{state.shortname}' does not satisfy required capability "
                    f"'{requirement}'."
                ),
            )
        )
    return diagnostics


def _newly_unsupported_requirement_diagnostics(
    before: _AdapterDiagnosticState,
    after: _AdapterDiagnosticState,
    *,
    span_override: Span | None = None,
) -> list[lsp.Diagnostic]:
    entries = tuple(
        entry
        for entry in after.requirements
        if entry not in before.requirements
        or _adapter_capability_status(before, entry[0]) is not False
    )
    return _explicit_requirement_diagnostics(
        after,
        entries=entries,
        span_override=span_override,
    )


def _native_approval_capability_diagnostics(
    prog: Program | ProgramWithValidation,
    state: _AdapterDiagnosticState,
    warned_spans: set[tuple[str | None, int, int]],
) -> list[lsp.Diagnostic]:
    """Warn when a selected adapter cannot govern its own builtin or MCP tools.

    Kedi-registered ``ToolSpec`` callables still receive the common approval
    wrapper. The warning is intentionally limited to adapter-native calls,
    whose approval surface is unavailable for the selected adapter.
    """
    loc = state.approval_loc
    if loc is None or state.shortname is None:
        return []
    if _adapter_supports(state, "native_approvals") is not False:
        return []

    span = _approval_value_span(prog, loc, state.approval_plain_value) or loc
    key = (span.source_path, span.start_byte, span.end_byte)
    if key in warned_spans:
        return []
    warned_spans.add(key)
    return [
        lsp.Diagnostic(
            range=_span_to_range(span),
            severity=lsp.DiagnosticSeverity.Warning,
            code="K-ADAPTER-NATIVE-APPROVAL",
            source="kedi",
            message=(
                f"Adapter '{state.shortname}' cannot apply this approval policy to its "
                "builtin or MCP tools. Kedi-registered tools remain protected by Kedi."
            ),
        )
    ]


def _template_call_diagnostics(
    state: _AdapterDiagnosticState,
    loc: Span | None,
    segments: Sequence[Any],
    profile_defs: dict[str, ProfileDefStmt],
    proc_names: set[str],
) -> list[lsp.Diagnostic]:
    outputs = [seg for seg in segments if isinstance(seg, OutputSegment)]
    captures = [(seg.tools, seg.loc) for seg in outputs if seg.tools]
    return [
        *call_mode_diagnostics(
            state,
            loc,
            fields=any(not seg.tools for seg in outputs),
            captured=frozenset(name for tools, _ in captures for name in tools),
        ),
        *capture_tool_diagnostics(state, captures, profile_defs, proc_names, statement=loc),
        *reserved_field_diagnostics((seg.name, seg.loc) for seg in outputs),
    ]


def reserved_field_diagnostics(
    captures: Iterable[tuple[str, Span | None]],
) -> list[lsp.Diagnostic]:
    """#172: a capture cannot be named like the key a direct answer's tool calls use."""
    from kedi.agent_adapter.direct import TOOL_CALLS_KEY

    return [
        lsp.Diagnostic(
            range=_span_to_range(loc),
            severity=lsp.DiagnosticSeverity.Error,
            code="K-RESERVED-FIELD",
            source="kedi",
            message=(
                f"{TOOL_CALLS_KEY} is reserved for the tool calls of a direct answer; rename "
                "this capture"
            ),
        )
        for name, loc in captures
        if name == TOOL_CALLS_KEY and loc is not None
    ]


def _offered_procedures(
    used: frozenset[str], profile_defs: dict[str, ProfileDefStmt], proc_names: set[str]
) -> set[str] | None:
    """The procedures the used names offer, through the profiles they merge; ``None`` when a
    used name is neither a procedure nor a profile the editor can read (a Python value)."""

    offered: set[str] = set()
    pending, seen = list(used), set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in proc_names:
            offered.add(name)
        elif name in profile_defs:
            pending.extend(
                entry
                for use in profile_defs[name].use_members
                for entry in (use.name, *use.tool_names)
                if entry
            )
        elif name != "skills":
            return None
    return offered


def capture_tool_diagnostics(
    state: _AdapterDiagnosticState,
    captures: Sequence[tuple[Sequence[str], Span | None]],
    profile_defs: dict[str, ProfileDefStmt],
    proc_names: set[str],
    *,
    statement: Span | None,
) -> list[lsp.Diagnostic]:
    """#172: ``[x @tool]`` names a tool that ``> use:`` offers in its scope (``K-CAPTURE-TOOL``,
    whose quick fix adds the ``> use:`` above ``statement``): a procedure, a Python function or a
    capability's tool alike."""
    offered = _offered_procedures(state.used_names, profile_defs, proc_names)
    if offered is None:
        return []
    diagnostics: list[lsp.Diagnostic] = []
    for tools, loc in captures:
        for name in tools:
            if loc is None or name in offered:
                continue
            diagnostics.append(
                lsp.Diagnostic(
                    range=_span_to_range(loc),
                    severity=lsp.DiagnosticSeverity.Error,
                    code="K-CAPTURE-TOOL",
                    source="kedi",
                    message=(
                        f"@{name} needs > use: {name} in this scope: > use: offers the tool to "
                        "the model, and @ says where its result goes"
                    ),
                    data={
                        "use": name,
                        "line": (statement or loc).start_line - 1,
                    },
                )
            )
    return diagnostics


def call_mode_diagnostics(
    state: _AdapterDiagnosticState,
    loc: Span | None,
    *,
    fields: bool,
    captured: frozenset[str] = frozenset(),
) -> list[lsp.Diagnostic]:
    """#172: a model call in direct mode (no ``> agent:`` in scope) cannot use agent-only
    directives (``K-AGENT-ONLY``, ``K-ARTIFACTS-AGENT``), and an answer with fields is written
    before the scope's tools run (``K-DIRECT-TOOL-RESULT``); an `@` capture binds its tool's
    result, so a ``captured`` tool does not warn."""
    if state.mode == "agent":
        return []
    diagnostics = [
        lsp.Diagnostic(
            range=_span_to_range(span),
            severity=lsp.DiagnosticSeverity.Error,
            code="K-ARTIFACTS-AGENT" if name == "> artifacts:" else "K-AGENT-ONLY",
            source="kedi",
            message=(
                f"{name} belongs to agent mode, and the model calls in this scope run in "
                "direct mode (one request each). Add > agent: pydantic"
            ),
        )
        for name, span in state.agent_only
    ]
    uncaptured = sorted({label for name, label, _ in state.result_tools if name not in captured})
    if fields and uncaptured and loc is not None:
        names = ", ".join(uncaptured)
        diagnostics.append(
            lsp.Diagnostic(
                range=_span_to_range(loc),
                severity=lsp.DiagnosticSeverity.Warning,
                code="K-DIRECT-TOOL-RESULT",
                source="kedi",
                message=(
                    f"In direct mode the model writes this answer before {names} runs, so no "
                    "field can depend on its result. If one should, add > agent: pydantic; a "
                    "tool that only acts can declare -> None"
                ),
            )
        )
    return diagnostics


def _tool_may_return_value(prog: Program | ProgramWithValidation, name: str) -> bool:
    """Whether the tool ``name`` may return a value: anything but a procedure, or a function of
    the program's Python block, declared ``-> None``."""
    for proc in prog.procedures:
        if proc.name == name:
            annotation = (proc.return_type_annotation or "").strip()
            return annotation != "None"
    return name not in _prelude_functions_returning_none(prog.prelude)


def _prelude_functions_returning_none(prelude: str | None) -> frozenset[str]:
    """The functions the Python block defines with ``-> None``. A block that does not parse
    (the editor shows that error) declares none."""
    if not prelude:
        return frozenset()
    try:
        module = ast.parse(prelude)
    except SyntaxError:
        return frozenset()
    return frozenset(
        node.name
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and isinstance(node.returns, ast.Constant)
        and node.returns.value is None
    )


def _tool_label(prog: Program | ProgramWithValidation, name: str) -> str:
    """The name the model sees for the tool ``> use: name`` offers: a procedure's
    ``> tool: name:``, else ``name``."""
    for proc in prog.procedures:
        if proc.name == name and proc.tool is not None and proc.tool.name:
            return proc.tool.name
    return name
