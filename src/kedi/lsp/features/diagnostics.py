from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from typing import List, Optional, Union

from lsprotocol import types as lsp

from kedi.lang.ast import (
    AssignmentBlockStmt,
    AssignmentStmt,
    CallReference,
    CloseStmt,
    CodeModeDirectiveStmt,
    InputReference,
    LoopStmt,
    OutputSegment,
    ProcedureDef,
    Program,
    ProgramWithValidation,
    RawInvokeStmt,
    ReturnBlockStmt,
    ReturnStmt,
    SendStmt,
    SessionStmt,
    Span,
    TaskStmt,
    TypeApply,
    TypeExpr,
    TypeLiteral,
    TypePython,
    TypeRef,
    TypeUnion,
    VariableInitBlockStmt,
    VariableInitStmt,
    iter_profile_bodies,
    reference_span,
)
from kedi.lang.compiler.environment import CLI_ARGS_IDENTIFIER
from kedi.lang.compiler.type_system import UNSUPPORTED_KEDI_TYPE_NAMES
from kedi.lang.parser import KediDiagnostic, KediParseError
from kedi.lang.parser.text_initialization import text_initialization_errors
from kedi.lsp.ast_helpers import binding_name_span
from kedi.lsp.coordinates import span_to_range as _span_to_range
from kedi.lsp.coordinates import with_source_coordinates
from kedi.lsp.features.capabilities import _profile_capability_diagnostics, _scan_capability_scope
from kedi.lsp.features.scope import (
    _all_procedures,
    _control_body_statements,
    _iter_control_statements,
    _procedure_scope_entries,
    _resolve_value_declaration,
    _segments_of,
)
from kedi.lsp.features.symbols import _import_name_span, _merged_profile_defs
from kedi.lsp.module_surface import (
    import_resolution_error,
    imported_surface_for_program,
    load_imported_surface,
    program_path,
    resolved_import_path,
)
from kedi.lsp.parsing import parse_program
from kedi.packages.modules import describe_module_search_paths, module_search_paths

from .capability_state import _AdapterDiagnosticState, _profile_adapter_state
from .media import media_names
from .substitution_types import substitution_type_diagnostics


@with_source_coordinates(1)
def compute_diagnostics(
    source: str,
    source_path: Optional[str],
    *,
    codemode_preload_warning_threshold: int = 5,
    interactive: bool = False,
) -> List[lsp.Diagnostic]:
    """Parse ``source`` and surface every ``KediDiagnostic`` as LSP."""
    try:
        prog = parse_program(source, source_path=source_path)
        if interactive:
            from kedi.lang.parser.control_flow_validation import validate_control_flow

            validate_control_flow(prog, interactive=True)
        out = _missing_import_diagnostics(prog)
        out.extend(_subagent_profile_diagnostics(prog))
        out.extend(_adapter_capability_diagnostics(prog))
        out.extend(_annotated_type_diagnostics(prog))
        out.extend(_dict_output_diagnostics(prog))
        out.extend(_stream_type_diagnostics(prog))
        out.extend(_task_send_reference_diagnostics(prog))
        out.extend(_unawaited_task_diagnostics(prog, source))
        out.extend(_open_session_loop_diagnostics(prog))
        out.extend(_assignment_diagnostics(prog))
        out.extend(substitution_type_diagnostics(prog))
        out.extend(_diag_to_lsp(error) for error in text_initialization_errors(prog))
        out.extend(
            _codemode_preload_diagnostics(
                prog,
                threshold=codemode_preload_warning_threshold,
            )
        )
        for warning in prog.parser_warnings:
            out.append(_diag_to_lsp(warning))
        return out
    except KediParseError as exc:
        return [_diag_to_lsp(d) for d in exc.diagnostics]


def _diag_to_lsp(d: KediDiagnostic) -> lsp.Diagnostic:
    severity = (
        lsp.DiagnosticSeverity.Error if d.severity == "error" else lsp.DiagnosticSeverity.Warning
    )
    return lsp.Diagnostic(
        range=_span_to_range(d.span),
        severity=severity,
        code=d.code,
        source="kedi",
        message=d.message,
    )


def _codemode_preload_diagnostics(
    prog: Program | ProgramWithValidation,
    *,
    threshold: int,
) -> list[lsp.Diagnostic]:
    directives: list[CodeModeDirectiveStmt | object] = [
        item
        for item in _iter_control_statements(prog.ordered_toplevel or prog.toplevel_body)
        if isinstance(item, CodeModeDirectiveStmt)
    ]
    for procedure in _all_procedures(prog):
        directives.extend(
            statement
            for statement in _iter_control_statements(procedure.body)
            if isinstance(statement, CodeModeDirectiveStmt)
        )
    directives.extend(
        member
        for profile in prog.profile_defs.values()
        for body in iter_profile_bodies(profile)
        for member in body.codemode_members
    )

    diagnostics: list[lsp.Diagnostic] = []
    seen_locations: set[tuple[str | None, int, int]] = set()
    for directive in directives:
        fields = getattr(directive, "fields", ())
        preload_field = next(
            (field for field in fields if field.name == "preload_tools"),
            None,
        )
        if preload_field is None or preload_field.backtick_code is not None:
            continue
        names = (
            preload_field.plain_values
            if preload_field.plain_values is not None
            else [preload_field.plain_value]
            if preload_field.plain_value
            else []
        )
        unique_count = len(dict.fromkeys(names))
        if unique_count <= threshold or preload_field.loc is None:
            continue
        location = (
            preload_field.loc.source_path,
            preload_field.loc.start_byte,
            preload_field.loc.end_byte,
        )
        if location in seen_locations:
            continue
        seen_locations.add(location)
        diagnostics.append(
            _warning(
                preload_field.loc,
                "kedi.codemode.excessive_preload",
                "Many tools are preloaded. Unused or rarely used schemas can enlarge context, "
                "increase cost, and obscure relevant information. Consider preloading only "
                "tools required at the start of the run.",
            )
        )
    return diagnostics


def _annotated_type_diagnostics(
    prog: Union[Program, ProgramWithValidation],
) -> List[lsp.Diagnostic]:
    out: List[lsp.Diagnostic] = []
    for expr in (*_iter_type_exprs(prog), *_iter_capture_type_exprs(prog)):
        _collect_annotated_type_diagnostics(expr, out)
    return out


def _dict_output_diagnostics(
    prog: Program | ProgramWithValidation,
) -> list[lsp.Diagnostic]:
    out: list[lsp.Diagnostic] = []
    for statements in (prog.toplevel_body, *(proc.body for proc in _all_procedures(prog))):
        for stmt in _iter_control_statements(statements):
            if isinstance(stmt, RawInvokeStmt):
                _collect_dict_output_diagnostics(stmt.type_expr, out)
            for segment in _segments_of(stmt):
                if isinstance(segment, OutputSegment):
                    _collect_dict_output_diagnostics(segment.type_expr, out)
    return out


def _task_send_reference_diagnostics(
    prog: Program | ProgramWithValidation,
) -> list[lsp.Diagnostic]:
    """A reference attaches media to a session's turn; `> send` to a subagent task takes text
    (#248). The runtime knows the handle only when it runs; the editor knows its binding."""

    out: list[lsp.Diagnostic] = []
    for statements in (prog.toplevel_body, *(proc.body for proc in _all_procedures(prog))):
        bound = list(_iter_control_statements(statements))
        tasks = {stmt.binder for stmt in bound if isinstance(stmt, TaskStmt)}
        tasks -= {stmt.binder for stmt in bound if isinstance(stmt, SessionStmt)}
        for stmt in bound:
            if not (isinstance(stmt, SendStmt) and stmt.handle in tasks):
                continue
            for line in stmt.template.lines:
                for segment in line.segments:
                    if isinstance(segment, (InputReference, CallReference)):
                        span = reference_span(segment)
                        assert span is not None  # A parsed reference has its span.
                        out.append(
                            _error(
                                span,
                                "K-REFERENCE-CONTEXT",
                                f"References (<<{segment.name}>>) are not allowed in > send to a "
                                "subagent task: a task's input is text. A reference attaches "
                                "media to a > task prompt or a session's turn.",
                            )
                        )
    return out


def _unawaited_task_diagnostics(
    prog: Program | ProgramWithValidation, source: str
) -> list[lsp.Diagnostic]:
    """A ``> task`` whose handle nothing after it names is never awaited: the run cancels it
    and fails when the program ends (``K-TASK-UNAWAITED``). Any later mention of the handle (an
    ``> await``, Python's ``job.wait()``, a ``> send``) counts, so no program that awaits is
    flagged."""

    out: list[lsp.Diagnostic] = []
    for statements in (prog.toplevel_body, *(proc.body for proc in _all_procedures(prog))):
        for stmt in _iter_control_statements(statements):
            if not isinstance(stmt, TaskStmt) or stmt.binder_loc is None or stmt.loc is None:
                continue
            after = source.encode()[stmt.loc.end_byte :].decode(errors="replace")
            if re.search(rf"(?<![\w.]){re.escape(stmt.binder)}(?!\w)", after):
                continue
            out.append(
                _warning(
                    stmt.binder_loc,
                    "K-TASK-UNAWAITED",
                    f"Task {stmt.binder!r} is never awaited: the run cancels it and fails when the "
                    f"program ends. Add > await [result]: {stmt.binder}",
                )
            )
    return out


def _open_session_loop_diagnostics(prog: Program | ProgramWithValidation) -> list[lsp.Diagnostic]:
    """A ``> loop`` over a session ends only when the session does: a body with no
    ``> close`` of it, and no ``=`` that leaves the loop, waits for more events forever
    (``K-SESSION-LOOP-OPEN``)."""

    out: list[lsp.Diagnostic] = []
    for statements in (prog.toplevel_body, *(proc.body for proc in _all_procedures(prog))):
        flat = list(_iter_control_statements(statements))
        sessions = {stmt.binder for stmt in flat if isinstance(stmt, SessionStmt)}
        for stmt in flat:
            if not isinstance(stmt, LoopStmt) or stmt.iterable_loc is None:
                continue
            session = stmt.iterable_code.strip()
            if session not in sessions:
                continue
            if any(
                (isinstance(inner, CloseStmt) and inner.handle == session)
                or isinstance(inner, (ReturnStmt, ReturnBlockStmt))
                for inner in _iter_control_statements(stmt.body)
            ):
                continue
            out.append(
                _warning(
                    stmt.iterable_loc,
                    "K-SESSION-LOOP-OPEN",
                    f"This loop ends only when session {session!r} does, and nothing in it "
                    "closes the session: it waits for more events forever. Close it in the "
                    f"loop on a turn_complete event: > close: {session}",
                )
            )
    return out


def _stream_type_diagnostics(prog: Program | ProgramWithValidation) -> list[lsp.Diagnostic]:
    """A stream is, for now, only a raw capture's type: ``Stream[Commentary]``, ``Stream[str]``,
    ``Stream[Audio]``, or ``Stream[Report]`` for a type with fields."""
    if any(typedef.name == "Stream" for typedef in prog.type_defs):
        return []
    misplaced = [stream for expr in _iter_type_exprs(prog) for stream in _stream_types(expr)]
    unavailable: list[TypeRef | TypeApply] = []
    for statements in (prog.toplevel_body, *(proc.body for proc in _all_procedures(prog))):
        for stmt in _iter_control_statements(statements):
            if not isinstance(stmt, RawInvokeStmt):
                continue
            for stream in _stream_types(stmt.type_expr):
                if stream is not stmt.type_expr:
                    misplaced.append(stream)
                elif _stream_chunk_name(stream) in _NOT_STREAMS:
                    unavailable.append(stream)
    return [
        _error(
            stream.loc,
            "K-STREAM-POSITION",
            "Only a raw capture streams, as in [answer: Stream[Commentary]] << ...",
        )
        for stream in misplaced
        if stream.loc is not None
    ] + [
        _error(
            stream.loc,
            "K-STREAM-CHUNK",
            "A stream's chunks are Commentary, str, Audio, or the fields of a type with fields, "
            "as in Stream[Report]: what an agent says while it works, the raw text it sends, "
            "the speech a model produces, or each field of its output as it finishes.",
        )
        for stream in unavailable
        if stream.loc is not None
    ]


# Types without fields, which cannot stream: a nested type such as ``list[str]`` has no name.
_NOT_STREAMS = frozenset(
    {
        None,
        "Any",
        "Image",
        "None",
        "bool",
        "bytes",
        "date",
        "datetime",
        "dict",
        "float",
        "int",
        "list",
        "object",
        "set",
        "time",
        "tuple",
    }
)


def _stream_chunk_name(stream: TypeRef | TypeApply) -> str | None:
    if isinstance(stream, TypeApply) and len(stream.args) == 1:
        chunk = stream.args[0]
        return chunk.name if isinstance(chunk, TypeRef) else None
    return None


def _stream_types(expr: TypeExpr | None) -> Iterator[TypeRef | TypeApply]:
    if isinstance(expr, (TypeRef, TypeApply)) and expr.name == "Stream":
        yield expr
    if isinstance(expr, TypeApply):
        for arg in expr.args:
            yield from _stream_types(arg)
    elif isinstance(expr, TypeUnion):
        yield from _stream_types(expr.left)
        yield from _stream_types(expr.right)


def _collect_dict_output_diagnostics(
    expr: TypeExpr | None,
    out: list[lsp.Diagnostic],
) -> None:
    if isinstance(expr, (TypeRef, TypeApply)) and expr.name in {"dict", "Dict"}:
        if expr.loc is not None:
            out.append(
                _warning(
                    expr.loc,
                    "K-OUTPUT-OPEN-DICT",
                    "This model-output dict has an open-ended key structure. Use a TypedDict "
                    "or custom type when the keys are known; for dynamic keys, explicitly "
                    "describe the expected keys and values in the prompt or Annotated metadata.",
                )
            )
    elif isinstance(expr, TypeApply):
        # Annotated metadata describes values; it does not declare fixed keys.
        if expr.name == "Annotated":
            for arg in expr.args[:1]:
                _collect_dict_output_diagnostics(arg, out)
        elif expr.name in {"list", "List", "Optional", "Union"}:
            for arg in expr.args:
                _collect_dict_output_diagnostics(arg, out)
    elif isinstance(expr, TypeUnion):
        _collect_dict_output_diagnostics(expr.left, out)
        _collect_dict_output_diagnostics(expr.right, out)


def _assignment_diagnostics(
    prog: Program | ProgramWithValidation,
) -> List[lsp.Diagnostic]:
    imported_values = imported_surface_for_program(prog).values
    out: List[lsp.Diagnostic] = []

    def visit(
        statements: Sequence[object],
        proc: ProcedureDef | None,
        ancestors: tuple[ProcedureDef, ...],
    ) -> None:
        for stmt in _iter_control_statements(statements):
            if not isinstance(stmt, (AssignmentStmt, AssignmentBlockStmt)):
                continue
            target_span = binding_name_span(stmt)
            if target_span is None:
                continue
            if stmt.name == CLI_ARGS_IDENTIFIER:
                out.append(
                    _error(
                        target_span,
                        "K-ASSIGN-RESERVED",
                        f"Reserved CLI argument binding '{CLI_ARGS_IDENTIFIER}' cannot be assigned.",
                    )
                )
                continue
            if stmt.name in imported_values:
                continue
            if (
                _resolve_value_declaration(
                    prog,
                    proc,
                    ancestors,
                    stmt.name,
                    target_span,
                )
                is None
            ):
                out.append(
                    _error(
                        target_span,
                        "K-ASSIGN-UNKNOWN",
                        f"Cannot assign unknown Kedi binding '{stmt.name}'.",
                    )
                )

    visit(prog.toplevel_body, None, ())
    for proc, ancestors in _procedure_scope_entries(prog):
        visit(proc.body, proc, ancestors)
    return out


def _iter_type_exprs(prog: Union[Program, ProgramWithValidation]):
    for typedef in prog.type_defs:
        for field in typedef.fields:
            yield field.type_expr
    for profile in prog.profile_defs.values():
        for member in (
            entry for body in iter_profile_bodies(profile) for entry in body.output_members
        ):
            yield member.type_expr
    for proc in _all_procedures(prog):
        yield proc.return_type_expr
        for expr in (proc.param_type_exprs or {}).values():
            yield expr
        for stmt in proc.body:
            yield from _iter_stmt_type_exprs(stmt)
    for stmt in prog.toplevel_body:
        yield from _iter_stmt_type_exprs(stmt)
    if prog.toplevel_return is not None:
        yield from _iter_stmt_type_exprs(prog.toplevel_return)


def _iter_stmt_type_exprs(stmt):
    if isinstance(stmt, (VariableInitStmt, VariableInitBlockStmt)):
        yield stmt.type_expr
    for segment in _segments_of(stmt):
        if isinstance(segment, OutputSegment):
            yield segment.type_expr
    for child in _control_body_statements(stmt):
        yield from _iter_stmt_type_exprs(child)


def _iter_capture_type_exprs(prog: Union[Program, ProgramWithValidation]):
    """The types of raw captures (``[x: Type] << ...``). ``_iter_type_exprs`` leaves them out:
    the stream check reads it as every position where a stream is misplaced."""
    for statements in (prog.toplevel_body, *(proc.body for proc in _all_procedures(prog))):
        for stmt in _iter_control_statements(statements):
            if isinstance(stmt, RawInvokeStmt):
                yield stmt.type_expr


def _collect_annotated_type_diagnostics(
    expr: Optional[TypeExpr],
    out: List[lsp.Diagnostic],
) -> None:
    if expr is None:
        return
    if isinstance(expr, (TypeRef, TypeApply)):
        if expr.name in UNSUPPORTED_KEDI_TYPE_NAMES and expr.loc is not None:
            out.append(
                _error(
                    expr.loc,
                    "K-TYPE-UNSUPPORTED",
                    f"Unsupported Kedi type annotation '{expr.name}'.",
                )
            )
    if isinstance(expr, TypeApply):
        if expr.name == "Annotated" and expr.loc is not None:
            _collect_annotated_metadata_diagnostics(expr, expr.loc, out)
        for arg in expr.args:
            _collect_annotated_type_diagnostics(arg, out)
    elif isinstance(expr, TypeUnion):
        _collect_annotated_type_diagnostics(expr.left, out)
        _collect_annotated_type_diagnostics(expr.right, out)


def _collect_annotated_metadata_diagnostics(
    expr: TypeApply,
    span: Span,
    out: List[lsp.Diagnostic],
) -> None:
    """Warn about ``Annotated[type, *metadata]`` that Kedi cannot use, by the runtime's own
    reading (``resolved_types._description`` and the type compiler): the first string is the
    description as long as only validation metadata precedes it; a backtick expression is kept
    as validation metadata or decision criteria; anything else does nothing. A backtick is never
    evaluated here, so nothing that depends on its value is reported: not the backtick itself,
    and not a description that follows it (the runtime keeps one after ``Constraints(...)`` and
    drops one after a value that is not validation metadata)."""
    metadata = expr.args[1:]
    if not metadata:
        out.append(
            _warning(
                span,
                "K-ANNOTATED-DESCRIPTION",
                "Annotated[type] is accepted as the runtime type, but Kedi "
                "Annotated metadata should include a string description: "
                'Annotated[type, "description"].',
            )
        )
        return
    strings = [index for index, item in enumerate(metadata) if _is_string_type_literal(item)]
    computed = {index for index, item in enumerate(metadata) if isinstance(item, TypePython)}
    if not strings and not computed:
        out.append(
            _warning(
                span,
                "K-ANNOTATED-DESCRIPTION",
                'Kedi Annotated metadata expects Annotated[type, "description"]; '
                "the second argument should be a string literal or a backtick expression "
                "such as `Constraints(...)`.",
            )
        )
        return
    described = bool(strings) and all(index in computed for index in range(strings[0]))
    for index, item in enumerate(metadata):
        if index in computed or (described and index == strings[0]):
            continue
        if strings and index == strings[0]:
            out.append(
                _warning(
                    item.loc or span,
                    "K-ANNOTATED-DESCRIPTION",
                    "Kedi reads the description only as the first metadata argument (validation "
                    "metadata in backticks may precede it), so this one is dropped. Write "
                    'Annotated[type, "description", ...].',
                )
            )
        else:
            out.append(
                _warning(
                    item.loc or span,
                    "K-ANNOTATED-EXTRA",
                    "Kedi keeps one string description and backtick metadata such as "
                    "`Constraints(...)`; this extra Annotated metadata is ignored.",
                )
            )


def _is_string_type_literal(expr: TypeExpr) -> bool:
    return isinstance(expr, TypeLiteral) and isinstance(expr.value, str)


def _warning(span: Span, code: str, message: str) -> lsp.Diagnostic:
    return lsp.Diagnostic(
        range=_span_to_range(span),
        severity=lsp.DiagnosticSeverity.Warning,
        code=code,
        source="kedi",
        message=message,
    )


def _error(span: Span, code: str, message: str) -> lsp.Diagnostic:
    return lsp.Diagnostic(
        range=_span_to_range(span),
        severity=lsp.DiagnosticSeverity.Error,
        code=code,
        source="kedi",
        message=message,
    )


def _missing_import_diagnostics(
    prog: Program | ProgramWithValidation,
) -> List[lsp.Diagnostic]:
    diagnostics: list[lsp.Diagnostic] = []
    for module_import in prog.imports:
        resolution_error = import_resolution_error(prog, module_import.module)
        if resolution_error is not None:
            span = _import_name_span(prog, module_import) or module_import.loc
            if span is not None:
                diagnostics.append(
                    lsp.Diagnostic(
                        range=_span_to_range(span),
                        severity=lsp.DiagnosticSeverity.Error,
                        code="K-IMPORT-CORRUPT",
                        source="kedi",
                        message=(
                            f"installed package for import {module_import.module!r} is invalid: "
                            f"{resolution_error}"
                        ),
                    )
                )
            continue
        module_path = resolved_import_path(prog, module_import.module)
        if module_path is not None:
            imported = load_imported_surface(module_path, set(), module_import.module)
            exported_names = imported.exported_names()
            for name in dict.fromkeys(module_import.names):
                if name in exported_names:
                    continue
                span = module_import.name_locs[name]
                diagnostics.append(
                    lsp.Diagnostic(
                        range=_span_to_range(span),
                        severity=lsp.DiagnosticSeverity.Error,
                        code="K-IMPORT-NAME",
                        source="kedi",
                        message=f"module '{module_import.module}' does not export '{name}'",
                    )
                )
            continue
        span = _import_name_span(prog, module_import) or module_import.loc
        if span is None:
            continue
        paths = module_search_paths(module_import.module, source_path=program_path(prog))
        diagnostics.append(
            lsp.Diagnostic(
                range=_span_to_range(span),
                severity=lsp.DiagnosticSeverity.Error,
                code="K-IMPORT-NOT-FOUND",
                source="kedi",
                message=(
                    f"imported module '{module_import.module}' not found: "
                    f"{describe_module_search_paths(paths)}"
                ),
            )
        )
    return diagnostics


def _subagent_profile_diagnostics(
    prog: Program | ProgramWithValidation,
) -> list[lsp.Diagnostic]:
    profile_defs = _merged_profile_defs(prog, imported_surface_for_program(prog))
    diagnostics: list[lsp.Diagnostic] = []
    graph = {
        name: tuple(
            entry.name for body in iter_profile_bodies(profile) for entry in body.subagent_members
        )
        for name, profile in prog.profile_defs.items()
    }

    for profile in prog.profile_defs.values():
        for entry in (
            entry for body in iter_profile_bodies(profile) for entry in body.subagent_members
        ):
            if entry.name in profile_defs or entry.loc is None:
                continue
            diagnostics.append(
                lsp.Diagnostic(
                    range=_span_to_range(entry.loc),
                    severity=lsp.DiagnosticSeverity.Error,
                    code="K-SUBAGENT-UNKNOWN",
                    source="kedi",
                    message=(
                        f"Unknown subagent profile '{entry.name}' referenced by "
                        f"profile '{profile.name}'"
                    ),
                )
            )

    visited: set[str] = set()
    active: list[str] = []
    active_set: set[str] = set()

    def visit(profile_name: str) -> None:
        if profile_name in visited:
            return
        if profile_name in active_set:
            cycle_start = active.index(profile_name)
            cycle = (*active[cycle_start:], profile_name)
            parent = prog.profile_defs[cycle[0]]
            entry = next(
                item
                for body in iter_profile_bodies(parent)
                for item in body.subagent_members
                if item.name == cycle[1]
            )
            assert entry.loc is not None
            diagnostics.append(
                lsp.Diagnostic(
                    range=_span_to_range(entry.loc),
                    severity=lsp.DiagnosticSeverity.Error,
                    code="K-SUBAGENT-CYCLE",
                    source="kedi",
                    message=("Cyclic subagent profile reference: " + " -> ".join(cycle)),
                )
            )
            return
        active.append(profile_name)
        active_set.add(profile_name)
        for child_name in graph.get(profile_name, ()):
            if child_name in graph:
                visit(child_name)
        active.pop()
        active_set.remove(profile_name)
        visited.add(profile_name)

    for profile_name in graph:
        visit(profile_name)
    return diagnostics


def _adapter_capability_diagnostics(
    prog: Program | ProgramWithValidation,
) -> list[lsp.Diagnostic]:
    imported_surface = imported_surface_for_program(prog)
    profile_defs = _merged_profile_defs(prog, imported_surface)
    proc_names = {proc.name for proc in _all_procedures(prog)}
    proc_names.update(imported_surface.procedures)
    profile_states = {
        name: _profile_adapter_state(profile) for name, profile in profile_defs.items()
    }
    type_defs = {typedef.name: typedef for typedef in prog.type_defs}
    type_defs.update(imported_surface.types)

    diagnostics: list[lsp.Diagnostic] = []
    warned_approval_spans: set[tuple[str | None, int, int]] = set()
    for profile in prog.profile_defs.values():
        diagnostics.extend(
            _profile_capability_diagnostics(
                prog,
                profile,
                _profile_adapter_state(profile),
                warned_approval_spans,
            )
        )

    diagnostics.extend(
        _scan_capability_scope(
            prog,
            prog.ordered_toplevel or prog.toplevel_body,
            _AdapterDiagnosticState(),
            profile_defs,
            profile_states,
            proc_names,
            type_defs,
            warned_approval_spans,
            media_names=media_names(prog),
        )
    )
    # An agent-only directive used by several model calls is reported once.
    unique: dict[tuple[object, ...], lsp.Diagnostic] = {}
    for index, diagnostic in enumerate(diagnostics):
        start, end = diagnostic.range.start, diagnostic.range.end
        key = (
            (diagnostic.code, start.line, start.character, end.line, end.character)
            if diagnostic.code in ("K-AGENT-ONLY", "K-ARTIFACTS-AGENT")
            else (index,)
        )
        unique.setdefault(key, diagnostic)
    return list(unique.values())
