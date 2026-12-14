from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional, Sequence

from lsprotocol import types as lsp
from tree_sitter import Node

from kedi.lang.ast import (
    AdapterDirectiveStmt,
    AgentConnectionField,
    AgentDirectiveStmt,
    ApprovalDirectiveStmt,
    ArtifactsDirectiveStmt,
    ArtifactsField,
    AssignmentBlockStmt,
    AssignmentStmt,
    AutoSpec,
    BacktickLineStmt,
    CallSegment,
    CodeModeDirectiveStmt,
    ConditionalLoopStmt,
    EffortDirectiveStmt,
    EvalDataset,
    EvalMetric,
    EvalSuite,
    FallbackDirectiveStmt,
    GuardsDirectiveStmt,
    HistoryDirectiveStmt,
    HooksDirectiveStmt,
    IfStmt,
    InputSegment,
    JudgeDefStmt,
    LoopStmt,
    McpDirectiveStmt,
    McpField,
    ModelDirectiveStmt,
    OptimizeSpan,
    OutputSegment,
    PackageMetadata,
    ProcedureDef,
    ProfileAdapterEntry,
    ProfileAgentEntry,
    ProfileApprovalEntry,
    ProfileArtifactsEntry,
    ProfileCodeModeEntry,
    ProfileDeferEntry,
    ProfileDefStmt,
    ProfileEffortEntry,
    ProfileFallbackEntry,
    ProfileGuardsEntry,
    ProfileHistoryEntry,
    ProfileHooksEntry,
    ProfileMaxAgentsEntry,
    ProfileMcpEntry,
    ProfileModelEntry,
    ProfileOutputEntry,
    ProfileRequiresEntry,
    ProfileRetriesEntry,
    ProfileSettingsEntry,
    ProfileSkillsEntry,
    ProfileSystemEntry,
    ProfileWorkflowEntry,
    Program,
    ProgramWithValidation,
    PythonBlock,
    PythonExprSegment,
    RawInvokeStmt,
    RequiresDirectiveStmt,
    RetriesDirectiveStmt,
    ReturnBlockStmt,
    ReturnStmt,
    SettingsDirectiveStmt,
    SettingsField,
    ShowStmt,
    SkillsDirectiveStmt,
    Span,
    SystemDirectiveStmt,
    TaskGroupStmt,
    TemplateBlock,
    TemplateLine,
    TestCase,
    TestSuite,
    TextSegment,
    ToolDeclaration,
    TypeDef,
    TypeField,
    UseDirectiveStmt,
    VariableInitBlockStmt,
    VariableInitStmt,
)
from kedi.lang.ast_walk import iter_child_nodes
from kedi.lang.parser import KediParseError
from kedi.lang.parser.parser import parse as _ts_parse
from kedi.lsp.ast_helpers import is_public_export_name
from kedi.lsp.coordinates import position_inside as _position_inside
from kedi.lsp.coordinates import span_to_range as _span_to_range
from kedi.lsp.coordinates import with_source_coordinates
from kedi.lsp.features.directive_help import (
    _adapter_directive_markdown,
    _agent_connection_field_markdown,
    _agent_directive_markdown,
    _agent_tool_markdown,
    _approval_directive_markdown,
    _artifacts_directive_markdown,
    _artifacts_field_markdown,
    _codemode_directive_markdown,
    _effort_directive_markdown,
    _fallback_directive_markdown,
    _guards_markdown,
    _history_directive_markdown,
    _hooks_directive_markdown,
    _judge_markdown,
    _known_type_markdown,
    _mcp_directive_markdown,
    _mcp_field_markdown,
    _model_directive_markdown,
    _prelude_type_markdown,
    _proc_param_annotation,
    _proc_signature_markdown,
    _profile_adapter_entry_markdown,
    _profile_agent_entry_markdown,
    _profile_approval_entry_markdown,
    _profile_artifacts_entry_markdown,
    _profile_codemode_entry_markdown,
    _profile_effort_entry_markdown,
    _profile_history_entry_markdown,
    _profile_hooks_entry_markdown,
    _profile_mcp_entry_markdown,
    _profile_model_entry_markdown,
    _profile_retries_entry_markdown,
    _profile_settings_entry_markdown,
    _profile_signature_markdown,
    _profile_skills_entry_markdown,
    _profile_system_entry_markdown,
    _python_agent_tool_markdown,
    _python_module_scope_type_markdown,
    _requires_directive_markdown,
    _retries_directive_markdown,
    _settings_directive_markdown,
    _settings_field_markdown,
    _skills_directive_markdown,
    _system_directive_markdown,
    _tool_declaration_markdown,
    _type_expr_to_str,
    _type_field_annotation,
    _type_signature_markdown,
    _use_directive_markdown,
)
from kedi.lsp.features.python_regions import _position_in_python_hover_region
from kedi.lsp.features.resolution import _resolve_symbol_at
from kedi.lsp.features.scope import (
    _all_procedures,
    _all_type_defs,
    _module_scope_python_names,
    _prelude_defined_names,
    _procedure_for_declaration,
    _python_block_definition,
    _type_def_for_declaration,
)
from kedi.lsp.features.symbols import _merged_profile_defs
from kedi.lsp.features.type_support import _known_lsp_type_origin
from kedi.lsp.module_surface import ImportedSurface, ImportedValueInfo, imported_surface_for_program
from kedi.lsp.parsing import parse_program


@with_source_coordinates(1)
def compute_hover(
    source: str, source_path: Optional[str], pos: lsp.Position
) -> Optional[lsp.Hover]:
    """Markdown hover for the symbol under the cursor."""
    # Embedded Python owns hover inside its exact source regions. Returning a Kedi
    # fallback here races the editor's Pyright/Pylance forwarding provider and can
    # mask the Python symbol/type information with a generic statement hover.
    if _position_in_python_hover_region(source, pos):
        return None
    try:
        prog = parse_program(source, source_path=source_path)
    except KediParseError:
        return None
    if (doc_hover := _docstring_hover(prog, pos)) is not None:
        return doc_hover
    if _position_in_comment(source, pos):
        return None
    sym = _resolve_symbol_at(prog, pos)
    if sym is None:
        # Fall back to "generic statement" hover so the cursor inside
        # known regions at least returns something descriptive.
        return _generic_hover(prog, pos)

    range_ = _span_to_range(sym.cursor_span)
    imported_surface = imported_surface_for_program(prog)
    proc_by_name = {p.name: p for p in prog.procedures}
    proc_by_name.update(imported_surface.procedures)
    type_by_name = {t.name: t for t in prog.type_defs}
    type_by_name.update(imported_surface.types)

    declaring = _smallest_enclosing(prog, pos) if sym.cursor_span == sym.declaration_span else None
    if isinstance(declaring, RawInvokeStmt):
        # A capture keeps the raw invoke description: its type and how the reply arrives.
        text = _describe_ast_node(declaring) or ""
    elif sym.kind == "module":
        module_info = imported_surface.modules.get(sym.name)
        if module_info is None:
            text = (
                f"`> import: {sym.name}`\n\n"
                "Module could not be resolved from the current file or Kedi's built-in modules."
            )
        else:
            text = f"**Module** `{sym.name}`"
            if module_info.docstring:
                text += f"\n\n{module_info.docstring}"
    elif sym.kind == "agent_tool":
        target = _procedure_for_declaration(prog, sym.declaration_span) or proc_by_name.get(
            sym.name
        )
        if target is not None:
            text = _agent_tool_markdown(sym.name, target)
        elif (binding := _python_block_definition(prog, sym.name)) is not None:
            text = _python_agent_tool_markdown(sym.name, binding)
        else:
            text = (
                f"**Agent tool** `> use: {sym.name}`\n\n"
                f"No procedure or Python function named `{sym.name}` is defined in this "
                "module, its Python blocks, or its imports."
            )
    elif sym.kind == "procedure":
        target = _procedure_for_declaration(prog, sym.declaration_span) or proc_by_name.get(
            sym.name
        )
        if target is not None:
            text = _proc_signature_markdown(target)
        else:
            text = f"**{sym.name}** — procedure not found in this module."
    elif sym.kind == "type":
        target = _type_def_for_declaration(prog, sym.declaration_span) or type_by_name.get(sym.name)
        if target is not None:
            text = _type_signature_markdown(target)
        elif (origin := _known_lsp_type_origin(sym.name)) is not None:
            text = _known_type_markdown(sym.name, origin)
        elif sym.name in _prelude_defined_names(prog.prelude):
            text = _prelude_type_markdown(sym.name)
        elif sym.name in _module_scope_python_names(prog):
            text = _python_module_scope_type_markdown(sym.name)
        else:
            text = (
                f"`{sym.name}`\n\n"
                "Not resolved statically. This type must be provided by the runtime environment."
            )
    elif sym.kind in ("parameter", "param_decl"):
        if sym.scope_proc is not None:
            text = (
                f"`{sym.name}: {_proc_param_annotation(sym.scope_proc, sym.name)}`\n\n"
                f"Parameter of `@{sym.scope_proc.name}`."
            )
        else:
            text = f"`{sym.name}`\n\nParameter."
    elif sym.kind == "loop_binder":
        text = (
            f"**Loop binder** `{sym.name}: int`\n\n"
            "Available only while this sequential range-loop iteration executes. "
            "The previous binding is restored after the loop."
        )
    elif sym.kind == "local":
        text = (
            f"**Local** `{sym.name}`\n\n"
            "Local value produced by an initialization or template output in this scope."
        )
    elif sym.kind == "runtime_value":
        text = (
            "**Runtime value** `args: AttrDict[str, ArgType]`\n\n"
            "Command-line arguments passed after the Kedi source path. Values are strings, "
            "a bare flag resolves to `True`, and missing names resolve to `None`."
        )
    elif sym.kind == "module_value":
        exported = any(
            sym.name in export.names or (export.export_all and is_public_export_name(sym.name))
            for export in prog.exports
        )
        text = f"**Module value** `{sym.name}`\n\nTop-level value " + (
            "exported by this module." if exported else "of this module; not exported."
        )
    elif sym.kind == "imported_value":
        imported_value = imported_surface.values.get(sym.name)
        text = _imported_value_markdown(sym.name, imported_value)
        if imported_value is not None and imported_value.module_name:
            text += f"\n\nImported from `{imported_value.module_name}`."
        else:
            text += "\n\nImported from another Kedi module."
    elif sym.kind == "output_decl":
        captured = _tool_capture_at(prog, sym.declaration_span)
        if captured is not None:
            returns = [
                getattr(proc_by_name.get(tool), "return_type_annotation", None) or "Any"
                for tool in captured.tools
            ]
            text = (
                f"**Output** `{sym.name}: {' | '.join(dict.fromkeys(returns))}`\n\n"
                + _capture_markdown(captured.name, captured.tools)
            )
        else:
            text = (
                f"**Output** `{sym.name}`\n\n"
                "Structured output generated by this template call. Available after the call "
                "completes."
            )
    elif sym.kind == "type_field":
        target_field = next(
            (
                field
                for typedef in _all_type_defs(prog)
                for field in typedef.fields
                if field.loc == sym.declaration_span and field.name == sym.name
            ),
            None,
        )
        if target_field is not None:
            text = f"**Field** `{sym.name}: {_type_field_annotation(target_field)}` — type definition member."
        else:
            text = f"**Field** `{sym.name}` — type definition member."
    elif sym.kind == "agent_profile":
        profile_def = _merged_profile_defs(prog, imported_surface).get(sym.name)
        if profile_def is not None:
            text = _profile_signature_markdown(profile_def)
        elif (binding := _python_block_definition(prog, sym.name)) is not None:
            text = _python_agent_tool_markdown(sym.name, binding)
        else:
            text = _missing_agent_profile_hover(sym.name, imported_surface)
    else:
        text = f"**{sym.kind}** `{sym.name}`"
    return lsp.Hover(
        contents=lsp.MarkupContent(kind=lsp.MarkupKind.Markdown, value=text),
        range=range_,
    )


def _imported_value_markdown(name: str, value: ImportedValueInfo | None) -> str:
    if value is None:
        return f"**Imported value** `{name}`"
    if value.type_expr is not None:
        return f"**Imported value** `{name}: {_type_expr_to_str(value.type_expr)}`"
    if value.python_stub is None:
        return f"**Imported value** `{name}`"

    stub = value.python_stub
    if stub.startswith("async def "):
        signature = stub.removeprefix("async def ").removesuffix(": ...")
        return f"**Imported value**\n\n```python\nasync {signature}\n```\n\nPython async function."
    if stub.startswith("def "):
        signature = stub.removeprefix("def ").removesuffix(": ...")
        return f"**Imported value**\n\n```python\n{signature}\n```\n\nPython function."
    if stub.startswith("class "):
        type_name = stub.splitlines()[0].removeprefix("class ").removesuffix(":")
        return f"**Imported value**\n\n```python\nclass {type_name}\n```\n\nPython class."
    return f"**Imported value** `{stub.removesuffix(' = ...')}`\n\nPython value."


def _generic_hover(prog, pos: lsp.Position) -> Optional[lsp.Hover]:
    """Fallback hover when no named symbol is under the cursor.

    Drill into the smallest enclosing AST node so the hover range
    matches the statement / segment the cursor is on — *not* the
    entire enclosing procedure. Multi-line statements that end lines
    with ``\\`` are handled naturally because the parser already
    records their ``loc.end_line`` past the first physical line.
    """
    for qualified, group in getattr(prog, "groups", {}).items():
        if (
            group.kind == "evolve"
            and group.name_loc is not None
            and _position_inside(pos, group.name_loc)
        ):
            return lsp.Hover(
                contents=lsp.MarkupContent(
                    kind=lsp.MarkupKind.Markdown,
                    value=(
                        f"**`> evolve: {group.name}:`** group `{qualified}`\n\n"
                        f"Identity `kedi:group:<module>:{qualified}`. Without a supplied form, "
                        "the body below runs as written."
                    ),
                ),
                range=_span_to_range(group.name_loc),
            )
    target = _smallest_enclosing(prog, pos)
    if target is None or target.loc is None:
        return None
    text = _describe_ast_node(target)
    if text is None:
        return None
    return lsp.Hover(
        contents=lsp.MarkupContent(kind=lsp.MarkupKind.Markdown, value=text),
        range=_span_to_range(target.loc),
    )


def _docstring_hover(
    prog: Program | ProgramWithValidation, pos: lsp.Position
) -> Optional[lsp.Hover]:
    for proc in _all_procedures(prog):
        if proc.docstring_loc is None or not _position_inside(pos, proc.docstring_loc):
            continue
        return lsp.Hover(
            contents=lsp.MarkupContent(
                kind=lsp.MarkupKind.Markdown,
                value=_proc_signature_markdown(proc),
            ),
            range=_span_to_range(proc.docstring_loc),
        )
    for profile in prog.profile_defs.values():
        if profile.docstring_loc is None or not _position_inside(pos, profile.docstring_loc):
            continue
        return lsp.Hover(
            contents=lsp.MarkupContent(
                kind=lsp.MarkupKind.Markdown,
                value=_profile_signature_markdown(profile),
            ),
            range=_span_to_range(profile.docstring_loc),
        )
    return None


def _position_in_comment(source: str, pos: lsp.Position) -> bool:
    tree = _ts_parse(source.encode("utf-8"))

    def visit(node: Node) -> bool:
        if node.type in {"line_comment", "block_comment"}:
            span = Span(
                start_byte=node.start_byte,
                end_byte=node.end_byte,
                start_line=node.start_point[0] + 1,
                start_col=node.start_point[1] + 1,
                end_line=node.end_point[0] + 1,
                end_col=node.end_point[1] + 1,
            )
            return _position_inside(pos, span)
        for child in node.children:
            if child.is_named and visit(child):
                return True
        return False

    return visit(tree.root_node)


def _smallest_enclosing(prog, pos: lsp.Position):
    """Walk the AST and return the deepest node whose ``loc`` contains ``pos``.

    Used by both ``compute_hover`` (fallback) and any future feature that wants "what's
    under the cursor" granularity. Children come from :func:`iter_child_nodes`, whose
    table names each class's child fields, so the walk reads no others.
    """
    best = None

    def visit(node) -> None:
        nonlocal best
        if node is None:
            return
        loc = node.loc
        if loc is None or not _position_inside(pos, loc):
            return
        # Provisionally accept this node, then try its children for a tighter match.
        best = node
        for child in iter_child_nodes(node):
            visit(child)

    ordered_toplevel = prog.ordered_toplevel if hasattr(prog, "ordered_toplevel") else []
    if ordered_toplevel:
        for item in ordered_toplevel:
            visit(item)
    else:
        for proc in prog.procedures if hasattr(prog, "procedures") else []:
            visit(proc)
        toplevel_body = (
            prog.toplevel_body
            if hasattr(prog, "toplevel_body")
            else getattr(prog, "top_level_statements", [])
        )
        for stmt in toplevel_body or []:
            visit(stmt)
    for td in prog.type_defs if hasattr(prog, "type_defs") else []:
        visit(td)
    package = getattr(prog, "package", None)
    if package is not None:
        visit(package)
    toplevel_return = prog.toplevel_return if hasattr(prog, "toplevel_return") else None
    if toplevel_return is not None and not any(
        item is toplevel_return for item in ordered_toplevel
    ):
        visit(toplevel_return)
    if isinstance(prog, ProgramWithValidation):
        for s in prog.tests or []:
            visit(s)
        for s in prog.evals or []:
            visit(s)
    return best


def _tool_capture_at(prog: Any, span: Any) -> OutputSegment | None:
    """The `@` capture declared at ``span``, if the output there is one."""
    from kedi.lsp.features.media import _scopes
    from kedi.lsp.features.scope import _iter_control_statements, _segments_of

    for statements, _ in _scopes(prog):
        for stmt in _iter_control_statements(statements):
            for segment in _segments_of(stmt):
                if (
                    isinstance(segment, OutputSegment)
                    and segment.tools
                    and segment.loc is not None
                    and span is not None
                    and segment.loc.start_byte <= span.start_byte <= segment.loc.end_byte
                ):
                    return segment
    return None


def _capture_markdown(name: str, tools: Sequence[str]) -> str:
    """#172: what an `@` capture holds, in both modes."""
    sources = " | ".join(f"@{tool}" for tool in tools)
    procs = " or ".join(f"`{tool}`" for tool in tools)
    return (
        f"`[{name} {sources}]`\n\n"
        f"Holds the result of {procs}, not text the model writes.\n\n"
        f"- **Direct mode:** the model chooses the arguments; Kedi calls {procs} after the "
        "answer; the result is not shown to the model.\n"
        f"- **Agent mode:** the result of the agent's last call of {procs} in this call.\n\n"
        "Needs `> use:` for the procedure in this scope."
    )


def _describe_type_field(node: Any) -> str | None:
    ann = node.type_annotation or "str"
    default = f" = `{node.default_expr}`" if node.default_expr is not None else ""
    return f"**Type field** `{node.name}: {ann}{default}` — member of a Kedi type."


def _describe_package_metadata(node: Any) -> str | None:
    lines = [f"**Kedi package** `{node.name}`"]
    if node.version is not None:
        lines.append(f"Version: `{node.version}`")
    if node.source is not None:
        lines.append(f"Source: `{node.source}`; `main.kedi` is the package root module.")
    if node.python_requirement is not None:
        lines.append(f"Python: `{node.python_requirement}`")
    if node.python_dependencies:
        lines.append("Python dependencies: `" + "`, `".join(node.python_dependencies) + "`")
    if node.kedi_dependencies:
        lines.append("Kedi dependencies: `" + "`, `".join(node.kedi_dependencies) + "`")
    return "\n\n".join(lines)


def _describe_template_block(node: Any) -> str | None:
    line_count = len(node.lines)
    return (
        f"**Template block** · {line_count} lines · one model call\n\n"
        "Lines are joined into a single prompt. Fields from this block become available "
        "after the call completes."
    )


def _describe_template_line(node: Any) -> str | None:
    return "**Template line**\n\nPart of the surrounding template block's single model call."


def _describe_raw_invoke_stmt(node: Any) -> str | None:
    if node.tools:
        return f"**Raw model invoke** {_capture_markdown(node.name, node.tools)}"
    if node.type_annotation in (None, "str"):
        return (
            f"**Raw model invoke** `{node.name}: str`\n\n"
            "Raw model response from the active adapter. No structured output schema is used."
        )
    return (
        f"**Raw model invoke** `{node.name}: {node.type_annotation}`\n\n"
        "The prompt is sent unchanged; the active adapter returns this type through "
        "native structured output."
    )


def _describe_variable_init_stmt(node: Any) -> str | None:
    ann = node.type_annotation or "str"
    return f"`{node.name}: {ann}`\n\nVariable initialized in the current scope."


def _describe_variable_init_block_stmt(node: Any) -> str | None:
    ann = node.type_annotation or "str"
    return (
        f"`{node.name}: {ann}`\n\n"
        "The Python block result initializes this variable in the current scope."
    )


def _describe_assignment_stmt(node: Any) -> str | None:
    return (
        f"**Assignment** `{node.name}`\n\n"
        "Updates the nearest visible Kedi binding while preserving its declared type."
    )


def _describe_assignment_block_stmt(node: Any) -> str | None:
    return (
        f"**Python assignment** `{node.name}`\n\n"
        "The Python block result updates the nearest visible Kedi binding."
    )


def _describe_return_stmt(node: Any) -> str | None:
    return "**Return**\n\nEnds this procedure or regular program invocation immediately."


def _describe_show_stmt(node: Any) -> str | None:
    return (
        "**Display** `> show:`\n\nDisplays a value once and continues execution without returning."
    )


def _describe_return_block_stmt(node: Any) -> str | None:
    return (
        "**Python return**\n\n"
        "The Python value becomes the procedure or program result without string rendering."
    )


def _describe_task_group_stmt(node: Any) -> str | None:
    return (
        "**Task group** `> task_group:`\n\n"
        "Processes ready subagent results in isolated lexical scopes and joins all work. "
        "A process cannot return from the enclosing procedure."
    )


def _describe_if_stmt(node: Any) -> str | None:
    if node.condition_segments is not None:
        return (
            "**Model-classified condition** `> if: claim`\n\n"
            "Renders the claim through Kedi template substitutions and continues only when "
            "the active adapter establishes it as true. Python values must use "
            "``<`expression`>``; bare backticks are reserved for deterministic conditions."
        )
    return (
        "**Conditional branch** ``> if: `condition`:``\n\n"
        "Evaluates the embedded Python expression once. It must return an exact `bool`; "
        "only the selected Kedi body executes."
    )


def _describe_loop_stmt(node: Any) -> str | None:
    continuation = (
        " Its attached map stage continues each iteration in that iteration's isolated scope."
        if node.map_body is not None
        else ""
    )
    return (
        f"**Iterable loop** `{node.binder}`\n\n"
        "Evaluates the embedded Python expression once and requires an `Iterable`. "
        "Each iteration has an isolated child scope."
        f"{continuation}"
    )


def _describe_conditional_loop_stmt(node: Any) -> str | None:
    if node.condition_segments is not None:
        return (
            "**Model-classified loop** `> loop: claim`\n\n"
            "Re-renders and classifies the claim before every iteration. The loop stops when "
            "the claim cannot be established as true. Python values must use "
            "``<`expression`>``; bare backticks are reserved for deterministic loops."
        )
    return (
        "**Conditional loop** ``> loop: `condition`:``\n\n"
        "Re-evaluates the exact-`bool` Python condition before every iteration."
    )


def _describe_backtick_line_stmt(node: Any) -> str | None:
    return "**Inline Python statement** `` `…` `` — side-effecting Python line."


def _describe_python_block(node: Any) -> str | None:
    return "**Python block** — top-level ```python``` runs once as the module prelude."


def _describe_auto_spec(node: Any) -> str | None:
    return "**`> auto:`** — AI-generated procedure prompt; body is the spec."


def _describe_optimize_span(node: Any) -> str | None:
    return f"**`> optimize: {node.name}:`** — GEPA / DSPy optimisation target."


def _describe_profile_output_entry(node: Any) -> str | None:
    return (
        f"**Subagent output** `> output: {node.type_annotation}`\n\n"
        "Default structured result type used when `delegate_task` omits `final_schema`. "
        "An explicit delegation schema takes precedence."
    )


def _describe_profile_max_agents_entry(node: Any) -> str | None:
    return (
        f"**Subagent budget** `> max_agents: {node.value}`\n\n"
        "Maximum descendant subagent invocations that this profile invocation may start."
    )


def _describe_profile_workflow_entry(node: Any) -> str | None:
    if node.mode == "dynamic":
        return (
            "**Dynamic subagent workflow** `> workflow: dynamic`\n\n"
            "Exposes one `run_workflow(code: str)` tool. Workflow code may call the "
            "profile's direct subagents concurrently and returns its final expression."
        )
    if node.mode == "blocking":
        return (
            "**Blocking subagent workflow** `> workflow: blocking`\n\n"
            "Exposes only a synchronous `delegate_task`: no `background` argument, "
            "continuation, wait, cancel, status or live-input tools, and children get "
            "no channel back to this profile."
        )
    selection = (
        ""
        if node.tools is None
        else "\n\nControl tools offered besides `delegate_task`: "
        + ", ".join(f"`{name}`" for name in node.tools)
        + "."
    )
    return (
        "**Delegated subagent workflow** `> workflow: delegate`\n\n"
        "Exposes the standard delegation and subagent lifecycle tools. This is the "
        "default when `> workflow:` is omitted." + selection
    )


def _describe_profile_defer_entry(node: Any) -> str | None:
    return (
        "**`> defer:`**\n\nDefaults to `false`: tools and guidance are available when "
        "the capability is used. `true` requires native on-demand loading before its "
        "tools can execute. A Python expression must return a boolean."
    )


def _describe_text_segment(node: Any) -> str | None:
    text = (node.text or "").strip()
    preview = text[:40] + ("…" if len(text) > 40 else "")
    return f"**Text segment** — literal text in the prompt: `{preview}`."


def _describe_input_segment(node: Any) -> str | None:
    return f"**Input segment** `<{node.name}>` — substituted from a parameter or local."


def _describe_output_segment(node: Any) -> str | None:
    if node.tools:
        return _capture_markdown(node.name, node.tools)
    ann = node.type_annotation or "str"
    return (
        f"`{node.name}: {ann}`\n\n"
        "Structured field generated by the containing model call. Available after the call completes."
    )


def _describe_call_segment(node: Any) -> str | None:
    return f"**Call segment** `<{node.name}(...)>` — invokes another procedure inline."


def _describe_python_expr_segment(node: Any) -> str | None:
    return (
        "**Inline Python expression**\n\n"
        "Evaluated in the current Kedi environment and inserted into the surrounding expression or prompt."
    )


def _describe_eval_suite(node: Any) -> str | None:
    return f"**`@eval: {node.procedure_name}:`** — evaluation block."


def _describe_test_suite(node: Any) -> str | None:
    return f"**`@test: {node.procedure_name}:`** — test block."


def _describe_test_case(node: Any) -> str | None:
    return f"**Test case** `{node.name}` — assertion body evaluated by its test suite."


def _describe_eval_dataset(node: Any) -> str | None:
    return f"**Dataset** `> data: {node.name}` — input rows for evaluation."


def _describe_eval_metric(node: Any) -> str | None:
    return f"**Metric** `> metric: {node.name}` — scoring function for `@eval:`."


# Each node type's hover description; a subclass without its own uses its nearest base's.
_DESCRIBERS: dict[type, Callable[[Any], str | None]] = {
    ProcedureDef: _proc_signature_markdown,
    TypeDef: _type_signature_markdown,
    TypeField: _describe_type_field,
    PackageMetadata: _describe_package_metadata,
    TemplateBlock: _describe_template_block,
    TemplateLine: _describe_template_line,
    RawInvokeStmt: _describe_raw_invoke_stmt,
    VariableInitStmt: _describe_variable_init_stmt,
    VariableInitBlockStmt: _describe_variable_init_block_stmt,
    AssignmentStmt: _describe_assignment_stmt,
    AssignmentBlockStmt: _describe_assignment_block_stmt,
    ReturnStmt: _describe_return_stmt,
    ShowStmt: _describe_show_stmt,
    ReturnBlockStmt: _describe_return_block_stmt,
    TaskGroupStmt: _describe_task_group_stmt,
    IfStmt: _describe_if_stmt,
    LoopStmt: _describe_loop_stmt,
    ConditionalLoopStmt: _describe_conditional_loop_stmt,
    BacktickLineStmt: _describe_backtick_line_stmt,
    PythonBlock: _describe_python_block,
    AutoSpec: _describe_auto_spec,
    OptimizeSpan: _describe_optimize_span,
    ModelDirectiveStmt: _model_directive_markdown,
    FallbackDirectiveStmt: _fallback_directive_markdown,
    ProfileFallbackEntry: _fallback_directive_markdown,
    AgentDirectiveStmt: _agent_directive_markdown,
    AgentConnectionField: _agent_connection_field_markdown,
    AdapterDirectiveStmt: _adapter_directive_markdown,
    EffortDirectiveStmt: _effort_directive_markdown,
    RetriesDirectiveStmt: _retries_directive_markdown,
    ApprovalDirectiveStmt: _approval_directive_markdown,
    HooksDirectiveStmt: _hooks_directive_markdown,
    JudgeDefStmt: _judge_markdown,
    GuardsDirectiveStmt: _guards_markdown,
    ProfileGuardsEntry: _guards_markdown,
    HistoryDirectiveStmt: _history_directive_markdown,
    SkillsDirectiveStmt: _skills_directive_markdown,
    CodeModeDirectiveStmt: _codemode_directive_markdown,
    RequiresDirectiveStmt: _requires_directive_markdown,
    ProfileRequiresEntry: _requires_directive_markdown,
    ToolDeclaration: _tool_declaration_markdown,
    SystemDirectiveStmt: _system_directive_markdown,
    McpDirectiveStmt: _mcp_directive_markdown,
    McpField: _mcp_field_markdown,
    SettingsDirectiveStmt: _settings_directive_markdown,
    SettingsField: _settings_field_markdown,
    ArtifactsDirectiveStmt: _artifacts_directive_markdown,
    ArtifactsField: _artifacts_field_markdown,
    ProfileAgentEntry: _profile_agent_entry_markdown,
    ProfileAdapterEntry: _profile_adapter_entry_markdown,
    ProfileModelEntry: _profile_model_entry_markdown,
    ProfileEffortEntry: _profile_effort_entry_markdown,
    ProfileRetriesEntry: _profile_retries_entry_markdown,
    ProfileApprovalEntry: _profile_approval_entry_markdown,
    ProfileHooksEntry: _profile_hooks_entry_markdown,
    ProfileHistoryEntry: _profile_history_entry_markdown,
    ProfileSkillsEntry: _profile_skills_entry_markdown,
    ProfileCodeModeEntry: _profile_codemode_entry_markdown,
    ProfileSystemEntry: _profile_system_entry_markdown,
    ProfileMcpEntry: _profile_mcp_entry_markdown,
    ProfileSettingsEntry: _profile_settings_entry_markdown,
    ProfileArtifactsEntry: _profile_artifacts_entry_markdown,
    ProfileOutputEntry: _describe_profile_output_entry,
    ProfileMaxAgentsEntry: _describe_profile_max_agents_entry,
    ProfileWorkflowEntry: _describe_profile_workflow_entry,
    UseDirectiveStmt: _use_directive_markdown,
    ProfileDefStmt: _profile_signature_markdown,
    ProfileDeferEntry: _describe_profile_defer_entry,
    TextSegment: _describe_text_segment,
    InputSegment: _describe_input_segment,
    OutputSegment: _describe_output_segment,
    CallSegment: _describe_call_segment,
    PythonExprSegment: _describe_python_expr_segment,
    EvalSuite: _describe_eval_suite,
    TestSuite: _describe_test_suite,
    TestCase: _describe_test_case,
    EvalDataset: _describe_eval_dataset,
    EvalMetric: _describe_eval_metric,
}


def _describe_ast_node(node) -> Optional[str]:
    """Per-node hover description used by :func:`_generic_hover`."""
    for cls in type(node).__mro__:
        describe = _DESCRIBERS.get(cls)
        if describe is not None:
            return describe(node)
    return None


def _missing_agent_profile_hover(name: str, imported_surface: ImportedSurface) -> str:
    module_info = imported_surface.modules.get(name)
    if module_info is not None:
        from kedi.lsp.module_surface import load_imported_surface

        exported = sorted(load_imported_surface(module_info.path, set(), name).profiles.keys())
        if exported:
            options = ", ".join(f"`> use: {profile}`" for profile in exported)
            return (
                f"**Agent profile** `{name}` — not found. "
                f"`{name}` is an imported **module**, not a profile name. "
                f"Exported profiles from that module: {options}."
            )
        return (
            f"**Agent profile** `{name}` — not found. "
            f"`{name}` is an imported module with no exported agent profiles."
        )
    return (
        f"`> use: {name}` — no procedure, profile, capability or Python function named "
        f"`{name}` is defined in this module, its Python blocks, or its imports."
    )
