"""CST → AST for judges and guards (#239)."""

from __future__ import annotations

import keyword
import math
from collections.abc import Iterator
from dataclasses import fields
from typing import TYPE_CHECKING, Any, Optional

from tree_sitter import Node

from kedi.lang.ast import (
    GuardField,
    GuardsDirectiveStmt,
    JudgeDefStmt,
    JudgeLevel,
    ProcedureDef,
    Program,
    Span,
    Stmt,
    TypeExpr,
    TypeRef,
    iter_profile_bodies,
)
from kedi.lang.parser.cst_helpers import _field, _identifier_name, _named_children, _src_text
from kedi.lang.parser.diagnostics import KediDiagnostic

if TYPE_CHECKING:
    from kedi.lang.parser.cst_to_ast import _Walker

# The boundaries a guard can hold in this release: a prompt before the model reads it, and a
# tool call's arguments before approval and execution.
GUARD_EVENTS = ("user_prompt_submit", "pre_tool_use")
# A subject is the judge's first argument; a parameter cannot take its name.
SUBJECT_PARAMETER = "subject"
# What `kedi_decisions.Rubric` accepts.
RUBRIC_LEVELS = (2, 10)

_JUDGE_DIRECTIVES = {
    "adapter_directive": "adapter",
    "model_directive": "model",
    "effort_directive": "effort",
    "settings_directive": "settings",
}


def walk_params(
    self: _Walker, param_list: Node | None, owner: str
) -> tuple[
    list[str], dict[str, Optional[str]], dict[str, Optional[TypeExpr]], dict[str, str], bool
]:
    """A parameter list's names, annotations, structured types and backtick defaults.

    The last value says whether any parameter is typed. ``owner`` names the procedure or judge
    in diagnostics.
    """

    params: list[str] = []
    annotations: dict[str, Optional[str]] = {}
    type_exprs: dict[str, Optional[TypeExpr]] = {}
    defaults: dict[str, str] = {}
    seen_default = False
    any_typed = False
    if param_list is None:
        return params, annotations, type_exprs, defaults, any_typed
    for param in _named_children(param_list):
        if param.type != "param":
            continue
        name_node = _field(param, "name")
        assert name_node is not None
        name = _identifier_name(self.source, name_node)
        if keyword.iskeyword(name):
            self._error(name_node, f"parameter {name!r} is a Python keyword", code="K-PARAM-NAME")
        if name in annotations:
            self._error(param, f"duplicate parameter {name!r} in {owner}", code="K-PARAM-DUP")
        params.append(name)
        type_node = _field(param, "type")
        if type_node is not None:
            annotations[name] = self._type_expr_to_str(type_node)
            type_exprs[name] = self._walk_type_expr(type_node)
            any_typed = True
        else:
            annotations[name] = None
            type_exprs[name] = None
        default_node = _field(param, "default")
        if default_node is not None:
            seen_default = True
            defaults[name] = self._walk_inline_python_expr(default_node)
        elif seen_default:
            self._error(
                param,
                "required parameter cannot follow a defaulted parameter",
                code="K-PARAM-ORDER",
            )
    return params, annotations, type_exprs, defaults, any_typed


def walk_judge_directive(self: _Walker, node: Node) -> JudgeDefStmt:
    name_node = _field(node, "name")
    assert name_node is not None
    name = _identifier_name(self.source, name_node)
    if keyword.iskeyword(name):
        self._error(name_node, f"judge name {name!r} is a Python keyword", code="K-JUDGE-NAME")
    params, annotations, type_exprs, defaults, _ = walk_params(
        self, _field(node, "params"), f"judge {name!r}"
    )
    if SUBJECT_PARAMETER in params:
        self._error(
            node,
            f"judge {name!r} cannot take a parameter named 'subject': the subject is its first "
            "argument",
            code="K-JUDGE-PARAM",
        )
    judge = JudgeDefStmt(
        name=name,
        params=params,
        param_type_annotations=annotations,
        param_type_exprs=type_exprs,
        param_defaults=defaults,
        name_loc=self._span(name_node),
        loc=self._span(node),
    )
    seen: set[str] = set()
    body = _field(node, "body")
    assert body is not None
    for child in _named_children(body):
        member = _JUDGE_DIRECTIVES.get(child.type) or child.type.removesuffix("_directive")
        if child.type in ("line_comment", "block_comment"):
            continue
        if member in seen:
            self._error(
                child, f"judge {name!r} can define only one '> {member}:'", code="K-JUDGE-DUP"
            )
            continue
        seen.add(member)
        if child.type in _JUDGE_DIRECTIVES:
            directive: Stmt = getattr(self, f"_walk_{child.type}")(child)
            judge.directives.append(directive)
        elif child.type == "question_directive":
            judge.question = self._walk_system_directive(child).template_lines
            judge.question_loc = self._span(child)
        elif child.type == "verdict_directive":
            _walk_verdict(self, judge, child)
        else:
            _walk_threshold(self, judge, child)
    if not judge.question:
        self._error(node, f"judge {name!r} needs a '> question:'", code="K-JUDGE-QUESTION")
    if judge.verdict_loc is None:
        self._error(node, f"judge {name!r} needs a '> verdict:'", code="K-JUDGE-VERDICT")
    _check_threshold(self, judge, node)
    return judge


def _walk_verdict(self: _Walker, judge: JudgeDefStmt, node: Node) -> None:
    judge.verdict_loc = self._span(node)
    type_node = _field(node, "type")
    if type_node is not None:
        judge.verdict_type_expr = self._walk_type_expr(type_node)
        judge.verdict_type_annotation = self._type_expr_to_str(type_node)
        if isinstance(judge.verdict_type_expr, TypeRef) and judge.verdict_type_expr.name not in (
            "bool",
            "Probability",
        ):
            self._error(
                type_node,
                f"a verdict is bool, Probability, a Rubric block or a backtick type, not "
                f"{judge.verdict_type_annotation!r}",
                code="K-JUDGE-VERDICT",
            )
        return
    scale_node = _field(node, "scale")
    assert scale_node is not None
    judge.verdict_scale = _identifier_name(self.source, scale_node)
    judge.verdict_scale_loc = self._span(scale_node)
    if judge.verdict_scale != "Rubric":
        self._error(
            scale_node,
            f"only a Rubric verdict takes levels, not {judge.verdict_scale!r}",
            code="K-JUDGE-VERDICT",
        )
    levels = _field(node, "body")
    assert levels is not None
    for child in _named_children(levels):
        if child.type != "verdict_level":
            continue
        name_node = _field(child, "name")
        assert name_node is not None
        level_name = _src_text(self.source, name_node).strip()
        if any(level.name == level_name for level in judge.levels):
            self._error(name_node, f"duplicate rubric level {level_name!r}", code="K-JUDGE-LEVEL")
            continue
        description = _field(child, "description")
        judge.levels.append(
            JudgeLevel(
                name=level_name,
                description=(
                    None if description is None else self._system_line_from_expr(description)
                ),
                loc=self._span(child),
            )
        )
    low, high = RUBRIC_LEVELS
    if not low <= len(judge.levels) <= high:
        self._error(
            node,
            f"a rubric needs {low}-{high} levels, found {len(judge.levels)}",
            code="K-JUDGE-LEVEL",
        )


def _walk_threshold(self: _Walker, judge: JudgeDefStmt, node: Node) -> None:
    judge.threshold_loc = self._span(node)
    value = _field(node, "value")
    assert value is not None
    if value.type == "inline_python_expr":
        judge.threshold_code = self._walk_inline_python_expr(value)
    else:
        judge.threshold_plain = _src_text(self.source, value).strip()


def _check_threshold(self: _Walker, judge: JudgeDefStmt, node: Node) -> None:
    """What the source alone shows about the threshold; computed values are checked when the
    judge runs."""

    plain = judge.threshold_plain
    verdict = judge.verdict_type_expr
    if isinstance(verdict, TypeRef) and verdict.name == "bool":
        if judge.threshold_loc is not None:
            self._error(
                node,
                f"judge {judge.name!r} has a bool verdict, which passes when true: it takes no "
                "threshold",
                code="K-JUDGE-THRESHOLD",
            )
        return
    if plain is None:
        return
    if judge.verdict_scale is not None:
        names = [level.name for level in judge.levels]
        if plain not in names:
            self._error(
                node,
                f"threshold {plain!r} is not a level of judge {judge.name!r}'s rubric",
                code="K-JUDGE-THRESHOLD",
            )
        elif plain == names[0]:
            self._error(
                node,
                f"threshold {plain!r} is the rubric's lowest level, so every verdict passes; "
                "levels go from worst to best",
                code="K-JUDGE-THRESHOLD",
            )
        return
    try:
        number = float(plain)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        self._error(node, f"threshold {plain!r} is not a number", code="K-JUDGE-THRESHOLD")
    elif isinstance(verdict, TypeRef) and verdict.name == "Probability" and not 0 <= number <= 1:
        self._error(
            node,
            f"a Probability threshold is between 0 and 1, not {plain}",
            code="K-JUDGE-THRESHOLD",
        )


def walk_guards_directive(self: _Walker, node: Node) -> GuardsDirectiveStmt:
    body = _field(node, "body")
    assert body is not None
    fields: list[GuardField] = []
    for child in _named_children(body):
        if child.type != "guards_field":
            continue
        event_node = _field(child, "name")
        judge_node = _field(child, "value")
        assert event_node is not None and judge_node is not None
        event = _identifier_name(self.source, event_node)
        if event not in GUARD_EVENTS:
            self._error(
                event_node,
                f"a guard holds {' or '.join(GUARD_EVENTS)}, not {event!r}",
                code="K-GUARDS-EVENT",
            )
            continue
        fields.append(
            GuardField(
                event=event,
                judge=_identifier_name(self.source, judge_node),
                loc=self._span(child),
                judge_loc=self._span(judge_node),
            )
        )
    return GuardsDirectiveStmt(fields=fields, loc=self._span(node))


def check_guards(self: _Walker, prog: Program) -> None:
    """What a guard's judge must be, as far as this module shows: a judge (one it defines, or
    one an import may provide), taking nothing but the subject, that passes or fails alone."""

    judges = {stmt.name: stmt for stmt in prog.toplevel_body if isinstance(stmt, JudgeDefStmt)}
    others = {proc.name: "procedure" for proc in prog.procedures}
    others.update({name: profile.kind for name, profile in prog.profile_defs.items()})
    imported = {name for module in prog.imports for name in module.names}
    whole_module = any(not module.names for module in prog.imports)
    for field in _guard_fields(prog):
        judge = judges.get(field.judge)
        loc = field.judge_loc or field.loc
        assert loc is not None
        if judge is None:
            if field.judge in others:
                _span_error(
                    self,
                    loc,
                    f"{field.event} guard: {field.judge!r} is a {others[field.judge]}, not a judge",
                    "K-GUARDS-JUDGE",
                )
            elif field.judge not in imported and not whole_module:
                _span_error(
                    self,
                    loc,
                    f"{field.event} guard: no judge named {field.judge!r}",
                    "K-GUARDS-JUDGE",
                )
            continue
        if any(name not in judge.param_defaults for name in judge.params):
            _span_error(
                self,
                loc,
                f"{field.event} guard: judge {field.judge!r} takes arguments a guard cannot give; "
                "give each of its parameters a default",
                "K-GUARDS-ARGS",
            )
        verdict = judge.verdict_type_expr
        if (
            judge.threshold_plain is None
            and judge.threshold_code is None
            and (judge.verdict_scale is not None or isinstance(verdict, TypeRef))
            and not (isinstance(verdict, TypeRef) and verdict.name == "bool")
        ):
            _span_error(
                self,
                loc,
                f"{field.event} guard: judge {field.judge!r} needs a > threshold: to pass or fail",
                "K-GUARDS-THRESHOLD",
            )


def _guard_fields(prog: Program) -> Iterator[GuardField]:
    for profile in prog.profile_defs.values():
        for body in iter_profile_bodies(profile):
            for entry in body.guards_members:
                yield from entry.fields
    pending: list[Any] = [*prog.toplevel_body, *prog.procedures]
    while pending:
        node = pending.pop()
        if isinstance(node, GuardsDirectiveStmt):
            yield from node.fields
            continue
        for item in fields(node):
            value = getattr(node, item.name)
            if isinstance(value, (Stmt, ProcedureDef)):
                pending.append(value)
            elif isinstance(value, list):
                pending.extend(child for child in value if isinstance(child, (Stmt, ProcedureDef)))


def _span_error(self: _Walker, span: Span, message: str, code: str) -> None:
    self.diagnostics.append(KediDiagnostic(severity="error", message=message, span=span, code=code))
