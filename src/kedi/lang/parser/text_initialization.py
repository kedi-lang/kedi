"""A typed initialization from text whose annotation no text satisfies (#340).

The right-hand side of ``[x: T] = ...`` is text unless it is one backtick expression, and text is
never parsed into another type. An annotation that can never accept a string makes such a line
an error before the program runs: the compiler and the form gate reject it, and the editor
reports it without losing the rest of the file. An annotation that may accept a string
depending on the value (``str``, ``Literal``, a union with ``str``, ``Any``, a backtick type) is
checked when the line runs.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from typing import Any

from ..ast import (
    ConditionalLoopStmt,
    GroupStmt,
    IfStmt,
    LoopStmt,
    ProcDefStmt,
    ProcedureDef,
    Program,
    PythonExprNativeSegment,
    Span,
    TaskGroupStmt,
    TextSegment,
    TypeApply,
    TypeDefStmt,
    TypeExpr,
    TypeRef,
    TypeUnion,
    VariableInitStmt,
)
from .diagnostics import KediDiagnostic, KediParseError

_NEVER_TEXT = frozenset({"int", "float", "bool", "bytes", "None", "list", "dict", "set"})
_CONTAINERS = frozenset({"list", "dict", "set"})


def never_text(expr: TypeExpr | None, declared: Collection[str]) -> bool:
    """Whether no text validates as ``expr``; ``declared`` names the program's ``~`` types."""

    if isinstance(expr, TypeRef):
        return expr.name in _NEVER_TEXT or expr.name in declared
    if isinstance(expr, TypeApply):
        if expr.name in _CONTAINERS:
            return True
        if expr.name in ("Optional", "Union"):
            return bool(expr.args) and all(never_text(arg, declared) for arg in expr.args)
        if expr.name == "Annotated":
            return bool(expr.args) and never_text(expr.args[0], declared)
        return False
    if isinstance(expr, TypeUnion):
        return never_text(expr.left, declared) and never_text(expr.right, declared)
    return False


# How a program makes a media value: `> import: media` loads it, as text never becomes media.
_MEDIA_EXAMPLES = {
    "Image": 'image("photo.png")',
    "Audio": 'audio("clip.wav")',
    "Video": 'video("clip.mp4")',
    "Document": 'document("notes.pdf")',
}


def text_initialization_message(annotation: object) -> str:
    media = _MEDIA_EXAMPLES.get(str(annotation).strip())
    example = f"[x: {annotation}] = `{media}`" if media else "[x: int] = `count`"
    return (
        f"The right-hand side is text, which does not match the annotation {annotation}; "
        f"keep a value with single-backtick Python, for example {example}"
    )


def text_initialization_errors(program: Program) -> list[KediDiagnostic]:
    """An error for each typed initialization from text that no text can satisfy."""

    initializations: list[VariableInitStmt] = []
    declared = {typedef.name for typedef in program.type_defs}

    def visit(statements: Iterable[Any]) -> None:
        for statement in statements:
            if isinstance(statement, VariableInitStmt):
                initializations.append(statement)
            elif isinstance(statement, TypeDefStmt) and statement.typedef is not None:
                declared.add(statement.typedef.name)  # a procedure-local `~` type
            elif isinstance(statement, ProcedureDef):
                visit(statement.body)
            elif isinstance(statement, ProcDefStmt) and statement.proc is not None:
                visit(statement.proc.body)
            elif isinstance(statement, GroupStmt):
                visit(statement.body)
            elif isinstance(statement, IfStmt):
                visit([*statement.body, *(statement.else_body or [])])
            elif isinstance(statement, LoopStmt):
                visit([*statement.body, *(statement.map_body or [])])
            elif isinstance(statement, ConditionalLoopStmt):
                visit(statement.body)
            elif isinstance(statement, TaskGroupStmt):
                visit(child for arm in statement.arms for child in arm.body or [])

    visit(program.ordered_toplevel or [*program.procedures, *program.toplevel_body])
    texts = _text_only_names(program, initializations)
    errors = [
        KediDiagnostic(
            severity="error",
            message=text_initialization_message(statement.type_annotation),
            span=statement.loc or program.loc or Span(0, 0, 1, 1, 1, 1),
            code="K-TEXT-INIT",
        )
        for statement in initializations
        if not _native(statement.expr) and never_text(statement.type_expr, declared)
    ]
    for statement in initializations:
        copied = _copied_name(statement.expr) if statement.type_expr is not None else None
        if copied in texts and never_text(statement.type_expr, declared):
            errors.append(
                KediDiagnostic(
                    severity="error",
                    message=(
                        f"`{copied}` is text (bound by [{copied}] = ... without a type), which "
                        f"does not match the annotation {statement.type_annotation}; give it the "
                        f"type where it is bound, for example [{copied}: int] = `3`"
                    ),
                    span=statement.loc or program.loc or Span(0, 0, 1, 1, 1, 1),
                    code="K-TEXT-INIT",
                )
            )
    return errors


def _copied_name(segments: list[Any]) -> str | None:
    """The name a native right-hand side copies (``[n: int] = `count```), if it is a bare name."""

    if not _native(segments):
        return None
    [segment] = [s for s in segments if isinstance(s, PythonExprNativeSegment)]
    return segment.code.strip() if segment.code.strip().isidentifier() else None


def _text_only_names(program: Program, initializations: list[VariableInitStmt]) -> set[str]:
    """Names whose one binding in the whole source is an untyped text initialization
    (``[count] = 3``): such a name always holds text. Any other binding of the name (a capture,
    a loop or task binder, a parameter, a Python assignment or import) leaves it out."""

    source = program.source_text
    if source is None:
        return set()
    names: set[str] = set()
    for statement in initializations:
        name = statement.name
        if statement.type_expr is not None or _native(statement.expr):
            continue
        word = re.escape(name)
        bracket_binders = len(re.findall(rf"\[\s*{word}\s*[\]:@]", source))
        python_binders = re.search(
            rf"(?<![\w.]){word}\s*(?::[^=\n]*)?(?:=(?!=)|:=)"
            rf"|\b(?:for|as|def|class|import|global|nonlocal)\s+(?:[\w.]+\s*,\s*)*{word}\b"
            rf"|[(,]\s*{word}\s*[:,)=]",
            source,
        )
        if bracket_binders == 1 and python_binders is None:
            names.add(name)
    return names


def reject_text_initializations(program: Program) -> None:
    errors = text_initialization_errors(program)
    if errors:
        raise KediParseError(errors)


def _native(segments: list[Any]) -> bool:
    """Whether the right-hand side is one backtick expression, which keeps its native value."""

    meaningful = [
        segment
        for segment in segments
        if not (
            isinstance(segment, TextSegment)
            and not segment.escaped_whitespace
            and not segment.text.strip()
        )
    ]
    return len(meaningful) == 1 and isinstance(meaningful[0], PythonExprNativeSegment)
