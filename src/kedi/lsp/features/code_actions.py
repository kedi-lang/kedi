"""Quick fixes for the diagnostics that carry one."""

from __future__ import annotations

from collections.abc import Sequence

from lsprotocol import types as lsp


def compute_code_actions(
    source: str, uri: str, diagnostics: Sequence[lsp.Diagnostic]
) -> list[lsp.CodeAction]:
    """The quick fixes for ``diagnostics``, the ones the editor sends for a range."""

    lines = source.split("\n")
    newline = "\r\n" if "\r\n" in source else "\n"
    actions: list[lsp.CodeAction] = []
    for diagnostic in diagnostics:
        edit = _fix(diagnostic, lines, newline)
        if edit is not None:
            title, text_edit = edit
            actions.append(
                lsp.CodeAction(
                    title=title,
                    kind=lsp.CodeActionKind.QuickFix,
                    diagnostics=[diagnostic],
                    is_preferred=True,
                    edit=lsp.WorkspaceEdit(changes={uri: [text_edit]}),
                )
            )
    return actions


def _fix(
    diagnostic: lsp.Diagnostic, lines: list[str], newline: str
) -> tuple[str, lsp.TextEdit] | None:
    if diagnostic.code == "K-CAPTURE-SPACE":
        # `[x @ proc]`: the diagnostic covers `@` and the space after it.
        return "Attach the procedure to @", lsp.TextEdit(range=diagnostic.range, new_text="@")
    data = diagnostic.data if isinstance(diagnostic.data, dict) else {}
    if diagnostic.code == "K-CAPTURE-TOOL" and isinstance(data.get("use"), str):
        line = data.get("line")
        if not isinstance(line, int) or not 0 <= line < len(lines):
            return None
        # `> use:` goes right above the statement, at its indentation.
        indent = lines[line][: len(lines[line]) - len(lines[line].lstrip(" \t"))]
        start = lsp.Position(line=line, character=0)
        name = data["use"]
        return f"Add > use: {name}", lsp.TextEdit(
            range=lsp.Range(start=start, end=start), new_text=f"{indent}> use: {name}{newline}"
        )
    return None
