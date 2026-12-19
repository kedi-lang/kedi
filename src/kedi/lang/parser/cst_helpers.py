from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Optional

from tree_sitter import Node

from kedi.lang.ast import Span
from kedi.lang.parser.delimiters import (
    delimiter_message,
    failed_delimiter,
    failed_delimiter_message,
    first_unpaired_delimiter,
    unpaired_delimiter,
)
from kedi.lang.parser.diagnostics import KediDiagnostic
from kedi.lang.parser.escapes import dedent_block
from kedi.source_loading import CompositeSourceMap

if TYPE_CHECKING:
    from kedi.lang.parser.cst_to_ast import _Walker


def _span(
    node: Node,
    source_path: Optional[str] = None,
    source_map: CompositeSourceMap | None = None,
) -> Span:
    """Build a :class:`Span` from a tree-sitter node."""
    start_line = node.start_point[0] + 1
    end_line = node.end_point[0] + 1
    start_resolved = source_map.resolve_line(start_line) if source_map is not None else None
    end_resolved = source_map.resolve_line(end_line) if source_map is not None else None
    start_byte = node.start_byte
    end_byte = node.end_byte
    mapped_end_line = end_resolved.source_line if end_resolved else end_line
    if source_map is not None and start_resolved is not None:
        local_end_line = start_resolved.source_line + end_line - start_line
        local_start_byte = source_map.get_byte_offset(
            start_resolved.source_path,
            start_resolved.source_line,
            node.start_point[1],
        )
        local_end_byte = source_map.get_byte_offset(
            start_resolved.source_path,
            local_end_line,
            node.end_point[1],
        )
        if local_start_byte is not None and local_end_byte is not None:
            start_byte = local_start_byte
            end_byte = local_end_byte
            mapped_end_line = local_end_line
    return Span(
        start_byte=start_byte,
        end_byte=end_byte,
        # tree-sitter Point.row/column are 0-based; convert to 1-based.
        start_line=start_resolved.source_line if start_resolved else start_line,
        start_col=node.start_point[1] + 1,
        end_line=mapped_end_line,
        end_col=node.end_point[1] + 1,
        source_path=start_resolved.source_path if start_resolved else source_path,
        source_id=start_resolved.source_id if start_resolved else source_path,
    )


def _src_text(source: bytes, node: Node) -> str:
    """Extract the raw source slice corresponding to ``node`` as UTF-8."""
    return source[node.start_byte : node.end_byte].decode("utf-8")


def _identifier_name(source: bytes, node: Node) -> str:
    """Return the text of an identifier node."""
    return _src_text(source, node)


def _hyphenated_identifier_from_error(source: bytes, node: Node) -> str | None:
    """Recover an invalid identifier only from tokens adjacent to the error node."""
    line_end = source.find(b"\n", node.start_byte)
    if line_end < 0:
        line_end = len(source)

    for child in node.children:
        if child.type != "identifier" or child.end_point[0] != node.start_point[0]:
            continue
        suffix = source[child.end_byte : line_end].decode("utf-8")
        match = re.match(r"(?:-[A-Za-z0-9_]+)+", suffix)
        if match is not None:
            return _identifier_name(source, child) + match.group(0)

    fragment = source[node.start_byte : line_end].decode("utf-8")
    match = re.match(r"-[A-Za-z_][A-Za-z0-9_]*", fragment)
    if match is None:
        return None
    previous = node.prev_named_sibling
    if (
        previous is not None
        and previous.type == "identifier"
        and previous.end_byte == node.start_byte
        and previous.end_point[0] == node.start_point[0]
    ):
        return _identifier_name(source, previous) + match.group(0)
    return match.group(0)


def _named_children(node: Node) -> List[Node]:
    """All named children of ``node`` in source order."""
    return [c for c in node.children if c.is_named]


def _field(node: Node, name: str) -> Optional[Node]:
    """Get the (single) named child stored under field ``name``, or None."""
    return node.child_by_field_name(name)


def _decode_block_comment_body(text: str) -> str:
    lines = text.splitlines()
    if len(lines) < 2:
        return ""
    inner = lines[1:-1]
    dedented = dedent_block(inner)
    return "\n".join(dedented).strip("\n")


def _fields(node: Node, name: str) -> List[Node]:
    """Get all named children stored under field ``name``."""
    return [c for c in node.children if c.is_named and node.field_name_for_child(c.id) == name]


def _decode_inline_python_body(source: bytes, body_node: Node) -> str:
    r"""Decode the body of an ``inline_python_expr`` (between backticks).

    Backslash-backtick (``\``) is the only escape recognised inside
    inline Python; legacy ``segment_parser`` does the same with
    ``raw.replace("\\`", "`")``.
    """
    raw = _src_text(source, body_node)
    return raw.replace("\\`", "`")


def _decode_type_python_body(source: bytes, body_node: Node) -> str:
    """Decode the body of a ``type_python`` (backtick-wrapped type expr).

    Same escape rule as :func:`_decode_inline_python_body`.
    """
    raw = _src_text(source, body_node)
    return raw.replace("\\`", "`")


def _validate_block_comments(self: _Walker) -> None:
    r"""Enforce legacy `###` block-comment invariants.

    Rules (matching ``kedi.lang.parser.preprocessing.strip_comments``):

      - A line that is exactly ``###`` (after stripping horizontal
        whitespace) toggles block-comment mode.
      - Inside a block comment, any occurrence of ``###`` (other
        than the closing fence) is invalid.
      - Outside a block comment, ``###`` MUST occupy an entire
        line — substrings like ``= text ###`` or ``### content``
        are rejected.
      - Triple-backtick fenced Python blocks (``\`\`\``) and their
        contents are exempt: comments inside Python source are
        normal Python comments, not Kedi block fences.
      - On EOF, an open block raises "Unterminated block comment".
    """
    try:
        text = self.source.decode("utf-8")
    except UnicodeDecodeError:
        return
    lines = text.split("\n")
    # Drop the trailing empty element from a final '\n'.
    if lines and lines[-1] == "":
        lines = lines[:-1]
    in_python = False
    in_block = False
    block_open_line: Optional[int] = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if in_python:
            # Inside Python, only a bare fence line closes the block: a
            # ``` at the end of a comment line (e.g. `# ex ``` `) must not
            # toggle the state. This matches the tree-sitter scanner, which
            # likewise requires a bare closing fence.
            if stripped == "```":
                in_python = False
            continue
        # Toggle python-block mode on any line that opens a triple-backtick
        # fence. Legacy `strip_comments` uses the loose `endswith("```")`
        # heuristic to handle cases like `= ``` ` (an opening fence with
        # leading `=` on the same line) and `[x] = ``` `.
        if stripped == "```" or ("```" in stripped and stripped.endswith("```")):
            in_python = True
            continue
        if stripped == "###":
            if not in_block:
                in_block = True
                block_open_line = i
            else:
                in_block = False
                block_open_line = None
            continue
        if in_block:
            if "###" in stripped:
                self._line_error(
                    i,
                    "Invalid use of '###' inside block comment",
                    code="K-BLOCK-COMMENT",
                )
            continue
        if "###" in stripped:
            self._line_error(
                i,
                "'###' must occupy an entire line for block comments",
                code="K-BLOCK-COMMENT",
            )
    if in_block:
        self._line_error(
            block_open_line if block_open_line is not None else 0,
            "Unterminated block comment",
            code="K-BLOCK-COMMENT",
        )


def _line_error(
    self: _Walker,
    line_index: int,
    message: str,
    *,
    code: Optional[str] = None,
    columns: tuple[int, int] | None = None,
) -> None:
    """Record a diagnostic at a specific (0-based) line: the whole line, or its 1-based
    ``columns`` (end exclusive)."""
    try:
        text = self.source.decode("utf-8")
    except UnicodeDecodeError:
        return
    lines = text.split("\n")
    line = lines[line_index] if 0 <= line_index < len(lines) else ""
    start_col, end_col = columns or (1, max(1, len(line) + 1))
    # Compute byte range for this line.
    line_start = 0
    for j in range(line_index):
        line_start += len(lines[j].encode("utf-8")) + 1  # +1 for '\n'
    resolved = self.source_map.resolve_line(line_index + 1) if self.source_map else None
    span = Span(
        start_byte=line_start + len(line[: start_col - 1].encode("utf-8")),
        end_byte=line_start + len(line[: end_col - 1].encode("utf-8")),
        start_line=resolved.source_line if resolved else line_index + 1,
        start_col=start_col,
        end_line=resolved.source_line if resolved else line_index + 1,
        end_col=end_col,
        source_path=resolved.source_path if resolved else self.source_path,
        source_id=resolved.source_id if resolved else self.source_path,
    )
    self.diagnostics.append(
        KediDiagnostic(severity="error", message=message, span=span, code=code, snippet=line)
    )


def _tool_names(self: _Walker, node: Node) -> list[str]:
    """The procedures of a capture's ``@tool`` sources, without the ``@``."""

    return [_src_text(self.source, tool)[1:] for tool in node.children_by_field_name("tool")]


def _delimiter_error(self: _Walker, node: Node) -> bool:
    """Record an unpaired template delimiter on the line where the error ``node`` starts,
    pointing at the character; ``False`` if there is none.

    Only that line: an error node can run over later lines (an unterminated fence, a broken
    header) whose text is not where the parser failed. A token missing at a line start, such
    as a closing backtick, belongs to the line before.
    """

    lines = self.source.decode("utf-8", "replace").split("\n")
    row, column = node.start_point
    if node.is_missing and column == 0:
        row -= 1
    found = unpaired_delimiter(lines, row) if 0 <= row < len(lines) else None
    if found is None and node.is_missing and node.type == "`":
        # A backtick missing at the end: the line that opened it is above.
        row = next(
            (
                above
                for above in range(min(row, len(lines)) - 1, -1, -1)
                if (unpaired_delimiter(lines, above) or ("",))[0] == "`"
            ),
            row,
        )
        found = unpaired_delimiter(lines, row) if 0 <= row < len(lines) else None
    if found is None:
        return False
    char, column, opened = found
    message = delimiter_message(char, column, opened)
    if not any(
        diagnostic.message == message and diagnostic.span.start_line == row + 1
        for diagnostic in self.diagnostics
    ):
        # One line's delimiter is named once, whichever error nodes reach it.
        _line_error(self, row, message, code="K-PARSE", columns=(column, column + 1))
    return True


def _later_delimiter_error(self: _Walker, node: Node, *, first_row: int) -> bool:
    """Record the first unpaired delimiter in the template text of ``node``'s rows from
    ``first_row`` on; ``False`` if there is none.

    Only for an error that would otherwise name nothing useful: a root that is not a
    ``source_file``, or a top-level error spanning a procedure. There, a ``<`` that a spec or a
    template line ends with (``... when a < b``) makes the parser fail at the procedure's
    header. An unpaired delimiter in template text is an error whatever else is wrong, so
    naming it is true; fenced Python is skipped."""

    lines = self.source.decode("utf-8", "replace").split("\n")
    found = first_unpaired_delimiter(lines, first_row, node.end_point[0])
    if found is None:
        return False
    row, (char, column, opened) = found
    _line_error(
        self,
        row,
        delimiter_message(char, column, opened),
        code="K-PARSE",
        columns=(column, column + 1),
    )
    return True


def _template_part(line: str) -> str:
    """``line`` with its backtick spans and its comment blanked, columns kept."""

    kept = list(line)
    index = 0
    while index < len(line):
        char = line[index]
        if char == "\\":
            index += 2
            continue
        if char == "#":
            kept[index:] = " " * (len(line) - index)
            break
        if char == "`":
            close = line.find("`", index + 1)
            end = len(line) if close < 0 else close + 1
            kept[index:end] = " " * (end - index)
            index = end
            continue
        index += 1
    return "".join(kept)


# `[x @ proc]`: an `@` capture's procedure written apart from its `@` (#172).
# The capture closes after its procedures, so `[a @ b for a in c]` in Python never matches.
_SPACED_CAPTURE = re.compile(
    r"\[\s*[A-Za-z_]\w*\s+(?:@\s*[A-Za-z_]\w*\s*\|\s*)*(@)\s+([A-Za-z_]\w*)"
    r"\s*(?:\|\s*@\s*[A-Za-z_]\w*\s*)*\]"
)


def _spaced_capture_error(self: _Walker, node: Node) -> bool:
    """Record ``[x @ proc]`` on the line where the error ``node`` starts, pointing at the space
    after ``@``; ``False`` if that line has none outside Python and comments."""

    lines = self.source.decode("utf-8", "replace").split("\n")
    row, column = node.start_point
    if node.is_missing and column == 0:
        # A token missing at a line start belongs to the line before.
        row -= 1
    line = lines[row] if 0 <= row < len(lines) else ""
    # Python spans and comments are blanked: `[a @ b]` there is code, not a capture.
    match = _SPACED_CAPTURE.search(_template_part(line))
    if match is None:
        return False
    _line_error(
        self,
        row,
        f"Write the procedure right after @, with no space: @{match.group(2)}",
        code="K-CAPTURE-SPACE",
        # Columns count from 1: `@` and the space after it.
        columns=(match.start(1) + 1, match.start(2) + 1),
    )
    return True


def _record_tree_error(self: _Walker, node: Node) -> None:
    """Convert one ERROR / MISSING node into a parser diagnostic."""
    raw = _src_text(self.source, node).strip()
    if raw.startswith("> optimize"):
        parts = raw.split(":", 2)
        name = parts[1].strip() if len(parts) > 1 else ""
        self._error(
            node,
            f"Optimize span {name!r} must have an indented block after it",
            code="K-OPT-EMPTY",
        )
        return
    if _spaced_capture_error(self, node) or _delimiter_error(self, node):
        return
    if node.is_missing:
        msg = f"missing {node.type!r}"
    else:
        msg = self._parse_error_message(node, "unexpected syntax")
    span = self._span(node)
    if node.start_point[0] != node.end_point[0]:
        line_end = self.source.index(b"\n", node.start_byte)
        span.end_byte = line_end
        span.end_line = span.start_line
        span.end_col = node.start_point[1] + (line_end - node.start_byte) + 1
    self.diagnostics.append(
        KediDiagnostic(severity="error", message=msg, span=span, code="K-PARSE")
    )


def _collect_pre_walk_tree_errors(
    self: _Walker,
    node: Node,
    parent_type: str | None = None,
) -> None:
    """Catch structurally unsafe CST errors before AST field access."""
    if node.has_error and (node.type == "ERROR" or node.is_missing):
        if node.is_missing and node.type == "_newline":
            return
        contextual_parents = {"source_file", "validation_body", "block"}
        if node.is_missing or parent_type not in contextual_parents:
            self._record_tree_error(node)
        return  # don't recurse into ERROR subtrees
    errored_children = [child for child in node.children if child.has_error]
    # Tree-sitter can insert a hidden _dedent without exposing a missing child.
    # Such recovery must not silently move statements out of their source scope.
    if node.has_error and not errored_children:
        self._record_tree_error(node)
    for child in errored_children:
        self._collect_pre_walk_tree_errors(child, node.type)


def _parse_error_message(self: _Walker, node: Node, fallback: str) -> str:
    raw = _src_text(self.source, node)
    if _template_condition_has_bare_python(raw):
        return (
            "inline Python in a template condition must be wrapped as <`...`>; "
            "use a trailing ':' for a deterministic condition"
        )
    if "``" in raw:
        return "inline Python expression cannot be empty"
    max_agents = re.match(r"\s*>?\s*max_agents\s*:\s*(\S*)", raw)
    if max_agents is not None and not (
        max_agents.group(1).isdigit() and int(max_agents.group(1)) >= 1
    ):
        return (
            f"> max_agents: takes a whole number of at least 1, got {max_agents.group(1)!r}: "
            "the most subagent calls this profile's run may start"
        )
    leading_zero = _leading_zero_integer(self.source, node)
    if leading_zero is not None:
        return (
            f"invalid integer {leading_zero!r}: Python does not allow leading zeros; "
            f"write {int(leading_zero)}, or quote it as a string"
        )
    invalid_identifier = _hyphenated_identifier_from_error(self.source, node)
    if invalid_identifier is not None:
        return (
            f"invalid identifier {invalid_identifier!r}: '-' cannot be used in "
            "Kedi identifiers; use '_' instead"
        )
    return _failed_delimiter_message(self.source, node) or fallback


def _failed_delimiter_message(source: bytes, node: Node) -> str | None:
    """Name the ``<`` or ``[`` of template text whose content the parser failed on, with the
    escape that writes it literally; ``None`` when the error is not inside one."""

    row, byte_column = node.start_point
    raw_lines = source.split(b"\n")
    # Tree-sitter counts columns in bytes; the scan counts characters.
    column = len(raw_lines[row][:byte_column].decode("utf-8", "replace"))
    lines = [raw.decode("utf-8", "replace") for raw in raw_lines]
    found = failed_delimiter(lines, row, column)
    return None if found is None else failed_delimiter_message(*found)


_LEADING_ZERO_LITERAL = re.compile(r"Literal\[[^\]\n]*?(?<![\w.])(0\d+)(?![\w.])")


def _leading_zero_integer(source: bytes, node: Node) -> str | None:
    """An integer with leading zeros, such as ``01`` in ``Literal[01]``, on the error's line."""

    line_start = source.rfind(b"\n", 0, node.start_byte) + 1
    line_end = source.find(b"\n", node.start_byte)
    line = source[line_start : len(source) if line_end < 0 else line_end]
    match = _LEADING_ZERO_LITERAL.search(line.decode("utf-8", "replace"))
    return None if match is None else match.group(1)


def _template_condition_has_bare_python(raw: str) -> bool:
    """Return whether a recovered claim header contains an unwrapped backtick."""
    first_line = raw.split("\n", 1)[0]
    # Recovery may start the error after the `>` (before an `> else:`, for one).
    match = re.match(r"^\s*>?\s*(?:if|loop)\s*:\s*(.*)$", first_line)
    if match is None:
        return False

    claim = match.group(1)
    angle_depth = 0
    escaped = False
    in_wrapped_python = False
    for char in claim:
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if in_wrapped_python:
            if char == "`":
                in_wrapped_python = False
            continue
        if char == "`":
            if angle_depth == 0:
                return True
            in_wrapped_python = True
        elif char == "<":
            angle_depth += 1
        elif char == ">" and angle_depth:
            angle_depth -= 1
    return False
