"""Unpaired delimiters in template text (#340).

In template text ``<``, ``>``, ``[``, ``]`` and the backtick are syntax. A delimiter without its
partner is almost always a typo (``<field`` for ``<field>``), so it stays an error, and the error
names the character, its column and the escape that writes it literally.
"""

from __future__ import annotations

import re

_OPENERS = {">": "<", "]": "["}
# Where the template text of a line starts: a template line, a natural-language condition, or
# a return. Raw invokes and initializations are read past their capture target below.
_STATEMENT = re.compile(r"^\s*(?:>>\s?|>\s*(?:if|elif|loop|while)\s*:\s?|=\s?)")
_OPERATOR = re.compile(r"\s*(?:<<|:=|=)\s?")


def unpaired_delimiter(line: str) -> tuple[str, int, bool] | None:
    """The first delimiter of ``line``'s template text without a partner, as ``(character,
    column, opened)``: ``opened`` when it is never closed, else it closes nothing. Columns count
    from 1. ``None`` when the line takes no template text or every delimiter has its partner."""

    start = _text_start(line)
    if start is None:
        return None
    stack: list[tuple[str, int]] = []
    index = start
    while index < len(line):
        char = line[index]
        if char == "\\":
            index += 2
            continue
        if char == "#":
            break
        if char == "`":
            close = line.find("`", index + 1)
            if close < 0:
                return "`", index + 1, True
            index = close + 1
            continue
        if char in "<[":
            stack.append((char, index))
        elif char in _OPENERS:
            if not stack or stack[-1][0] != _OPENERS[char]:
                return char, index + 1, False
            stack.pop()
        index += 1
    if stack:
        char, position = stack[0]
        return char, position + 1, True
    return None


def delimiter_message(char: str, column: int, opened: bool) -> str:
    if char == "`":
        return (
            f"the backtick at column {column} is never closed; write '\\`' for a literal backtick"
        )
    escape = f"write '\\{char}' for a literal '{char}'"
    if opened:
        return f"'{char}' at column {column} is never closed; {escape}"
    return f"'{char}' at column {column} closes nothing; {escape}"


def _text_start(line: str) -> int | None:
    """Where ``line``'s template text starts, or ``None`` for a line that takes none."""

    target = _after_capture_target(line)
    if target is not None:
        return target
    statement = _STATEMENT.match(line)
    if statement is not None:
        return statement.end()
    stripped = line.lstrip()
    if not stripped or stripped[0] in "@~>[" or stripped.startswith("```"):
        return None
    # A continuation line of a template.
    return len(line) - len(stripped)


def _after_capture_target(line: str) -> int | None:
    """Past ``[x: T] <<`` or ``[x: T] =`` (a raw invoke or an initialization), if the line is one."""

    stripped = line.lstrip()
    if not stripped.startswith("["):
        return None
    depth = 0
    for index in range(len(line) - len(stripped), len(line)):
        if line[index] == "[":
            depth += 1
        elif line[index] == "]":
            depth -= 1
            if depth == 0:
                operator = _OPERATOR.match(line, index + 1)
                return operator.end() if operator else None
    return None
