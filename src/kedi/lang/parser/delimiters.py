"""Unpaired delimiters in template text (#340).

In template text ``<``, ``>``, ``[``, ``]`` and the backtick are syntax. A delimiter without its
partner is almost always a typo (``<field`` for ``<field>``), so it stays an error, and the error
names the character, its column and the escape that writes it literally.

Arrows and comparisons are plain text, as the grammar's text scanner reads them: ``->``, ``=>``,
``<-``, ``<->``, ``<=``, ``<=>`` and ``>=``. They are text only where text is read: not in the
name of a substitution, where ``>`` closes it (``<key>=<value>``), but again inside a call's
parentheses (``<f(a >= b)>``). A ``=>`` that starts a continuation line is not one: there ``=``
starts a return.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

_OPENERS = {">": "<", "]": "["}
# Longest first, so `<->` is not read as `<-` and a `>` that closes nothing.
PLAIN_ANGLES = ("<->", "<=>", "<-", "<=", ">=", "->", "=>")
# Where the template text of a line starts: a template line, a natural-language condition, a
# `> show:` or one-line `> instructions:`, or a return. Raw invokes and initializations are read
# past their capture target below.
_STATEMENT = re.compile(r"^\s*(?:>>\s?|>\s*(?:if|elif|loop|while|show|instructions)\s*:\s?|=\s?)")
_OPERATOR = re.compile(r"\s*(?:<<|:=|=)\s?")


def unpaired_delimiter(lines: Sequence[str], row: int) -> tuple[str, int, bool] | None:
    """The first delimiter of line ``row``'s template text without a partner, as ``(character,
    column, opened)``: ``opened`` when it is never closed, else it closes nothing. Columns count
    from 1. ``None`` when the line takes no template text or every delimiter has its partner."""

    line = lines[row]
    start = _text_start(lines, row)
    if start is None:
        return None
    continuation = _statement_text_start(line) is None
    # Each opener: its character, its column, the parentheses open inside it (for `<`), and
    # whether it is half of a `<<name>>` reference.
    stack: list[list[Any]] = []
    # Where a `<name>` substitution last closed. The grammar reads a `>` right after it as `>>`,
    # so that `>` starts no comparison (`<name>>=3` is an error, `<<name>>>=3` is not).
    closed_single = -2
    index = start
    while index < len(line):
        char = line[index]
        if char == "\\":
            index += 2
            continue
        if char == "#":
            break
        in_name = bool(stack) and stack[-1][0] == "<" and stack[-1][2] == 0
        plain = None
        if not in_name and not (char == ">" and index == closed_single + 1):
            plain = next((s for s in PLAIN_ANGLES if line.startswith(s, index)), None)
        if plain is not None and not (plain == "=>" and continuation and index == start):
            index += len(plain)
            continue
        if char == "`":
            close = line.find("`", index + 1)
            if close < 0:
                return "`", index + 1, True
            index = close + 1
            continue
        if stack and stack[-1][0] == "<" and char in "()":
            stack[-1][2] = max(0, stack[-1][2] + (1 if char == "(" else -1))
        if char in "<[":
            double = char == "<" and (
                line.startswith("<<", index) or (bool(stack) and stack[-1][:2] == ["<", index - 1])
            )
            stack.append([char, index, 0, double])
        elif char in _OPENERS:
            if not stack or stack[-1][0] != _OPENERS[char]:
                return char, index + 1, False
            opener = stack.pop()
            if opener[0] == "<" and not opener[3]:
                closed_single = index
        index += 1
    if stack:
        char, position = stack[0][:2]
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


def _text_start(lines: Sequence[str], row: int) -> int | None:
    """Where line ``row``'s template text starts, or ``None`` for a line that takes none."""

    start = _statement_text_start(lines[row])
    if start is not None:
        # A fence opener (`= ```...`) starts Python, not text.
        return None if lines[row][start:].startswith("```") else start
    stripped = lines[row].lstrip()
    if not stripped or stripped[0] in "@~>" or stripped.startswith("```"):
        return None
    # A continuation line belongs to the line above it with less indentation: it is template
    # text only under a template, not in a directive's body, a type or an import list.
    indent = len(lines[row]) - len(stripped)
    for above in reversed(lines[:row]):
        owner = above.lstrip()
        if owner and len(above) - len(owner) < indent:
            return indent if _statement_text_start(above) is not None else None
    return None


def _statement_text_start(line: str) -> int | None:
    """Where the template text of a statement line starts: past its capture target or its
    statement mark; ``None`` for any other line."""

    target = _after_capture_target(line)
    if target is not None:
        return target
    statement = _STATEMENT.match(line)
    return statement.end() if statement is not None else None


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
