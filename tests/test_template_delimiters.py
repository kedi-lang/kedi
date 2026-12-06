"""#340: an unpaired delimiter in template text is an error that names it, its column and its escape."""

from __future__ import annotations

import pytest

from kedi.lang import parse_program
from kedi.lang.parser.delimiters import unpaired_delimiter
from kedi.lang.parser.diagnostics import KediParseError

PRELUDE = "[output] = `'o'`\n"
STATEMENTS = {
    "template line": ">> {text}\n",
    "raw invoke": "[x] << {text}\n",
    "initialization": "[x] = {text}\n",
    "return": "= {text}\n",
    "condition": "> if: {text}\n  = `1`\n= `2`\n",
    "loop condition": "> loop: {text}\n  [output] := again\n= `2`\n",
}
TEXTS = {
    "an opened <": (
        "Summarize <output now",
        "<",
        "'<' at column {column} is never closed; write '\\<'",
    ),
    "a stray >": (
        "Summarize output> now",
        ">",
        "'>' at column {column} closes nothing; write '\\>'",
    ),
    "an opened [": (
        "Summarize [s: str now",
        "[",
        "'[' at column {column} is never closed; write '\\['",
    ),
    "a stray ]": (
        "Summarize s: str] now",
        "]",
        "']' at column {column} closes nothing; write '\\]'",
    ),
    "an opened backtick": (
        "Use `x now",
        "`",
        "the backtick at column {column} is never closed; write '\\`' for a literal backtick",
    ),
}


def _error(source: str):
    with pytest.raises(KediParseError) as caught:
        parse_program(source)
    return caught.value.diagnostics[0]


@pytest.mark.parametrize("text_case", TEXTS)
@pytest.mark.parametrize("statement", STATEMENTS)
def test_an_unpaired_delimiter_names_itself_its_column_and_its_escape(
    statement: str, text_case: str
) -> None:
    text, char, expected = TEXTS[text_case]
    column = len(STATEMENTS[statement].split("{text}")[0]) + text.index(char) + 1
    diagnostic = _error(PRELUDE + STATEMENTS[statement].format(text=text))
    assert diagnostic.message.startswith(expected.format(column=column))
    assert (diagnostic.span.start_line, diagnostic.span.start_col) == (2, column)
    assert diagnostic.span.end_col == column + 1


@pytest.mark.parametrize(
    ("line", "found"),
    [
        (">> The team for <<photo>> is [team: Literal['a', 'b']].", None),
        (">> <f(a, [x])> and `a > b` \\< done # c > d", None),
        ("[x: list[str]] = one, two", None),
        ("@f(a: str) -> str:", None),
        ("> model: openai:gpt-6-luna", None),
        ("```", None),
        ("  continued <here", ("<", 13, True)),
        (">> <a] b", ("]", 6, False)),
        (">> [a> b", (">", 6, False)),
        (">> one <a> two <b", ("<", 16, True)),
    ],
)
def test_the_scan_reads_template_text_only(line: str, found: tuple[str, int, bool] | None) -> None:
    assert unpaired_delimiter(line) == found


def test_another_syntax_error_keeps_its_own_message() -> None:
    diagnostic = _error("> if: `ready` holds\n  = `1`\n= `2`\n")
    assert "must be wrapped as <`...`>" in diagnostic.message


@pytest.mark.parametrize(
    "source",
    [
        "```\nif a > b:\n    x = [1\n",
        ">> Hi [x].\n```\nif a > b:\n",
        "@f(a: str -> str:\n  >> Compare a -> b [x].\n",
    ],
    ids=["unterminated-fence", "fence-after-template", "broken-header"],
)
def test_lines_after_the_error_do_not_take_its_message(source: str) -> None:
    # The error starts on a line without template text; later lines keep their own reading.
    assert "at column" not in _error(source).message
