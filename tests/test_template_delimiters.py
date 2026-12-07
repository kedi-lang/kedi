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
        (">> Start\n  continued <here", ("<", 13, True)),
        (">> Start\n  first part\n\n  continued <here", ("<", 13, True)),
        (">> <a] b", ("]", 6, False)),
        (">> [a> b", (">", 6, False)),
        (">> one <a> two <b", ("<", 16, True)),
        # A continuation belongs to the line above it with less indentation (#359).
        ("> tool:\n    description maps a -> b", None),
        ("~T(a: int,\n   b -> str)", None),
        (">> Summarize\n  [s] then <doc", ("<", 12, True)),
        ("> show: hello <output there", ("<", 15, True)),
        ("> instructions: hello output> there", (">", 29, False)),
        ("= ```", None),
        ("[x] = ```python", None),
    ],
)
def test_the_scan_reads_template_text_only(line: str, found: tuple[str, int, bool] | None) -> None:
    lines = line.split("\n")
    assert unpaired_delimiter(lines, len(lines) - 1) == found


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


@pytest.mark.parametrize(
    "source",
    [
        "@f(a) -> str:\n  > tool:\n      description maps a -> b\n      risk: read_only\n  = <a>\n",
        "> settings:\n    base_url http://h/[x]>\n>> Hi [x].\n",
        "> import: pricing:\n  Item ->\n  quote\n",
        "~T(a: int,\n   b -> str)\n",
        "> hooks:\n    pre_tool_use <x\n",
        "[x] = ```\nx = 1\n",
    ],
    ids=["tool-body", "settings", "import-list", "type", "hooks", "unterminated-fence-init"],
)
def test_a_line_that_is_not_template_text_keeps_its_own_error(source: str) -> None:
    # A legal `<`, `>` or fence is not reported as an unpaired delimiter (#359).
    assert "at column" not in _error(source).message


@pytest.mark.parametrize(
    ("source", "line", "expected"),
    [
        (">> Pick `x now [r]\n>> next [n]\n", 1, "the backtick at column 9 is never closed"),
        ("[a] = hello `x\n>> next [n]\n", 1, "the backtick at column 13 is never closed"),
        (">> Summarize\n  [s] then <doc\n", 2, "'<' at column 12 is never closed"),
        ("> show: hello <output there\n", 1, "'<' at column 15 is never closed"),
    ],
    ids=["backtick", "backtick-init", "continuation-capture", "show"],
)
def test_more_unpaired_delimiters_name_themselves(source: str, line: int, expected: str) -> None:
    diagnostic = _error(source)
    assert diagnostic.message.startswith(expected)
    assert diagnostic.span.start_line == line


def test_one_line_names_its_delimiter_once() -> None:
    with pytest.raises(KediParseError) as caught:
        parse_program("@f(a) -> str:\n  >> Summarize [s2: str now [s]\n  = <s>\n")
    messages = [d.message for d in caught.value.diagnostics if "at column" in d.message]
    assert messages == ["'[' at column 16 is never closed; write '\\[' for a literal '['"]


@pytest.mark.parametrize(
    "source",
    [
        "[m] = `[a @ b]`\n@f(a: dict[str, int) -> str:\n  = <a>\n",
        "# [w @ get_weather]\n>> Weather [w @get_weather\n= `w`\n",
        ">> Compute <`[a @ b]`> and [r\n= `r`\n",
        ">> Compute and [r  # [w @ x]\n= `r`\n",
    ],
    ids=["python-above", "comment-above", "python-same-line", "comment-same-line"],
)
def test_a_spaced_at_in_python_or_a_comment_is_not_a_capture(source: str) -> None:
    # The real error is reported, and no quick fix touches the Python (#359).
    assert _error(source).code != "K-CAPTURE-SPACE"


@pytest.mark.parametrize("text", ["Weather [w @ get_weather].", "Weather \\[ [w @ get_weather]."])
def test_a_spaced_capture_in_template_text_is_still_named(text: str) -> None:
    diagnostic = _error(f"@get_weather() -> str:\n  = sunny\n\n>> {text}\n")
    assert diagnostic.code == "K-CAPTURE-SPACE"


ARROWS = [
    "fetch -> parse",
    "a <= b and a >= b",
    "a <- b, a <-> b, a <=> b",
    "x --> y ==> z",
    "<output>->done",
    "<output> => <output>",
    "an escaped -\\> stays",
    "a -> b # a comment > here",
    # The `>` of a substitution closes it, even before `=`; a call's arguments are text again.
    "<output>=<output>",
    "<output>>=3",
    "<output>=>done",
    "<f(a >= b, c -> d)> and more",
    # An arrow that starts a statement's text is text.
    "=> first",
    "-> first",
    "<- first",
    "<= first",
    # Still errors: a `>` after an arrow, and the typos `<-name>` and `<=name>`.
    "a ->> b",
    "<-output>",
    "<=output>",
]


@pytest.mark.parametrize("text", ARROWS)
@pytest.mark.parametrize("statement", STATEMENTS)
def test_arrows_parse_exactly_when_the_delimiter_scan_finds_nothing(
    statement: str, text: str
) -> None:
    # Arrows and comparisons are plain text (#340); the editor's scan agrees with the grammar.
    source = PRELUDE + STATEMENTS[statement].format(text=text)
    found = unpaired_delimiter(source.splitlines(), 1)
    try:
        parse_program(source)
    except KediParseError as error:
        assert found is not None, error.diagnostics[0].message
        char, column, _ = found
        assert error.diagnostics[0].message.startswith(f"'{char}' at column {column} ")
    else:
        assert found is None


def test_a_reference_closes_with_both_angles() -> None:
    # `<<name>>` takes both `>`, so a comparison may follow; after `<name>` the grammar reads
    # `>>`, so the second `>` closes nothing.
    source = PRELUDE + ">> <<output>>>=3 [s]\n"
    parse_program(source)
    assert unpaired_delimiter(source.splitlines(), 1) is None
    assert unpaired_delimiter([">> <output>>=3"], 0) == (">", 12, False)


def test_an_arrow_at_the_start_of_a_continuation_is_not_plain() -> None:
    # There `=` starts a return, as it does without the arrow.
    assert unpaired_delimiter([">> Steps", "   => first"], 1) == (">", 5, False)
    assert unpaired_delimiter([">> Steps", "   -> first"], 1) is None


@pytest.mark.parametrize(
    "continuation", ["-> first", "<- first", "<= first", "=> first", "<output>=<output>"]
)
def test_continuation_lines_parse_exactly_when_the_delimiter_scan_finds_nothing(
    continuation: str,
) -> None:
    source = PRELUDE + ">> Steps [s]\n   " + continuation + "\n"
    found = unpaired_delimiter(source.splitlines(), 2)
    try:
        parse_program(source)
    except KediParseError as error:
        assert found is not None, error.diagnostics[0].message
        char, column, _ = found
        assert error.diagnostics[0].message.startswith(f"'{char}' at column {column} ")
    else:
        assert found is None
