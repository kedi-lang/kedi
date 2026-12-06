"""#340: a typed initialization from text is a static error when no text fits its annotation."""

from __future__ import annotations

import pytest
from lsprotocol import types as lsp

from kedi.lang import compile_program, parse_program
from kedi.lang.parser.diagnostics import KediParseError
from kedi.lang.parser.text_initialization import text_initialization_errors
from kedi.lsp.features.diagnostics import compute_diagnostics
from kedi.lsp.features.hover import compute_hover
from tests.test_native_subagent_tasks import PROFILES


def _rejected(source: str):
    program = parse_program(source)
    with pytest.raises(KediParseError) as caught:
        compile_program(program)
    return caught.value.diagnostics


@pytest.mark.parametrize(
    ("annotation", "text"),
    [
        ("int", "7"),
        ("float", "1.5"),
        ("bool", "true"),
        ("bytes", "abc"),
        ("None", "nothing"),
        ("list", "a"),
        ("list[str]", "one, two"),
        ("dict[str, int]", "{}"),
        ("set[str]", "a"),
        ("int | None", "7"),
        ("float | int", "1"),
        ("Optional[int]", "7"),
        ("Union[int, None]", "7"),
        ('Annotated[list[str], "names"]', "a"),
        ("Point", "1, 2"),
    ],
)
def test_text_never_fits_a_number_flag_container_or_declared_type(
    annotation: str, text: str
) -> None:
    # `Point` is declared after the line that uses it.
    [error] = _rejected(f"[x: {annotation}] = {text}\n~Point(x: int, y: int)\n= `x`\n")
    assert error.code == "K-TEXT-INIT"
    assert error.message == (
        f"The right-hand side is text, which does not match the annotation {annotation}; "
        "keep a value with single-backtick Python, for example [x: int] = `count`"
    )
    assert error.span.start_line == 1


@pytest.mark.parametrize(
    ("annotation", "text", "value"),
    [
        ("str", "7", "7"),
        ('Literal["7"]', "7", "7"),
        ("int | str", "7", "7"),
        ("Optional[str]", "a", "a"),
        ("Any", "7", "7"),
        ("int", "`7`", 7),
        ("list[str]", " `['a']` ", ["a"]),
    ],
)
def test_annotations_that_may_take_text_and_native_values_still_run(
    annotation: str, text: str, value: object
) -> None:
    source = f"[x: {annotation}] = {text}\n= `x`\n"
    assert compile_program(parse_program(source)).run_main() == value


def test_a_backtick_annotation_is_checked_when_the_line_runs() -> None:
    runtime = compile_program(parse_program("[x: `int`] = 7\n= `x`\n"))
    with pytest.raises(Exception, match="The right-hand side is text"):
        runtime.run_main()


def test_every_nested_scope_is_checked() -> None:
    source = (
        "@f() -> int:\n"
        "  ~Local(n: int)\n"
        "  [a: Local] = n\n"
        "  @g():\n"
        "    [b: int] = 1\n"
        "  > if: `True`:\n"
        "    [c: int] = 2\n"
        "  > else:\n"
        "    [d: int] = 3\n"
        "  > loop [i]: `range(1)`:\n"
        "    [e: int] = 4\n"
        "  > loop: <a> is small\n"
        "    [f: int] = 5\n"
        "  = `1`\n"
        "> evolve: plan:\n"
        "  [g: int] = 6\n"
        "> task [job]: worker:\n"
        "    >> Review.\n"
        "> task_group:\n"
        "    > await: job\n"
        "    > process:\n"
        "        [h: int] = 7\n"
        "= `f()`\n"
    )
    errors = text_initialization_errors(parse_program(PROFILES + source))
    first = PROFILES.count("\n")
    assert [e.span.start_line - first for e in errors] == [3, 5, 7, 9, 11, 13, 16, 22]


def test_an_interactive_fragment_is_rejected_before_it_runs() -> None:
    import kedi

    with kedi.interactive() as session:
        with pytest.raises(KediParseError, match="The right-hand side is text"):
            session.execute("[x: int] = 7")


def test_the_editor_reports_it_and_keeps_the_rest_of_the_file() -> None:
    source = "~Item(value: int)\n[item: Item] = text\n= `item`\n"
    codes = {(d.code, d.range.start.line) for d in compute_diagnostics(source, None)}
    assert ("K-TEXT-INIT", 1) in codes
    hover = compute_hover(source, None, lsp.Position(1, 8))
    assert hover is not None and "value: int" in hover.contents.value
