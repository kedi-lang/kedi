"""#340 part 1: `=`, `~` and `@` are plain characters in template text; a line start still
dispatches a return, a type or a procedure."""

from __future__ import annotations

import pytest

from kedi.lang import compile_program, parse_program


def _run(source: str) -> object:
    return compile_program(parse_program(source)).run_main()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("[a] = `'A'`\n[b] = `'B'`\n= <a> = <b>\n", "A = B"),
        ("= a == b, x = y\n", "a == b, x = y"),
        ("= ~5 items and ~~struck~~\n", "~5 items and ~~struck~~"),
        ("[a] = `'A'`\n= <a> @ada ~ <a>\n", "A @ada ~ A"),
        ("[x] = = b\n= <x>\n", "= b"),
        ("[x] = ~5\n= <x>\n", "~5"),
        ("= escapes still work: \\= \\~ \\@\n", "escapes still work: = ~ @"),
        ("> show: ~ and = here\n= ok\n", "ok"),
    ],
)
def test_plain_characters_render_as_written(source: str, expected: str) -> None:
    assert _run(source) == expected


def test_a_template_prompt_and_a_raw_invoke_keep_them() -> None:
    program = parse_program(">> ~5 items <a> = <b> [x]\n[y] << = b\n")
    template, raw = program.toplevel_body
    text = "".join(
        getattr(seg, "text", f"<{getattr(seg, 'name', '')}>") for seg in template.lines[0].segments
    )
    assert text == "~5 items <a> = <b> <x>"
    assert raw.segments[0].text == "="


def test_a_line_start_still_starts_a_statement() -> None:
    assert _run("@f() -> str:\n  = done\n~T(x: int)\n= `(f(), T(x=1).x)`\n") == ("done", 1)
