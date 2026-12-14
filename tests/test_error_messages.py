"""Kedi's messages, as the course research (#383) read them: each names its error, points at the
statement, and says what to write instead."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.errors import KediExecutionError
from kedi.errors.rendering import render_execution_error
from kedi.lang import KediParseError, compile_program, parse_program
from kedi.lsp.features.diagnostics import compute_diagnostics
from kedi.run_budget import RunBudgetExceeded


def _failure(source: str, answers: tuple[str, ...] = ()) -> KediExecutionError:
    """Run ``source`` with a scripted model that answers in text; the error it stops with."""

    queue = list(answers)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=[TextPart(queue.pop(0))])

    runtime = compile_program(
        parse_program(source), adapter=PydanticAdapter(FunctionModel(respond))
    )
    try:
        with pytest.raises(KediExecutionError) as caught:
            runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())
    return caught.value


def _parse_messages(source: str) -> list[tuple[str, int]]:
    with pytest.raises(KediParseError) as caught:
        parse_program(source)
    return [(d.message, d.span.start_line) for d in caught.value.diagnostics]


def test_a_named_kedi_error_shows_its_class_and_the_statement_it_stopped() -> None:
    error = _failure(
        "> budget:\n    request_limit: 1\n[a] << First.\n[b] << Second.\n= <b>\n", ("one",)
    )
    rendered = render_execution_error(error, use_color=False)

    assert isinstance(error, RunBudgetExceeded)
    assert "Kedi error: RunBudgetExceeded" in rendered
    # The two asks run in parallel: the one that sends second is refused, and the error names it.
    assert re.search(r'File "<source>", line [34], in raw invoke [ab]', rendered), rendered


def test_a_generic_kedi_error_keeps_its_runtime_error_header() -> None:
    rendered = render_execution_error(KediExecutionError("stopped"), use_color=False)

    assert "Kedi error: RuntimeError" in rendered


def test_a_long_message_is_printed_on_one_line() -> None:
    message = "word " * 80
    rendered = render_execution_error(KediExecutionError(message.strip()), use_color=False)

    assert f"  {message.strip()}" in rendered.splitlines()


TASK = """> profile: reviewer:
    > agent: pydantic
> profile: coordinator:
    > agent: pydantic
    > subagent: reviewer
> use: coordinator
> task [job]: reviewer:
    >> Check the change.
AWAIT= done
"""


def test_an_unawaited_task_is_named_by_its_handle_and_line() -> None:
    error = _failure(TASK.replace("AWAIT", ""), ("checked",))

    assert "Subagent task 'job' (line 7) was not awaited" in str(error)
    assert "every `> task` needs an `> await`" in str(error)


def test_the_editor_warns_about_a_task_nothing_awaits() -> None:
    def codes(awaited: str) -> list[tuple[Any, int]]:
        source = TASK.replace("AWAIT", awaited)
        return [
            (d.code, d.range.start.line + 1)
            for d in compute_diagnostics(source, None)
            if d.code == "K-TASK-UNAWAITED"
        ]

    assert codes("") == [("K-TASK-UNAWAITED", 7)]
    assert codes("[jobs] = done\n") == [("K-TASK-UNAWAITED", 7)]  # Another name is not it.
    assert codes("> await [result]: job\n") == []
    assert codes("[x] = `job.wait`\n") == []


def test_max_agents_below_one_says_what_it_takes() -> None:
    [(message, line)] = _parse_messages(
        "> profile: c:\n    > agent: pydantic\n    > max_agents: 0\n> use: c\n= x\n"
    )

    assert line == 3
    assert message.startswith("> max_agents: takes a whole number of at least 1, got '0'")


def test_a_bare_backtick_claim_before_an_else_says_to_wrap_it() -> None:
    [(message, line)] = _parse_messages(
        "[a: int] = `2`\n> if: `a > 1`\n  = big\n> else:\n  = small\n"
    )

    assert line == 2
    assert message.startswith("inline Python in a template condition must be wrapped as <`...`>")


def test_session_input_with_a_capture_points_at_its_line() -> None:
    [(message, line)] = _parse_messages(
        "> profile: helper:\n  > agent: pydantic\n> session [chat]: helper:\n"
        "  >> Greet the user as [greeting].\n> close [result]: chat\n= done\n"
    )

    assert line == 4  # The input's line, not the `> session` line above it.
    assert message.startswith("Session input cannot declare output captures")


def test_text_for_a_media_value_shows_how_to_load_one() -> None:
    error = _failure("> import: media\n[cat: Image] = cat.png\n= done\n")

    assert 'for example [x: Image] = `image("photo.png")`' in str(error)


def test_a_tuple_answer_says_what_to_use_instead() -> None:
    error = _failure("[pair: tuple[int, int]] << Give two numbers.\n= `pair`\n")

    assert "Unsupported type annotation tuple: an answer is JSON, which has no tuple" in str(error)


def test_an_unknown_use_target_names_the_first_python_block() -> None:
    error = _failure(
        "[x] = first\n```\ndef lookup(city: str) -> str:\n    return city\n```\n"
        "> use: lookup\n[a] << Hi.\n= <a>\n",
        ("hi",),
    )

    assert "Unknown use target: 'lookup'" in str(error)
    assert "the program's first Python block defines or imports" in str(error)


def test_an_undefined_name_in_a_type_names_the_first_python_block() -> None:
    error = _failure("[score: `Missing`] << Rate it.\n= `score`\n", ("1",))

    assert "name 'Missing' is not defined; a type annotation reads the names" in str(error)


def test_a_generic_wrapper_without_its_cause_reads_as_runtime_error() -> None:
    from kedi.errors import KediTypeExecutionError

    rendered = render_execution_error(KediTypeExecutionError("stopped"), use_color=False)

    assert "Kedi error: RuntimeError" in rendered


SESSION_LOOP = """> profile: helper:
  > instructions: Be brief.
> session [chat]: helper:
  >> Greet the user.
> loop [event]: `chat`:
  > if: `event.kind == "turn_complete"`:
{body}
> close [result]: chat
= `result.text`
"""


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("    > close: chat", []),
        ("    = `event.text`", []),  # Leaving the loop ends the invocation, which closes it.
        ("    > send: chat:\n      >> More.", [("K-SESSION-LOOP-OPEN", 5)]),
    ],
)
def test_a_session_loop_nothing_closes_is_flagged(
    body: str, expected: list[tuple[str, int]]
) -> None:
    diagnostics = compute_diagnostics(SESSION_LOOP.format(body=body), None)

    assert [
        (d.code, d.range.start.line + 1) for d in diagnostics if d.code == "K-SESSION-LOOP-OPEN"
    ] == expected


def test_a_loop_over_a_list_is_not_a_session_loop() -> None:
    source = "[items: list[str]] = `['a']`\n> loop [item]: `items`:\n  [x] = <item>\n= done\n"

    assert not [d for d in compute_diagnostics(source, None) if d.code == "K-SESSION-LOOP-OPEN"]


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("[count] = 3\n[n: int] = `count`\n= `n + 1`\n", True),
        # Typed where it is bound: a value, not text.
        ("[count: int] = `3`\n[n: int] = `count`\n= `n + 1`\n", False),
        # Text that a str annotation accepts.
        ("[count] = 3\n[n: str] = `count`\n= <n>\n", False),
        # Another binding of the name: it may hold a value, so only the run can tell.
        ("[count] = 3\n[count] = `int(count)`\n[n: int] = `count`\n= `n`\n", False),
        ("```\ncount = 4\n```\n[count] = 3\n[n: int] = `count`\n= `n`\n", False),
        ("[count] = 3\n[n: int] = `len(count)`\n= `n`\n", False),  # Not a bare copy.
    ],
)
def test_a_text_value_copied_into_a_typed_name_is_refused_before_running(
    source: str, flagged: bool
) -> None:
    from kedi.lang import parse_program
    from kedi.lang.parser.text_initialization import text_initialization_errors

    errors = text_initialization_errors(parse_program(source))

    assert bool(errors) is flagged
    if flagged:
        assert errors[0].code == "K-TEXT-INIT"
        assert "`count` is text" in errors[0].message
        assert errors[0].span.start_line == 2
