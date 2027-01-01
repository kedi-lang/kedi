"""An error that the program's Python catches does not end the run (#496, item 22)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from kedi.agent_adapter.adapters.pydantic import PydanticAdapter
from kedi.caught_errors import given_to_python, in_python
from kedi.core import KediRuntime
from kedi.engine import Engine, SequentialEngine, ThreadEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program


def answer(messages: list[Any], _info: Any) -> ModelResponse:
    prompt = str(messages[-1].parts[-1].content).strip()
    if "fails" in prompt:
        raise ModelHTTPError(500, "scripted", "no answer")
    return ModelResponse(parts=[TextPart(f"ok: {prompt}")])


def run(source: str, engine: Engine | None = None) -> Any:
    adapter = PydanticAdapter(FunctionModel(answer), request_retries=0)
    engine = engine or ThreadEngine(max_workers=4)
    runtime: KediRuntime = compile_program(parse_program(source), adapter=adapter, engine=engine)
    try:
        return runtime.run_main()
    finally:
        runtime.artifacts.close()
        engine.shutdown()


CATCH = """
[told: str] = ```
try:
    return str(x)
except Exception:
    return "no answer"
```
"""
PROCEDURE = """```
def attempt(city):
    try:
        return weather(city)
    except Exception:
        return "no answer"
```
@weather(city: str) -> str:
  [x] << fails for <city>
  = <x>

"""


THROUGH_A_PROCEDURE = [
    (f"{PROCEDURE}= `attempt('Oslo')`\n", "no answer"),
    (f"{PROCEDURE}[y] << two\n= <`attempt('Oslo')`>, <y>\n", "no answer, ok: two"),
    # In a job of its own: the template asks for the procedure.
    (f"{PROCEDURE}[y] << it is <`attempt('Oslo')`>\n= <y>\n", "ok: it is no answer"),
    (
        f"{PROCEDURE}[out: list[str]] = `[]`\n> loop [c]: `['a', 'b', 'c']`:\n"
        "  [y] << it is <`attempt(c)`>\n> map:\n  `out.append(y)`\n= `len(out)`\n",
        3,
    ),
]


@pytest.mark.parametrize(
    ("source", "result"),
    [
        (f"[x] << fails{CATCH}= <told>\n", "no answer"),
        (f"[x] << fails{CATCH}[y] << two\n= <told>, <y>\n", "no answer, ok: two"),
        # The promise itself, forced by hand.
        (
            "[x] << fails\n[told: str] = ```\nimport kedi\nraw = globals().get('x')\ntry:\n"
            "    return kedi.force(raw)\nexcept Exception:\n    return 'no answer'\n```\n= <told>\n",
            "no answer",
        ),
        *THROUGH_A_PROCEDURE,
    ],
)
def test_a_caught_error_does_not_end_the_run(source: str, result: Any) -> None:
    assert run(source) == result


@pytest.mark.parametrize(("source", "result"), THROUGH_A_PROCEDURE)
def test_nor_where_requests_run_one_by_one(source: str, result: Any) -> None:
    """There an error comes where the request stands, so only the caller of a procedure can
    catch it."""
    assert run(source, SequentialEngine()) == result


@pytest.mark.parametrize(
    "source",
    [
        "[x] << fails\n= done\n",
        "[x] << fails\n`str(x)`\n= done\n",
        "[x] << fails\n= <x>\n",
        f"{PROCEDURE}`weather('Oslo')`\n= done\n",
        # Caught once, and then read where nothing catches it.
        f"[x] << fails{CATCH}= <x>\n",
        # Nobody was given the second one.
        f"[x] << fails{CATCH}[y] << fails too\n= <told>\n",
        # The code catches another error than the one it was given.
        "[x] << fails\n```\ntry:\n    str(x)\nexcept KeyError:\n    pass\n```\n= done\n",
    ],
)
def test_an_error_nobody_caught_ends_the_run(source: str) -> None:
    with pytest.raises(KediExecutionError, match="ModelHTTPError"):
        run(source)


def test_an_error_raised_from_a_caught_one_ends_the_run_with_its_own_name() -> None:
    source = (
        "[x] << fails\n```\ntry:\n    str(x)\nexcept Exception as error:\n"
        "    raise LookupError('no weather') from error\n```\n= done\n"
    )
    with pytest.raises(KediExecutionError, match="LookupError"):
        run(source)


def test_a_caught_error_does_not_keep_other_requests_from_starting() -> None:
    others = "".join(f"[y{i}] << {i}\n" for i in range(12))
    source = f"{PROCEDURE}[y] << it is <`attempt('Oslo')`>\n{others}= done\n"
    assert run(source) == "done"


def test_an_error_outside_the_programs_python_is_given_to_nobody() -> None:
    with pytest.raises(LookupError), given_to_python():
        raise LookupError
    assert not in_python()
