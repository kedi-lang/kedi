from __future__ import annotations

from typing import Any

from typing_extensions import ParamSpec

from kedi.lang import compile_program, parse_program
from tests.mock_adapter import MockAdapter

P = ParamSpec("P")


def run_without_llm(src: str) -> Any:
    runtime = compile_program(parse_program(src), adapter=MockAdapter())
    return runtime.run_main()
