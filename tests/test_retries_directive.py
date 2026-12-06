"""`> retries: n` (#172): how many times an answer that does not validate is asked again."""

from __future__ import annotations

from typing import Any

import pytest
from lsprotocol import types as lsp
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter import PydanticAdapter
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.lang.ast import RetriesDirectiveStmt
from kedi.lang.parser.diagnostics import KediParseError
from kedi.lsp.features.completion import compute_completion
from kedi.lsp.features.document import compute_document_symbols
from kedi.lsp.features.hover import compute_hover

COUNT = ">> Count them: [count: int].\n= `count`\n"


def _valid_after(attempts: int) -> tuple[FunctionModel, list[int]]:
    """A model whose first ``attempts - 1`` answers do not validate."""

    calls: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(1)
        count: Any = 3 if len(calls) >= attempts else "many"
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"count": count})])

    return FunctionModel(respond), calls


def _run(source: str, model: FunctionModel, *, agent: bool = False) -> Any:
    key = "agent" if agent else "adapter"
    return compile_program(parse_program(source), **{key: PydanticAdapter(model)}).run_main()


def test_the_directive_parses_at_top_level_and_in_a_profile() -> None:
    program = parse_program("> retries: 2\n> profile: careful:\n    > retries: 0\n" + COUNT)
    assert program.toplevel_body[0] == RetriesDirectiveStmt(value=2)
    assert [entry.value for entry in program.profile_defs["careful"].retries_members] == [0]
    for value in ("-1", "01", "two"):
        with pytest.raises(KediParseError):
            parse_program(f"> retries: {value}\n")


@pytest.mark.parametrize(
    "source",
    ["> retries: 2\n" + COUNT, "> profile: careful:\n    > retries: 2\n> use: careful\n" + COUNT],
    ids=["directive", "profile"],
)
def test_direct_mode_asks_again_up_to_n_times(source: str) -> None:
    model, calls = _valid_after(3)
    assert _run(source, model) == 3
    assert len(calls) == 3


def test_a_nested_scope_restores_the_outer_retries() -> None:
    model, calls = _valid_after(2)
    source = (
        "@inner() -> int:\n  > retries: 1\n  " + COUNT.replace("\n= ", "\n  = ") + "= `inner()`\n"
    )
    assert _run(source, model) == 3
    model, calls = _valid_after(2)
    with pytest.raises(KediExecutionError, match="did not validate after 1 attempt"):
        _run("@inner():\n  > retries: 1\n  = `1`\n" + COUNT, model)


@pytest.mark.parametrize(("retries", "requests"), [(2, 3), (0, 1)])
def test_agent_mode_replaces_the_frameworks_output_retries(retries: int, requests: int) -> None:
    model, calls = _valid_after(3)
    source = f"> agent: pydantic\n> retries: {retries}\n" + COUNT
    if retries:
        assert _run(source, model, agent=True) == 3
    else:
        with pytest.raises(KediExecutionError):
            _run(source, model, agent=True)
    assert len(calls) == requests


def test_the_editor_offers_describes_and_lists_it() -> None:
    source = "> retries: 2\n> profile: careful:\n    > retries: 1\n" + COUNT
    top = compute_hover(source, None, lsp.Position(0, 4))
    assert top is not None and "asked again, up to 2 times" in top.contents.value
    member = compute_hover(source, None, lsp.Position(2, 8))
    assert member is not None and "stored in this profile" in member.contents.value
    symbols = compute_document_symbols("@p():\n  > retries: 2\n  = `1`\n", None)
    assert "> retries: 2" in [child.name for symbol in symbols for child in symbol.children or []]
    items = compute_completion("> profile: p:\n    > \n", None, lsp.Position(1, 6))
    assert "retries" in {item.label for item in items}
