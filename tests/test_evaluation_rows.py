"""Each row of an eval, test or optimization run starts from empty state (#409).

A row runs on the program's compiled runtime: procedures, types, module initialization and the
host's limits are shared. Conversation history and artifacts are not: a row never sees another
row's prompts, answers or artifacts, and calls inside one row share history as an ordinary run.
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter.adapters.pydantic import PydanticAdapter
from kedi.agent_adapter.conversation import ConversationState
from kedi.artifacts import ArtifactPolicy
from kedi.core.conversation import session_conversation
from kedi.core.rows import evaluation_row
from kedi.lang import compile_program, parse_program
from kedi.optimization.services.metric_factory import MetricFactory
from kedi.tests_runner import run_evals, run_tests

ASK = """
> history: enabled

@ask(x: str) -> int:
  >> Count the prompts about <x>: [n: int].
  = `n`
"""


def _prompt_count(messages: list[ModelMessage]) -> int:
    return sum(isinstance(part, UserPromptPart) for message in messages for part in message.parts)


def _counting_pydantic() -> PydanticAdapter:
    """A model that answers with the number of user prompts it was sent."""

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"n": _prompt_count(messages)})]
        )

    return PydanticAdapter(FunctionModel(answer))


def _counting_langchain() -> Any:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from kedi.agent_adapter.adapters import LangChainAdapter

    class Counting(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "counting"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self.bind(**{key: value for key, value in kwargs.items() if key == "stream"})

        def _generate(
            self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any
        ) -> ChatResult:
            count = sum(isinstance(message, HumanMessage) for message in messages)
            reply = AIMessage(
                content="", tool_calls=[{"name": "final_result", "args": {"n": count}, "id": "c1"}]
            )
            return ChatResult(generations=[ChatGeneration(message=reply)])

    return LangChainAdapter(Counting())


ADAPTERS = pytest.mark.parametrize(
    "make_adapter", [_counting_pydantic, _counting_langchain], ids=["pydantic", "langchain"]
)


@ADAPTERS
def test_eval_rows_start_without_earlier_rows_history(make_adapter: Any) -> None:
    source = (
        ASK
        + """
@eval: ask:
  > data: rows:
    = `["a", "b", "c"]`
  > metric: own_history(rows):
    = `(ask(rows), ask(rows)) == (1, 2)`
"""
    )
    [result] = run_evals(source, adapter=make_adapter())
    assert result.metrics[0].score == 1.0, result.metrics[0].feedback


@ADAPTERS
def test_test_cases_start_without_earlier_cases_history(make_adapter: Any) -> None:
    source = (
        ASK
        + """
@test: ask:
  > case: first:
    `assert (ask("a"), ask("a")) == (1, 2)`
  > case: second:
    `assert (ask("b"), ask("b")) == (1, 2)`
"""
    )
    [suite] = run_tests(source, adapter=make_adapter())
    assert [(case.name, case.success, case.error) for case in suite.cases] == [
        ("first", True, None),
        ("second", True, None),
    ]


def test_a_metric_without_dataset_is_its_own_row() -> None:
    source = (
        ASK
        + """
@twice(x: str) -> int:
  = `ask(x) + ask(x)`

@eval: ask:
  > data: rows:
    = `["a", "b"]`
  > metric: own_history(rows):
    = `ask(rows) == 1`

@eval: twice:
  > metric: alone:
    = `twice("c") == 3`
"""
    )
    first, second = run_evals(source, adapter=_counting_pydantic())
    assert first.metrics[0].score == 1.0, first.metrics[0].feedback
    assert second.metrics[0].score == 1.0, second.metrics[0].feedback


def test_rows_keep_typed_dataset_values() -> None:
    # The rows run on the compiled program, so a dataset's Kedi-typed values keep their type.
    source = """
~Item(name: str)

@pick(n: Item) -> int:
  >> Choose for <`n.name`> [value: int].
  = `value`

@eval: pick:
  > data: rows:
    = `[(Item(name="aaa"), {"value": 5})]`
  > metric: exact(rows):
    = `pick(rows) == expected["value"]`
"""

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"value": 5})])

    [result] = run_evals(source, adapter=PydanticAdapter(FunctionModel(answer)))
    assert result.metrics[0].score == 1.0, result.metrics[0].feedback


ARTIFACT_PROGRAM = """
> history: enabled
> approval: allow
> artifacts:
  enabled: true
  threshold: 32b

@produce_text() -> str:
  = `"ROW_ONE_ONLY " * 40`

@pick(x: int) -> int:
  > use: produce_text
  >> Choose for <x> [value: int].
  = `value`

@eval: pick:
  > data: rows:
    = `[]`
  > metric: exact(rows):
    = `pick(rows) == expected`
"""


def _decoded(content: Any) -> Any:
    return json.loads(content) if isinstance(content, str) else content


def _artifact_pydantic(stored: list[str], searches: list[Any]) -> PydanticAdapter:
    """Row 1 stores a tool result as an artifact; every other row searches the inventory."""

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1].parts[-1]
        if isinstance(last, UserPromptPart):
            name = "produce_text" if "Choose for 1 " in str(last.content) else "search_artifacts"
            return ModelResponse(parts=[ToolCallPart(name, {})])
        assert isinstance(last, ToolReturnPart)
        if last.tool_name == "produce_text":
            stored.append(_decoded(last.content)["ref_id"])
            return ModelResponse(parts=[ToolCallPart("read_artifact", {"ref_id": stored[-1]})])
        if last.tool_name == "search_artifacts":
            searches.append(_decoded(last.content))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"value": 5})])

    return PydanticAdapter(FunctionModel(answer))


def _artifact_langchain(stored: list[str], searches: list[Any]) -> Any:
    """The same model on LangChain: tool results arrive as ToolMessages."""

    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from kedi.agent_adapter.adapters import LangChainAdapter

    def call(name: str, args: dict[str, Any]) -> ChatResult:
        reply = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": name}])
        return ChatResult(generations=[ChatGeneration(message=reply)])

    class Artifacts(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "artifacts"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self.bind(**{key: value for key, value in kwargs.items() if key == "stream"})

        def _generate(
            self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any
        ) -> ChatResult:
            last = messages[-1]
            if isinstance(last, HumanMessage):
                first = "Choose for 1 " in str(last.content)
                return call("produce_text" if first else "search_artifacts", {})
            assert isinstance(last, ToolMessage)
            if last.tool_call_id == "produce_text":
                stored.append(_decoded(last.content)["ref_id"])
                return call("read_artifact", {"ref_id": stored[-1]})
            if last.tool_call_id == "search_artifacts":
                searches.append(_decoded(last.content))
            return call("_OutputModel", {"value": 5})

    return LangChainAdapter(Artifacts())


@pytest.mark.parametrize(
    "make_agent", [_artifact_pydantic, _artifact_langchain], ids=["pydantic", "langchain"]
)
@pytest.mark.parametrize("explicit", [False, True], ids=["implicit", "explicit"])
def test_rows_own_their_tool_artifacts(explicit: bool, make_agent: Any) -> None:
    stored: list[str] = []
    searches: list[Any] = []
    prog = parse_program(ARTIFACT_PROGRAM)
    procedure = prog.procedures[-1]
    state = ConversationState() if explicit else None
    rt = compile_program(prog, agent=make_agent(stored, searches), conversation_state=state)
    metric = MetricFactory(rt).create_metric(prog.evals[0].metrics[0], procedure, "rows")
    try:
        rt.artifacts.artifactize(
            "caller only " * 40, policy=ArtifactPolicy.patch({"enabled": True, "threshold": 32})
        )
        before = rt.artifacts.search()
        assert len(before) == 1
        assert [metric(row, 5)[0] for row in (1, 2)] == [1.0, 1.0]
        assert len(stored) == 1
        # Row 2 sees neither row 1's tool result nor the caller's artifact.
        assert searches == [[]]
        assert rt.artifacts.search() == before
        if state is not None:
            assert state.snapshot() == ()
        # Outside a row, the program sees its own inventory again.
        assert rt._invoke_procedure(rt._root_procedures["pick"], (3,)) == 5
        assert searches[-1] == [before[0].model_dump(mode="json")]
    finally:
        asyncio.run(rt.aclose())
        if state is not None:
            state.close()


def test_a_row_deletes_the_artifacts_it_stored_on_disk(tmp_path: Path) -> None:
    store = tmp_path / "artifacts"
    store.mkdir()
    prog = parse_program(
        ARTIFACT_PROGRAM.replace(
            "  threshold: 32b\n", f"  threshold: 32b\n  store: file\n  path: {store}\n"
        )
    )
    stored: list[str] = []
    rt = compile_program(prog, agent=_artifact_pydantic(stored, []))
    metric = MetricFactory(rt).create_metric(prog.evals[0].metrics[0], prog.procedures[-1], "rows")
    try:
        assert metric(1, 5)[0] == 1.0
        assert len(stored) == 1
        # Nothing opens a row's session again, so nothing of it stays on disk.
        assert list(store.iterdir()) == []
        # An ordinary call keeps its stored artifacts, as before.
        assert rt._invoke_procedure(rt._root_procedures["pick"], (1,)) == 5
        assert len(list(store.iterdir())) == 1
    finally:
        asyncio.run(rt.aclose())


@pytest.mark.parametrize("explicit", [False, True], ids=["implicit", "explicit"])
def test_rows_keep_module_history_boundaries(tmp_path: Path, explicit: bool) -> None:
    seen: list[list[str]] = []

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts = [
            str(part.content)
            for message in messages
            for part in message.parts
            if isinstance(part, UserPromptPart)
        ]
        seen.append(prompts)
        field = "a" if "Private" in prompts[-1] else "value"
        reply = "done" if len(prompts) == 1 else "shared"
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {field: reply})])

    (tmp_path / "helpers.kedi").write_text(
        """
> export:
  helper
> history: enabled
@helper(x: str) -> str:
  >> Private <x> [a]
  = <a>
"""
    )
    prog = parse_program(
        """
> import: helpers
> history: enabled
@pick(x: str) -> str:
  [v] = `helper(x)`
  >> Choose for <v> [value]
  = <value>
@eval: pick:
  > data: rows:
    = `[]`
  > metric: exact(rows):
    = `(pick(rows) == expected, None)`
""",
        source_path=str(tmp_path / "main.kedi"),
    )
    procedure = prog.procedures[0]
    state = ConversationState() if explicit else None
    rt = compile_program(
        prog, adapter=PydanticAdapter(FunctionModel(answer)), conversation_state=state
    )
    metric = MetricFactory(rt).create_metric(prog.evals[0].metrics[0], procedure, "rows")
    # Modules with their own history stay apart; a shared conversation stays shared.
    row = ("same", "shared" if explicit else "done")
    parent = ConversationState()
    try:
        with session_conversation(parent):
            scores = [metric(*row)[0] for _ in range(3)]
        assert scores == [1.0, 1.0, 1.0], seen
        assert parent.snapshot() == ()
        assert seen == seen[:2] * 3
    finally:
        parent.close()
        asyncio.run(rt.aclose())
        if state is not None:
            state.close()


def test_rows_in_parallel_threads_keep_their_own_history() -> None:
    prog = parse_program(
        ASK
        + """
@eval: ask:
  > data: rows:
    = `[]`
  > metric: own_history(rows):
    = `(ask(rows), ask(rows)) == (1, 2)`
"""
    )
    rt = compile_program(prog, adapter=_counting_pydantic())
    metric = MetricFactory(rt).create_metric(prog.evals[0].metrics[0], prog.procedures[0], "rows")
    start = threading.Barrier(4)
    scores: list[float] = []

    def evaluate(row: str) -> None:
        start.wait()
        scores.append(metric(row, None)[0])

    threads = [threading.Thread(target=evaluate, args=(name,)) for name in "abcd"]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert scores == [1.0] * 4
    finally:
        asyncio.run(rt.aclose())


def test_a_row_closes_its_state_when_it_fails() -> None:
    rt = compile_program(parse_program(ASK), adapter=_counting_pydantic())
    base = rt.artifacts
    try:
        with pytest.raises(RuntimeError, match="row failed"), evaluation_row() as row:
            assert rt._invoke_procedure(rt._root_procedures["ask"], ("a",)) == 1
            inside = rt.artifacts
            conversation = row.conversation(rt, base)
            assert conversation.artifacts is inside and len(conversation.snapshot()) == 2
            raise RuntimeError("row failed")
        assert inside is not base
        assert inside._closed
        assert conversation._closed
        assert rt.artifacts is base and not base._closed
        # The program's own history did not record the row's turn.
        assert rt._invoke_procedure(rt._root_procedures["ask"], ("b",)) == 1
    finally:
        asyncio.run(rt.aclose())
