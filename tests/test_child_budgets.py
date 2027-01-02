"""A subagent's run and a served program's turn have limits of Kedi's own, and a written
``> budget:`` stands in for them as it does for any other call (#507)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kedi import SubagentUsageLimits
from kedi.a2a.runtime import prepare_a2a_program
from kedi.agent_adapter.adapters.langchain import LangChainAdapter
from kedi.agent_adapter.adapters.pydantic import PydanticAdapter
from kedi.engine import SequentialEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.run_budget import RunBudgetExceeded

Step = str | list[tuple[str, dict[str, Any]]]
TOOL = "@look(page: int) -> str:\n  > tool:\n      risk: read_only\n  = more\n\n"
PROGRAM = (
    TOOL
    + """> profile: worker:
    ###
    Looks.
    ###
    > use: look
    > approval: allow
{child}
> profile: boss:
    > subagent: worker

{program}
> use: boss
[x] << go
= <x>
"""
)


class Model:
    """The boss delegates once. Who has no delegate tool looks for ``turns`` turns, then answers."""

    def __init__(self, turns: int, *, at_once: int = 1) -> None:
        self.turns = turns
        self.at_once = at_once
        self.delegated = False
        self.asked = 0

    def step(self, tools: list[str]) -> Step:
        if "delegate_task" in tools:
            if self.delegated:
                return "boss done"
            self.delegated = True
            return [("delegate_task", {"subagent": "worker", "task": "look"})]
        self.asked += 1
        if self.asked <= self.turns:
            pages = range(self.asked * 100, self.asked * 100 + self.at_once)
            return [("look", {"page": page}) for page in pages]
        answer = next((name for name in tools if name.startswith("final")), None)
        return "seen" if answer is None else [(answer, {"city": "Paris"})]

    def pydantic(self, _messages: Any, info: Any) -> ModelResponse:
        step = self.step([tool.name for tool in [*info.function_tools, *info.output_tools]])
        if isinstance(step, str):
            return ModelResponse(parts=[TextPart(step)])
        return ModelResponse(parts=[ToolCallPart(name, arguments) for name, arguments in step])


class Chat(BaseChatModel):
    script: Any
    tools: Any = ()

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_: Any) -> Chat:
        return Chat(script=self.script, tools=[getattr(tool, "name", "") for tool in tools])

    def _generate(self, *_: Any, **__: Any) -> ChatResult:
        step = self.script.step(list(self.tools))
        calls = [] if isinstance(step, str) else step
        message = AIMessage(
            step if isinstance(step, str) else "",
            tool_calls=[
                {"name": name, "args": arguments, "id": f"{self.script.asked}-{index}"}
                for index, (name, arguments) in enumerate(calls)
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture(params=["pydantic", "langchain"])
def framework(request: pytest.FixtureRequest) -> Iterator[str]:
    yield request.param


def adapter_of(framework: str, model: Model) -> Any:
    if framework == "pydantic":
        return PydanticAdapter(FunctionModel(model.pydantic))
    return LangChainAdapter(Chat(script=model))


def run(framework: str, model: Model, *, child: str = "", program: str = "", **options: Any) -> Any:
    runtime = compile_program(
        parse_program(PROGRAM.format(child=child, program=program)),
        engine=SequentialEngine(),
        agent=adapter_of(framework, model),
        **options,
    )
    try:
        return runtime.run_main()
    finally:
        runtime.artifacts.close()


def written(indent: int, **limits: int) -> str:
    lines = [f"{name}: {value}" for name, value in limits.items()]
    return "\n".join([" " * indent + "> budget:", *(" " * (indent + 4) + line for line in lines)])


def test_a_child_has_limits_of_kedis_own_and_the_error_names_the_setting(framework: str) -> None:
    model = Model(turns=12)
    with pytest.raises(KediExecutionError, match=r"8 model requests\. `request_limit` in `> bud"):
        run(framework, model)
    assert model.asked == 8

    with pytest.raises(KediExecutionError, match=r"16 tool calls\. `tool_attempt_limit` in `> b"):
        run(framework, Model(turns=4, at_once=5))


@pytest.mark.parametrize("place", ["child", "program"])
def test_a_written_budget_stands_in_for_the_limits_of_a_child(framework: str, place: str) -> None:
    model = Model(turns=20)
    budget = written(
        4 if place == "child" else 0,
        request_limit=60 if place == "program" else 40,
        tool_attempt_limit=40,
    )
    assert run(framework, model, **{place: budget}) == "boss done"
    assert model.asked == 21


def test_each_limit_is_replaced_by_its_own_setting(framework: str) -> None:
    with pytest.raises(KediExecutionError, match=r"16 tool calls\. `tool_attempt_limit`"):
        run(framework, Model(turns=20), child=written(4, request_limit=40))
    with pytest.raises(KediExecutionError, match=r"8 model requests\. `request_limit`"):
        run(framework, Model(turns=12), child=written(4, tool_attempt_limit=40))


def test_a_lower_budget_holds_too(framework: str) -> None:
    model = Model(turns=12)
    with pytest.raises(KediExecutionError) as stopped:
        run(framework, model, child=written(4, request_limit=3))
    assert "request budget exhausted (limit 3, consumed 3)" in str(stopped.value)
    assert model.asked == 3


def test_the_limits_of_a_host_hold_next_to_a_budget(framework: str) -> None:
    model = Model(turns=12)
    with pytest.raises(KediExecutionError, match="request_limit of 5"):
        run(
            framework,
            model,
            child=written(4, request_limit=40),
            subagent_usage_limits=SubagentUsageLimits(request_limit=5),
        )
    assert model.asked == 5


def test_the_call_that_started_a_child_counts_its_requests(framework: str) -> None:
    """The child's budget is its own: the ``<<`` around it keeps its 128."""
    budget = written(4, request_limit=200, tool_attempt_limit=200)
    with pytest.raises(KediExecutionError, match=r"more than the limit of 128\. `request_limit`"):
        run(framework, Model(turns=140), child=budget)


SERVED = (
    TOOL
    + "> profile: lead:\n    > use: look\n    > approval: allow\n{budget}\n> export:\n    lead\n"
)
CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


@pytest.mark.parametrize("schema", [None, CITY])
def test_a_served_turn_has_the_same_limits_and_the_same_way_out(
    framework: str, schema: dict[str, Any] | None, tmp_path: Path
) -> None:
    def serve(model: Model, budget: str) -> Any:
        path = tmp_path / "lead.kedi"
        path.write_text(SERVED.format(budget=budget))
        served = prepare_a2a_program(
            path, entry="lead", model="scripted", adapter=adapter_of(framework, model)
        )

        async def turn() -> Any:
            try:
                return await served.invoke(
                    principal="p", context_id="c", prompt="go", output_schema=schema
                )
            finally:
                await served.aclose()

        return asyncio.run(turn())

    model = Model(turns=12)
    with pytest.raises(Exception, match=r"8 model requests\. `request_limit` in `> budget:`"):
        serve(model, "")
    assert model.asked == 8

    answer = serve(Model(turns=12), written(4, request_limit=40))
    assert answer == ("seen" if schema is None else {"city": "Paris"})

    with pytest.raises(RunBudgetExceeded, match="limit 10"):
        serve(Model(turns=12), written(4, request_limit=10))
