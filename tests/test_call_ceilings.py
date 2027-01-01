"""Kedi's own ceilings hold for one call, and a written ``> budget:`` stands in for them (#496,
item 10)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from kedi.agent_adapter.adapters.langchain import LangChainAdapter
from kedi.agent_adapter.adapters.pydantic import PydanticAdapter
from kedi.agent_adapter.request import budget
from kedi.agent_adapter.request.budget import (
    ModelRequestBudgetLimits,
    use_model_request_budget_limits,
)
from kedi.engine import SequentialEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.run_budget import RunBudget, RunBudgetExceeded

READS = 100
"""The input tokens that each request reads, of which a tenth came from the provider's cache."""


class Model:
    """Answers at once, or calls the tool each time if it has one."""

    def __init__(self, *, told: bool = True) -> None:
        self.asked = 0
        self.told = told

    def pydantic(self, _messages: Any, info: Any) -> ModelResponse:
        self.asked += 1
        tools = [tool.name for tool in info.function_tools if tool.name == "look"]
        part = ToolCallPart("look", {"page": self.asked}) if tools else TextPart("ok")
        usage = RequestUsage(input_tokens=READS, cache_read_tokens=READS // 10, output_tokens=1)
        untold = RequestUsage(unmeasured_requests=1)
        return ModelResponse(parts=[part], usage=usage if self.told else untold)


class Chat(BaseChatModel):
    script: Any
    calls: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_: Any) -> Chat:
        return Chat(script=self.script, calls=any(tool.name == "look" for tool in tools))

    def _generate(self, *_: Any, **__: Any) -> ChatResult:
        self.script.asked += 1
        call = {"name": "look", "args": {"page": self.script.asked}, "id": str(self.script.asked)}
        usage: Any = {
            "input_tokens": READS,
            "output_tokens": 1,
            "total_tokens": READS + 1,
            "input_token_details": {"cache_read": READS // 10},
        }
        message = AIMessage(
            "" if self.calls else "ok",
            tool_calls=[call] if self.calls else [],
            usage_metadata=usage if self.script.told else None,
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture(params=["pydantic", "langchain"])
def framework(request: pytest.FixtureRequest) -> Iterator[str]:
    yield request.param


def run(source: str, framework: str, model: Model, *, mode: str = "adapter", **options: Any) -> Any:
    adapter: Any = (
        PydanticAdapter(FunctionModel(model.pydantic))
        if framework == "pydantic"
        else LangChainAdapter(Chat(script=model))
    )
    program = parse_program(source)
    runtime = compile_program(program, engine=SequentialEngine(), **{mode: adapter}, **options)
    try:
        return runtime.run_main()
    finally:
        runtime.artifacts.close()


LOOP = "> loop [i]: `range({rows})`:\n  [x] << customer <i>\n= done\n"
ENDLESS = """@look(page: int) -> str:
  > tool:
      risk: read_only
  = more

> approval: allow
> use: look
[x] << read on
= <x>
"""


@pytest.mark.parametrize("mode", ["adapter", "agent"])
def test_a_long_list_is_no_reason_to_stop(framework: str, mode: str) -> None:
    model = Model()
    assert run(LOOP.format(rows=140), framework, model, mode=mode) == "done"
    assert model.asked == 140


def test_a_call_that_never_ends_stops_and_names_the_setting(framework: str) -> None:
    model = Model()
    with pytest.raises(KediExecutionError, match=r"50 model requests.*`request_limit`"):
        run(ENDLESS, framework, model, mode="agent")
    assert model.asked == 50


@pytest.mark.parametrize("limit", [3, 70])
def test_a_written_limit_stands_in_for_the_default(framework: str, limit: int) -> None:
    model = Model()
    with pytest.raises(KediExecutionError) as stopped:
        run(f"> budget:\n  request_limit: {limit}\n{ENDLESS}", framework, model, mode="agent")
    assert isinstance(_cause(stopped.value), RunBudgetExceeded)
    assert model.asked == limit


def test_what_a_tool_asks_counts_for_the_call_around_it(
    framework: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(budget, "_DEFAULT_REQUEST_LIMIT", 4)
    source = ENDLESS.replace("  = more\n", "  [y] << page <page>\n  = <y>\n")
    model = Model()
    with pytest.raises(KediExecutionError, match="request limit of 4 would be exceeded"):
        run(source, framework, model, mode="agent")


def test_the_limits_of_a_host_hold_for_the_whole_run(framework: str) -> None:
    model = Model()
    with (
        use_model_request_budget_limits(ModelRequestBudgetLimits(request_limit=5)),
        pytest.raises(KediExecutionError, match="request limit of 5 would be exceeded"),
    ):
        run(LOOP.format(rows=9), framework, model)
    assert model.asked == 5


@pytest.mark.parametrize("mode", ["adapter", "agent"])
def test_the_input_tokens_of_a_run_can_be_limited(framework: str, mode: str) -> None:
    """A request reads 90 tokens that were not cached, so the third one crosses the 200."""
    model = Model()
    with pytest.raises(
        KediExecutionError, match=r"input_token budget exhausted \(limit 200, .*270"
    ):
        run(
            f"> budget:\n  input_token_limit: 200\n{LOOP.format(rows=9)}",
            framework,
            model,
            mode=mode,
        )
    assert model.asked == 3


def test_the_tokens_of_one_agent_call_can_be_limited(framework: str) -> None:
    model = Model()
    with pytest.raises(KediExecutionError, match="input_token budget exhausted"):
        run(f"> budget:\n  input_token_limit: 100\n{ENDLESS}", framework, model, mode="agent")
    assert model.asked == 2


def test_a_scope_inside_can_only_narrow_the_tokens(framework: str) -> None:
    source = (
        "@ask(n: int) -> str:\n  > budget:\n      input_token_limit: 1000\n  [x] << <n>\n  = <x>\n\n"
        "> budget:\n  input_token_limit: 100\n> loop [i]: `range(5)`:\n  `ask(i)`\n= done\n"
    )
    model = Model()
    with pytest.raises(KediExecutionError, match="input_token budget exhausted"):
        run(source, framework, model)
    assert model.asked == 2


def test_no_tokens_are_left_for_the_first_request_of_a_zero_budget(framework: str) -> None:
    model = Model()
    with pytest.raises(KediExecutionError, match="input_token budget exhausted"):
        run("[x] << one\n= <x>\n", framework, model, run_budget=RunBudget(input_token_limit=0))
    assert model.asked == 0


def test_a_token_budget_stops_where_the_provider_does_not_say_what_was_read(framework: str) -> None:
    model = Model(told=False)
    with pytest.raises(KediExecutionError, match="the provider did not say how many tokens"):
        run(f"> budget:\n  input_token_limit: 200\n{LOOP.format(rows=9)}", framework, model)
    assert model.asked == 1


def _cause(error: KediExecutionError) -> BaseException | None:
    found: BaseException | None = error
    while isinstance(found, KediExecutionError) and not isinstance(found, RunBudgetExceeded):
        found = found.original or found.__cause__
    return found
