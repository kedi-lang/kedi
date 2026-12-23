"""A model request made by a tool, hook or guard of a running turn is a call of its own.

It runs in the context of that turn, and took over what belonged to it: its conversation (a
stateless request read the turn's history, and could overwrite it; a guard's judge rated its subject
after reading the whole conversation), its session (the request waited for the turn, and the turn
for its tool), and the inbox of a run with subagents (the request waited for the tool that made it,
until a timeout failed the run). It also lost the tools of its own procedure, waited for a thread
that such tools held, and was counted again for the turn around it."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextvars import copy_context
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.request.budget import (
    ModelRequestBudgetLimits,
    use_model_request_budget_limits,
)
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program

ASKS = "@note(x: str) -> str:\n  > tool:\n      risk: read_only\n{setting}  [hi] << Say hi\n  = {result}\n"
TURNS = "> use: note\n[a] << First\n[b] << Use the tool\n[c] << Third\n= <b>\n"
DEADLINE = 20


class Model:
    """Answers each request with its last prompt, after it called the tool the prompt asks for.
    ``seen``: what each request held, as the user prompts and answers in it; ``offered``: the tools
    it offered."""

    def __init__(self, delegate: Callable[[list[Any]], list[ToolCallPart]] | None = None) -> None:
        self.seen: list[list[str]] = []
        self.offered: list[set[str]] = []
        self._delegate = delegate

    def pydantic(self) -> PydanticAdapter:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            parts = [part for message in messages for part in message.parts]
            texts = [
                str(part.content) for part in parts if part.part_kind in ("user-prompt", "text")
            ]
            returned = parts[-1].part_kind == "tool-return"
            self.seen.append(texts)
            self.offered.append({tool.name for tool in info.function_tools})
            if info.output_tools:  # a judge asks for its verdict
                verdict = {"verdict": True, "reason": "fine"}
                return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, verdict)])
            if "Delegate" in texts[-1] and self._delegate is not None:
                calls = self._delegate([p for p in parts if p.part_kind == "tool-return"])
                if calls:
                    return ModelResponse(parts=calls)
            if "Use the tool" in texts[-1] and not returned:
                return ModelResponse(parts=[ToolCallPart("note", {"x": "a"})])
            return ModelResponse(parts=[TextPart(f"re {texts[-1]}")])

        return PydanticAdapter(FunctionModel(respond))

    def langchain(self) -> LangChainAdapter:
        model = self

        class Scripted(BaseChatModel):
            @property
            def _llm_type(self) -> str:
                return "scripted"

            def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
                return self

            def _generate(
                self,
                messages: list[BaseMessage],
                stop: Any = None,
                run_manager: Any = None,
                **_: Any,
            ) -> ChatResult:
                texts = [str(m.text) for m in messages if m.type in ("human", "ai") and m.text]
                model.seen.append(texts)
                message = AIMessage(f"re {texts[-1]}")
                if "Use the tool" in texts[-1] and messages[-1].type != "tool":
                    call = {"name": "note", "args": {"x": "a"}, "id": f"c{len(model.seen)}"}
                    message = AIMessage("", tool_calls=[call])
                return ChatResult(generations=[ChatGeneration(message=message)])

        return LangChainAdapter(Scripted())


def run(source: str, adapter: Any) -> Any:
    """The program's result or error; a program that hangs fails the test."""
    ended: list[Any] = []

    def main() -> None:
        try:
            ended.append(compile_program(parse_program(source), agent=adapter).run_main())
        except Exception as error:  # noqa: BLE001 - handed to the test
            ended.append(error)

    thread = threading.Thread(target=copy_context().run, args=(main,), daemon=True)
    thread.start()
    thread.join(DEADLINE)
    assert ended, "the program hangs"
    return ended[0]


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
@pytest.mark.parametrize("read", [True, False])
@pytest.mark.parametrize("setting", ["  > history: disabled\n", ""])
def test_a_stateless_request_of_a_tool_keeps_out_of_the_turns_conversation(
    backend: str, read: bool, setting: str
) -> None:
    model = Model()
    procedure = ASKS.format(setting=setting, result="noted <hi>" if read else "noted")
    enabled = "> history: enabled\n"
    # Disabled inside the procedure, or a procedure from before the program enabled it.
    source = enabled + procedure if setting else procedure + enabled

    result = run(source + TURNS, getattr(model, backend)())

    assert result == "re Use the tool", model.seen
    assert ["Say hi"] in model.seen
    turns = [texts for texts in model.seen if texts != ["Say hi"]]
    assert turns[-1] == ["First", "re First", "Use the tool", "re Use the tool", "Third"]


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
def test_a_tools_request_in_the_turns_own_conversation_is_an_error(backend: str) -> None:
    """It would wait for the turn, and the turn for the tool: the program hung."""
    source = "> history: enabled\n" + ASKS.format(setting="", result="noted <hi>") + TURNS

    error = run(source, getattr(Model(), backend)())

    assert isinstance(error, KediExecutionError)
    assert "nested turns on the same conversation are not supported" in str(error)
    assert "`> history: disabled`" in str(error) and "in raw invoke hi" in str(error)


@pytest.mark.parametrize("setting", ["  > history: disabled\n", ""])
def test_a_tool_of_a_sessions_turn_can_ask_a_model(setting: str) -> None:
    """The session's conversation is its turn's, whatever `> history:` says; a request its tool
    makes is not a turn of the session."""
    model = Model()
    source = (
        ASKS.format(setting=setting, result="noted <hi>")
        + "> profile: helper:\n  > use: note\n> session [chat]: helper:\n  >> Use the tool\n"
        "> loop [event]: `chat`:\n  > if: `event.kind in ('turn_complete', 'error')`:\n"
        "    > close: chat\n> close [ended]: chat\n= `ended.text`\n"
    )

    assert run(source, model.pydantic()) == "re Use the tool", model.seen
    assert ["Say hi"] in model.seen


@pytest.mark.parametrize("event", ["post_tool_use", "output"])
def test_a_guards_judge_reads_its_subject_and_not_the_turns_conversation(event: str) -> None:
    model = Model()
    source = (
        "> judge: polite:\n    > question: Is the subject polite?\n    > verdict: bool\n\n"
        "@note(x: str) -> str:\n  > tool:\n      risk: read_only\n  = noted\n\n"
        f"> history: enabled\n> guards:\n    {event}: polite\n"
    )

    assert run(source + TURNS, model.pydantic()) == "re Use the tool", model.seen
    judged = [texts for texts in model.seen if "<attachments>" in texts[-1]]
    assert judged and all(len(texts) == 1 for texts in judged), judged


HELPER = "> profile: helper:\n    > agent: pydantic\n    > use: note\n\n"
BOSS = "> profile: boss:\n    > agent: pydantic\n    > use: note\n    > subagent: helper\n\n> use: boss\n"


def test_a_tool_of_a_run_with_subagents_can_ask_a_model() -> None:
    model = Model()
    source = ASKS.format(setting="", result="noted <hi>") + HELPER + BOSS

    assert run(source + "[a] << Use the tool\n= <a>\n", model.pydantic()) == "re Use the tool"
    assert ["Say hi"] in model.seen


def test_a_tool_of_a_subagent_can_ask_a_model_outside_the_subagents_conversation() -> None:
    def delegate(returns: list[Any]) -> list[ToolCallPart]:
        if not returns:
            return [ToolCallPart("delegate_task", {"subagent": "helper", "task": "First"})]
        if len(returns) == 1:
            again = {"run_id": returns[0].content["run_id"], "task": "Use the tool"}
            return [ToolCallPart("continue_subagent", again)]
        return []

    model = Model(delegate)
    source = ASKS.format(setting="", result="noted <hi>") + HELPER + BOSS

    result = run(source + "[a] << Delegate this\n= <a>\n", model.pydantic())

    assert result == "re Delegate this", model.seen
    assert ["First", "re First", "Use the tool"] in model.seen  # the subagent goes on
    asked = model.seen.index(["Say hi"])  # its tool's request does not
    helper = model.seen.index(["First", "re First", "Use the tool"])
    assert "send_parent_message" in model.offered[helper]
    assert "send_parent_message" not in model.offered[asked]  # it is not the parent's child


AUDITS = """\
@look(site: str) -> str:
  > tool:
      risk: read_only
  = `site + " is fine"`
@audit(site: str) -> str:
  > tool:
      risk: read_only
  > use: look
  [answer] << Look
  = <answer>
> use: audit
[all] << Audit
= <all>
"""


class Auditor:
    """Calls ``audit`` for ``sites`` sites in one answer, and ``look`` once in each audit."""

    def __init__(self, sites: int) -> None:
        self.sites = sites
        self.offered: list[list[str]] = []

    def answer(self, tools: list[str], returned: bool) -> list[tuple[str, str]]:
        self.offered.append([tool for tool in tools if tool in ("audit", "look")])
        if returned:
            return []
        return (
            [("audit", f"s{i}") for i in range(self.sites)] if "audit" in tools else [("look", "x")]
        )

    def pydantic(self) -> PydanticAdapter:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returned = messages[-1].parts[-1].part_kind == "tool-return"
            calls = self.answer([tool.name for tool in info.function_tools], returned)
            return ModelResponse(
                parts=[ToolCallPart(name, {"site": site}) for name, site in calls]
                or [TextPart("done")]
            )

        return PydanticAdapter(FunctionModel(respond))

    def langchain(self) -> LangChainAdapter:
        auditor = self

        class Scripted(BaseChatModel):
            tools: list[str] = []

            @property
            def _llm_type(self) -> str:
                return "scripted"

            def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
                return self.model_copy(update={"tools": [tool.name for tool in tools]})

            def _generate(
                self,
                messages: list[BaseMessage],
                stop: Any = None,
                run_manager: Any = None,
                **_: Any,
            ) -> ChatResult:
                calls = auditor.answer(self.tools, messages[-1].type == "tool")
                message = AIMessage(
                    "" if calls else "done",
                    tool_calls=[
                        {"name": name, "args": {"site": site}, "id": f"{name}-{site}"}
                        for name, site in calls
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=message)])

        return LangChainAdapter(Scripted())


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
def test_a_tools_request_is_offered_the_tools_of_its_own_procedure(backend: str) -> None:
    auditor = Auditor(1)

    assert run(AUDITS, getattr(auditor, backend)()) == "done"
    assert auditor.offered == [["audit"], ["look"], ["look"], ["audit"]]


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
def test_many_tools_of_one_answer_can_ask_a_model_with_tools_at_once(backend: str) -> None:
    """They held every thread of the framework's pool (40 on Pydantic AI, the processors and four
    on LangChain), and the tools of their requests waited for one: the program hung."""
    with use_model_request_budget_limits(ModelRequestBudgetLimits(request_limit=1_000)):
        assert run(AUDITS, getattr(Auditor(45), backend)()) == "done"


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
def test_a_tools_request_counts_once_for_the_limit_of_the_run(backend: str) -> None:
    requests = 2 + 5 * 2
    for limit, ends in ((requests, True), (requests - 1, False)):
        with use_model_request_budget_limits(ModelRequestBudgetLimits(request_limit=limit)):
            result = run(AUDITS, getattr(Auditor(5), backend)())
        assert (result == "done") is ends, result
