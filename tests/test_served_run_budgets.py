"""A served profile's turn is a root invocation: its `> budget:` holds, and its request is observed."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.a2a.runtime import prepare_a2a_program
from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.agent_adapter.request.context import observe_requests
from kedi.agent_adapter.request.models import RenderedRequest
from kedi.lang import compile_program, parse_program
from kedi.run_budget import RunBudgetExceeded

SOURCE = """@lookup(city: str) -> str:
  > tool:
    risk: read_only
  = facts about <city>
> profile: lead:
    > agent: pydantic
    > instructions: Answer in one sentence.
    > use: lookup
{budget}
> export:
    lead
"""
ONE_REQUEST = "    > budget:\n        request_limit: 1\n"


def _model(calls: list[str]) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        calls.append("model")
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("lookup", {"city": "Paris"})])
        if info.output_tools:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"city": "Paris"})])
        return ModelResponse(parts=[TextPart("Paris has facts.")])

    return FunctionModel(respond)


def _served(tmp_path: Path, budget: str, calls: list[str]) -> Any:
    path = tmp_path / "served.kedi"
    path.write_text(SOURCE.format(budget=budget))
    return prepare_a2a_program(
        path, entry="lead", model="scripted", adapter=PydanticAdapter(_model(calls))
    )


def _invoke(served: Any, output_schema: dict[str, Any] | None = None) -> Any:
    async def run() -> Any:
        try:
            return await served.invoke(
                principal="p",
                context_id="c",
                prompt="Tell me about Paris",
                output_schema=output_schema,
            )
        finally:
            await served.aclose()

    return asyncio.run(run())


def test_a_served_turn_keeps_the_profile_budget(tmp_path: Path) -> None:
    calls: list[str] = []

    with pytest.raises(RunBudgetExceeded):
        _invoke(_served(tmp_path, ONE_REQUEST, calls))

    assert calls == ["model"]


def test_a_served_turn_reports_the_request_its_model_receives(tmp_path: Path) -> None:
    calls: list[str] = []
    served = _served(tmp_path, "", calls)
    rendered: list[RenderedRequest] = []

    with observe_requests(rendered.append):
        assert _invoke(served) == "Paris has facts."

    [request] = rendered
    assert request.user == "Tell me about Paris"
    assert request.system == served.profile.system
    assert "Answer in one sentence." in (request.system or "")
    assert [tool.name for tool in request.tools][:1] == ["lookup"]
    assert request.output_json_schema is None


def test_a_served_structured_turn_reports_its_schema(tmp_path: Path) -> None:
    calls: list[str] = []
    served = _served(tmp_path, "", calls)
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    rendered: list[RenderedRequest] = []

    with observe_requests(rendered.append):
        assert _invoke(served, schema) == {"city": "Paris"}

    [request] = rendered
    assert request.output_json_schema is not None
    assert request.output_json_schema["properties"]["city"] == {"type": "string"}


def test_a_bound_surface_keeps_the_profile_budget_for_a_native_run() -> None:
    calls: list[str] = []
    runtime = compile_program(
        parse_program(SOURCE.format(budget=ONE_REQUEST).replace("> export:\n    lead\n", "")),
        adapter=PydanticAdapter(_model(calls)),
    )
    profile = runtime._evaluate_profile_definition(runtime._profile_registry["lead"])
    surface = runtime.bind_agent(profile=profile)

    async def run() -> None:
        with surface.run_scope():
            await cast(Any, surface.agent).run("Tell me about Paris")

    try:
        with pytest.raises(RunBudgetExceeded):
            asyncio.run(run())
    finally:
        surface.close()
        asyncio.run(runtime.aclose())
    assert calls == ["model"]


def test_a_served_turn_reports_the_prompt_its_hook_edited(tmp_path: Path) -> None:
    received: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        received.append(str(messages[-1].parts[-1].content))
        return ModelResponse(parts=[TextPart("ok")])

    path = tmp_path / "served.kedi"
    path.write_text(
        "```\nfrom kedi import UserPromptSubmitDecision\n\n"
        "def edit_prompt(event):\n    return UserPromptSubmitDecision.edit(event.content.upper())\n```\n"
        "> profile: lead:\n    > agent: pydantic\n    > hooks:\n        user_prompt_submit: `edit_prompt`\n"
        "> export:\n    lead\n"
    )
    served = prepare_a2a_program(
        path, entry="lead", model="scripted", adapter=PydanticAdapter(FunctionModel(respond))
    )
    rendered: list[RenderedRequest] = []

    with observe_requests(rendered.append):
        _invoke(served)

    # The hook runs once, before the request is reported: observers see what the model got.
    assert received == ["TELL ME ABOUT PARIS"]
    assert [request.user for request in rendered] == ["TELL ME ABOUT PARIS"]


def test_a_served_profile_whose_budget_its_adapter_cannot_keep_fails_at_startup(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from kedi.errors import KediExecutionError

    class Unbudgeted(PydanticAdapter):
        capabilities = replace(PydanticAdapter.capabilities, supports_request_budget=False)

    path = tmp_path / "served.kedi"
    path.write_text(SOURCE.format(budget=ONE_REQUEST))

    with pytest.raises(KediExecutionError, match="cannot enforce request run budget"):
        prepare_a2a_program(path, entry="lead", model="scripted", adapter=Unbudgeted(_model([])))


def test_a_delegated_child_reports_the_prompt_its_hook_edited() -> None:
    received: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names = [tool.name for tool in info.function_tools]
        if "delegate_task" in names:
            delegated = any(
                getattr(part, "tool_name", "") == "delegate_task"
                for message in messages
                for part in getattr(message, "parts", [])
            )
            if delegated:
                return ModelResponse(parts=[TextPart("done")])
            return ModelResponse(
                parts=[ToolCallPart("delegate_task", {"subagent": "helper", "task": "check this"})]
            )
        received.append(str(messages[-1].parts[-1].content))
        return ModelResponse(parts=[TextPart("fine")])

    source = (
        "```\nfrom kedi import UserPromptSubmitDecision\n\n"
        "def shout(event):\n    return UserPromptSubmitDecision.edit(event.content.upper())\n```\n"
        "> profile: helper:\n    > agent: pydantic\n    > hooks:\n        user_prompt_submit: `shout`\n"
        "> profile: lead:\n    > agent: pydantic\n    > subagent: helper\n"
        "> use: lead\n[a] << ask the helper\n= <a>\n"
    )
    runtime = compile_program(
        parse_program(source), adapter=PydanticAdapter(FunctionModel(respond))
    )
    rendered: list[RenderedRequest] = []
    try:
        with observe_requests(rendered.append):
            runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())

    assert received == ["CHECK THIS"]
    assert [request.user for request in rendered] == ["ask the helper", "CHECK THIS"]
