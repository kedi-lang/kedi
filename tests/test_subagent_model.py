"""The model a subagent runs on: its own, or its caller's when it names neither model nor agent."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.agent_adapter.adapters.langchain import LangChainAdapter
from kedi.agent_adapter.conformance.endpoint import RecordingEndpoint, Script
from kedi.agent_profile import A2AConnection, AgentProfile
from kedi.agent_profile.scope import block_agent_profile_scope
from kedi.lang import compile_program, parse_program

LEAD = """> model: openai/main
> effort: low
> settings:
    max_tokens: 77
    temperature: 0.5
> approval: allow
> profile: helper:
    > instructions: I am the helper.
{child}> profile: lead:
    > subagent: helper
> use: lead
"""
DELEGATES = "[answer] << Ask the helper.\n= <answer>\n"
TASK = "> task [job]: helper:\n    >> Say hi.\n> await [done]: job\n= <`done.task_summary`>\n"


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[RecordingEndpoint]:
    with RecordingEndpoint() as recorded:
        monkeypatch.setenv("OPENAI_BASE_URL", f"{recorded.base_url}/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "none")
        recorded.script = Script(
            final="done",
            text=True,
            tool="delegate_task",
            arguments={"subagent": "helper", "task": "Say hi."},
        )
        yield recorded


def asked_by_helper(endpoint: RecordingEndpoint, source: str, adapter: Any) -> dict[str, Any]:
    """What the helper's requests said, which is the same in all of them."""
    compile_program(parse_program(source), agent=adapter).run_main()
    return helpers_request(endpoint)


def helpers_request(endpoint: RecordingEndpoint) -> dict[str, Any]:
    bodies = [
        {key: value for key, value in exchange.body.items() if key not in ("messages", "tools")}
        for exchange in endpoint.take()
        if "I am the helper." in str(exchange.body["messages"])
    ]
    assert bodies and all(body == bodies[0] for body in bodies)
    return bodies[0]


@pytest.mark.parametrize("calls", [DELEGATES, TASK], ids=["delegate", "task"])
@pytest.mark.parametrize("framework", [PydanticAdapter, LangChainAdapter])
def test_a_child_that_names_no_model_runs_on_its_callers(
    endpoint: RecordingEndpoint, framework: Any, calls: str
) -> None:
    asked = asked_by_helper(endpoint, LEAD.format(child="") + calls, framework("openai/default"))
    assert asked["model"] == "main"
    assert 77 in (asked.get("max_tokens"), asked.get("max_completion_tokens"))
    assert asked["temperature"] == 0.5


def test_a_child_that_python_starts_takes_the_model_of_the_block_it_is_started_in(
    endpoint: RecordingEndpoint,
) -> None:
    source = LEAD.format(child="").split("> approval", 1)[1]
    runtime = compile_program(
        parse_program(f"> approval{source}= done\n"), agent=PydanticAdapter("openai/default")
    )

    async def asks() -> str | None:
        async with runtime.subagents(parent="lead") as agents:
            job = await agents.start("helper", task="Say hi.")
            return (await job.wait()).task_summary

    with block_agent_profile_scope(AgentProfile(model="openai/main")):
        assert asyncio.run(asks()) == "done"
    assert helpers_request(endpoint)["model"] == "main"
    assert asyncio.run(asks()) == "done"
    assert helpers_request(endpoint)["model"] == "default"


def test_what_the_child_names_is_its_own(endpoint: RecordingEndpoint) -> None:
    child = "    > effort: high\n    > settings:\n        temperature: 0.1\n"
    asked = asked_by_helper(
        endpoint, LEAD.format(child=child) + DELEGATES, LangChainAdapter("openai/default")
    )
    assert (asked["model"], asked["reasoning_effort"], asked["temperature"]) == (
        "main",
        "high",
        0.1,
    )


@pytest.mark.parametrize(
    ("child", "model"),
    [("    > model: openai/own\n", "own"), ("    > agent: pydantic\n", "default")],
    ids=["a model", "an agent"],
)
def test_a_child_that_names_a_model_or_an_agent_takes_nothing(
    endpoint: RecordingEndpoint, child: str, model: str
) -> None:
    asked = asked_by_helper(
        endpoint, LEAD.format(child=child) + DELEGATES, PydanticAdapter("openai/default")
    )
    assert asked["model"] == model
    assert not asked.keys() & {"temperature", "max_tokens", "max_completion_tokens"}


def test_the_child_falls_back_like_its_caller_unless_it_names_a_fallback() -> None:
    caller = AgentProfile(model="openai/main", fallback_models=("openai/spare",))
    assert AgentProfile().called_by(caller).fallback_models == ("openai/spare",)
    own = AgentProfile(fallback_models=("openai/other",)).called_by(caller)
    assert (own.model, own.fallback_models) == ("openai/main", ("openai/other",))


def test_the_callers_tool_choice_is_not_its_childs(endpoint: RecordingEndpoint) -> None:
    source = LEAD.format(child="").replace("    temperature: 0.5\n", "    tool_choice: required\n")
    asked = asked_by_helper(endpoint, source + TASK, LangChainAdapter("openai/default"))
    assert asked["model"] == "main"
    assert "tool_choice" not in asked


def test_a_childs_child_takes_what_the_child_took() -> None:
    limits: dict[str, Any] = {}

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        who = next(name for name in ("clerk", "helper", "lead") if name in str(info.instructions))
        limits[who] = (info.model_settings or {}).get("max_tokens")
        child = {"lead": "helper", "helper": "clerk"}.get(who)
        if child is None or len(messages) > 1:
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(
            parts=[ToolCallPart("delegate_task", {"subagent": child, "task": "Say hi."})]
        )

    source = """> settings:
    max_tokens: 77
> approval: allow
> profile: clerk:
    > instructions: clerk
> profile: helper:
    > instructions: helper
    > subagent: clerk
> profile: lead:
    > instructions: lead
    > subagent: helper
> use: lead
[answer] << Ask.
= <answer>
"""
    adapter = PydanticAdapter(FunctionModel(answer))
    assert compile_program(parse_program(source), agent=adapter).run_main() == "done"
    assert limits == {"lead": 77, "helper": 77, "clerk": 77}


def test_an_a2a_agents_child_runs_on_the_programs_model() -> None:
    remote = AgentProfile(
        adapter_shortname="a2a", a2a_connection=A2AConnection(endpoint="https://agent.example.com")
    )
    child = AgentProfile(name="helper")
    assert child.called_by(remote) is child
