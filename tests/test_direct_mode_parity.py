"""Direct mode (#172) prepares a request as an agent run does, short of the loop (#359).

A direct request goes through ``Model.request`` itself, so everything an agent run does before
its requests must happen here too: the adapter's own instructions and system prompts, the
instruction parts a prompted model reads, the retry history a model can render, and Kedi's own
guards (Jev claims, hidden provider retries under a request budget).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from kedi.agent_adapter import PydanticAdapter
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program

COUNT = ">> Count them: [count: int].\n= `count`\n"


def _run(source: str, adapter: PydanticAdapter) -> Any:
    return compile_program(parse_program(source), adapter=adapter).run_main()


def _answer(info: AgentInfo, value: dict[str, Any]) -> ModelResponse:
    if info.output_tools:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, value)])
    return ModelResponse(parts=[TextPart(json.dumps(value))])


def test_a_prompted_model_reads_the_instructions_and_the_schema() -> None:
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.instructions or "")
        return ModelResponse(parts=[TextPart('{"count": 3}')])

    profile = ModelProfile(supports_tools=False, default_structured_output_mode="prompted")
    model = FunctionModel(respond, profile=profile)
    assert _run("> instructions: BE-TERSE\n" + COUNT, PydanticAdapter(model)) == 3
    assert "BE-TERSE" in seen[0]
    assert "Fill each" in seen[0]  # Kedi's template instructions
    assert '"count"' in seen[0]  # the schema a prompted model answers with


def test_the_adapters_own_instructions_and_system_prompt_reach_a_direct_request() -> None:
    seen: list[tuple[str, list[str]]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts = [
            str(part.content)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, SystemPromptPart)
        ]
        seen.append((info.instructions or "", prompts))
        return _answer(info, {"count": 3})

    adapter = PydanticAdapter(
        FunctionModel(respond), instructions="CTOR-INSTRUCTIONS", system_prompt="CTOR-SYSTEM"
    )
    assert _run("> instructions: BE-TERSE\n" + COUNT, adapter) == 3
    instructions, prompts = seen[0]
    assert "CTOR-INSTRUCTIONS" in instructions and "BE-TERSE" in instructions
    assert prompts == ["CTOR-SYSTEM"]


@pytest.mark.parametrize("mode", ["tool", "native", "prompted"])
def test_retries_send_a_text_answers_error_back_in_every_output_mode(mode: str) -> None:
    corrections: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[TextPart("three")])
        corrections.append(str(messages[-1]))
        return _answer(info, {"count": 3})

    profile = ModelProfile(
        supports_tools=mode == "tool",
        supports_json_schema_output=mode == "native",
        default_structured_output_mode=mode,
    )
    model = FunctionModel(respond, profile=profile)
    assert _run("> retries: 1\n" + COUNT, PydanticAdapter(model)) == 3
    assert len(corrections) == 1
    assert "three" in corrections[0] or "JSON" in corrections[0]


def test_a_claim_on_an_upstream_typesafe_model_is_refused_before_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai.models.typesafe import TypeSafeModel as UpstreamModel
    from typesafe_sdk import AsyncTypeSafeClient

    async def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the claim reached the upstream model")

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setattr(AsyncTypeSafeClient, "system_one", forbidden)
    with pytest.raises(KediExecutionError, match="enforce decision_boolean_threshold"):
        _run(
            "> if: A claim\n  = yes\n> else:\n  = no\n",
            PydanticAdapter(UpstreamModel("jev-latest")),
        )


def test_a_request_budget_refuses_hidden_provider_retries() -> None:
    calls: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(1)
        return _answer(info, {"count": 3})

    model = FunctionModel(respond)
    model.max_retries = 2  # type: ignore[attr-defined]  # an SDK that retries on its own
    source = "> budget:\n    request_limit: 5\n" + COUNT
    with pytest.raises(KediExecutionError, match="max_retries=0"):
        _run(source, PydanticAdapter(model))
    assert calls == []


def test_a_request_budget_refuses_hidden_retries_of_a_langchain_model() -> None:
    from langchain_openai import ChatOpenAI

    from kedi.agent_adapter import LangChainAdapter

    # Never reached: the budget refuses the SDK's own retries before any request.
    chat = ChatOpenAI(
        model="gpt-test", api_key="offline", base_url="http://127.0.0.1:9", max_retries=2
    )
    source = "> budget:\n    request_limit: 5\n" + COUNT
    with pytest.raises(KediExecutionError, match="max_retries=0"):
        compile_program(parse_program(source), adapter=LangChainAdapter(chat)).run_main()


def test_a_bound_program_runs_its_calls_as_an_agent(tmp_path: Any) -> None:
    # "Served and bound agents ... keep running the agent loop" (#172 decisions, 2026-12-06).
    import kedi

    names: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names.extend(tool.name for tool in info.function_tools)
        return _answer(info, {"count": 3})

    path = tmp_path / "tally.kedi"
    path.write_text(COUNT)
    kedi.configure(adapter=PydanticAdapter(FunctionModel(respond)), model=None)

    @kedi.bind(file=path)
    def tally() -> int: ...

    assert tally() == 3
    assert "read_artifact" in names  # an agent run's tools; one direct request has none


def _lookup(city: str) -> str:
    return city


def _computed() -> str:
    return "COMPUTED"


@pytest.mark.parametrize(
    ("options", "feature"),
    [
        ({"tools": [_lookup]}, "the adapter's own tools"),
        ({"instructions": _computed}, "instructions or system prompts computed by functions"),
        ({"codemode": True}, "the adapter's codemode"),
        (
            {"history_processor": lambda ctx: ctx.keep_recent_groups(1)},
            "the adapter's history_processor",
        ),
    ],
    ids=["tools", "computed-instructions", "codemode", "history-processor"],
)
def test_what_only_an_agent_run_uses_is_refused_in_direct_mode(
    options: dict[str, Any], feature: str
) -> None:
    # Nothing the adapter was built with is dropped silently by one request (K-AGENT-ONLY).
    adapter = PydanticAdapter(FunctionModel(lambda messages, info: _answer(info, {})), **options)
    with pytest.raises(KediExecutionError, match=f"{feature} is an agent-mode feature"):
        _run(COUNT, adapter)
    agent = compile_program(
        parse_program(COUNT),
        agent=PydanticAdapter(
            FunctionModel(lambda messages, info: _answer(info, {"count": 3})), **options
        ),
    )
    assert agent.run_main() == 3


def test_a_langchain_adapters_codemode_is_refused_in_direct_mode() -> None:
    from langchain_openai import ChatOpenAI

    from kedi.agent_adapter import LangChainAdapter

    chat = ChatOpenAI(model="gpt-test", api_key="offline", base_url="http://127.0.0.1:9")
    with pytest.raises(KediExecutionError, match="the adapter's codemode is an agent-mode feature"):
        compile_program(
            parse_program(COUNT), adapter=LangChainAdapter(chat, codemode=True)
        ).run_main()
