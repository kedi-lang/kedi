"""How the LangChain adapter asks an OpenAI model on the Responses API for a typed answer.

On the Codex backend the text format of the Responses API did not give the model a string's
``format``. Asked for a ``date``, a model wrote "3 November 2026" as the prompt had it, and
under a strict format a date that fits the format and is wrong. Kedi asks such a model through
a tool call, whose parameters reach it with their formats, in direct mode and in agent mode.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import httpx
import pytest
from langchain.agents.structured_output import AutoStrategy, ProviderStrategy, ToolStrategy
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field

from kedi.agent_adapter.adapters import LangChainAdapter
from kedi.agent_adapter.adapters.langchain import direct
from kedi.agent_adapter.adapters.langchain.structured import (
    agent_output_strategy,
    asks_through_a_tool,
)
from kedi.agent_adapter.direct import OUTPUT_NAME, DirectOutput
from kedi.lang import compile_program, parse_program

STRICT = ConfigDict(strict=True, extra="forbid")
PROGRAM = (
    "```\nfrom datetime import date\n```\n"
    "> history: enabled\n"
    "~Launch(name: str, when: date)\n"
    '~Tow(barge: str, tug: str = `"none"`)\n'
    "[launch: Launch] << The barge Apollo was launched on 3 November 2026.\n"
    "[tow: Tow] << Which tug towed it?\n"
    "= `dict(when=launch.when.isoformat(), tug=tow.tug)`\n"
)


class Launch(BaseModel):
    """A barge's launch."""

    model_config = STRICT
    name: str
    when: date = Field(description="The day it entered the water.")


class Scores(BaseModel):
    model_config = STRICT
    name: str
    note: str | None = None
    scores: dict[str, int]


def _openai(**settings: Any) -> ChatOpenAI:
    return ChatOpenAI(model="gpt-6.3-astra", api_key="test", **settings)  # pyright: ignore[reportArgumentType]


def _bound(chat: Any, model: type[BaseModel]) -> dict[str, Any]:
    output = DirectOutput(
        output_type=model, json_schema=model.model_json_schema(), wrapped=False, tools=()
    )
    return dict(direct._structured(chat, output).first.steps__["raw"].kwargs)


def _native(chat: Any, model: type[BaseModel]) -> dict[str, Any]:
    """The request LangChain builds for the model's native structured output."""

    native = chat.with_structured_output(
        {**model.model_json_schema(), "title": OUTPUT_NAME}, method="json_schema", include_raw=True
    )
    return dict(native.first.steps__["raw"].kwargs)


@pytest.mark.parametrize(
    "settings", [{"use_responses_api": True}, {"output_version": "responses/v1"}]
)
@pytest.mark.parametrize("model", [Launch, Scores])
def test_a_model_on_the_responses_api_is_asked_through_a_tool_call(
    settings: dict[str, Any], model: type[BaseModel]
) -> None:
    chat = _openai(**settings)
    assert asks_through_a_tool(chat)

    kwargs = _bound(chat, model)

    assert "response_format" not in kwargs
    [tool] = kwargs["tools"]
    assert tool["function"]["name"] == OUTPUT_NAME
    # The schema as the type gives it, with its formats, defaults and maps.
    schema = model.model_json_schema()
    assert tool["function"]["parameters"] == {
        key: value for key, value in schema.items() if key not in ("title", "description")
    }
    assert kwargs["tool_choice"] == {"type": "function", "function": {"name": OUTPUT_NAME}}


@pytest.mark.parametrize("model", [Launch, Scores])
def test_other_models_keep_their_native_structured_output(model: type[BaseModel]) -> None:
    chat_completions = _openai()
    # An OpenAI-compatible server may not know a forced tool.
    compatible = _openai(base_url="http://127.0.0.1:9/v1")
    claude = ChatAnthropic(model_name="claude-sonnet-5-5", api_key="test")  # pyright: ignore[reportCallIssue]

    for chat in (chat_completions, compatible):
        assert not asks_through_a_tool(chat)
        assert _bound(chat, model) == _native(chat, model)
    assert not asks_through_a_tool(claude)
    if model is Launch:  # Claude's structured output cannot carry a map; that has its own rule.
        assert _bound(claude, model) == _native(claude, model)


def _call(arguments: dict[str, Any], tool: str = OUTPUT_NAME) -> httpx.Response:
    """A Responses API reply that calls the output tool with ``arguments``."""

    return httpx.Response(
        200,
        json={
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "model": "gpt-6.3-astra",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": tool,
                    "arguments": json.dumps(arguments),
                    "status": "completed",
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    )


def test_typed_direct_calls_on_the_responses_api_go_through_the_output_tool() -> None:
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return _call({"name": "Apollo", "when": "2026-11-03"})
        # The model leaves the field with a default out, as the tool's schema lets it.
        return _call({"barge": "Apollo"})

    chat = _openai(
        use_responses_api=True,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    runtime = compile_program(parse_program(PROGRAM), adapter=LangChainAdapter(chat))
    try:
        assert runtime.run_main() == {"when": "2026-11-03", "tug": "none"}
    finally:
        runtime.artifacts.close()

    first, second = bodies
    for body in bodies:
        [tool] = body["tools"]
        assert tool["name"] == OUTPUT_NAME
        assert body["tool_choice"] == {"type": "function", "name": OUTPUT_NAME}
        assert "format" not in body.get("text", {})
    assert first["tools"][0]["parameters"]["properties"]["when"] == {
        "format": "date",
        "title": "When",
        "type": "string",
    }
    assert second["tools"][0]["parameters"]["properties"]["tug"]["default"] == "none"

    # The first answer is in the conversation as text: no call is left unanswered.
    history = second["input"]
    assert [item["role"] for item in history] == ["user", "assistant", "user"]
    assert not any(item.get("type") == "function_call" for item in history)
    assert history[1]["content"][0]["text"] == '{"name":"Apollo","when":"2026-11-03"}'


def test_each_agent_request_asks_as_its_model_takes_it() -> None:
    auto = AutoStrategy(schema=Launch.model_json_schema())
    responses = _openai(use_responses_api=True)

    chosen = agent_output_strategy(responses, auto)
    assert isinstance(chosen, ToolStrategy)
    assert chosen.schema is auto.schema

    # LangChain's own choice stands for another model, a `> fallback:` say.
    claude = ChatAnthropic(model_name="claude-sonnet-5-5", api_key="test")  # pyright: ignore[reportCallIssue]
    for other in (claude, _openai(use_responses_api=False)):
        assert agent_output_strategy(other, auto) is auto
    # A text turn has no format, and an explicit one is the caller's.
    explicit = ProviderStrategy(schema=auto.schema)
    for given in (None, explicit):
        assert agent_output_strategy(responses, given) is given


@pytest.mark.asyncio
async def test_a_typed_agent_turn_on_the_responses_api_takes_one_request() -> None:
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _call({"name": "Apollo", "when": "2026-11-03"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        chat = _openai(use_responses_api=True, max_retries=0, http_async_client=client)
        result = await LangChainAdapter(chat).produce(
            template="The barge [name] was launched on 3 November 2026: [when].",
            output_type=Launch,
        )

    assert result == Launch(name="Apollo", when=date(2026, 11, 3))
    [body] = bodies
    [tool] = [tool for tool in body["tools"] if tool["name"] == OUTPUT_NAME]
    assert tool["description"] == "A barge's launch."
    assert tool["parameters"]["properties"]["when"]["format"] == "date"
    assert body["tool_choice"] == "required"
    assert "format" not in body.get("text", {})


def test_an_agent_is_told_which_tool_ends_its_turn() -> None:
    # Named "_OutputModel" and without a description, the tool was no answer to gpt-6-luna: it had
    # to call a tool, and wrote messages until the Codex backend cut the response.
    tools: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        [tool] = [t for t in json.loads(request.content)["tools"] if t["name"] == OUTPUT_NAME]
        tools.append(tool)
        if "berth" in tool["parameters"]["properties"]:  # the two requests can overlap
            return _call({"berth": 7})
        return _call({"task_summary": "Read the log.", "final_result": {"number": 8}})

    chat = _openai(
        use_responses_api=True,
        max_retries=0,
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    source = (
        "~Berth(number: int)\n"
        "> profile: clerk:\n    > output: Berth\n"
        "> profile: office:\n    > subagent: clerk\n"
        "> use: office\n"
        ">> The barge lies at berth [berth: int].\n"
        "> task [job]: clerk:\n    >> Read the berth from the log.\n"
        "> await [read]: job\n"
        "= `(berth, read.output.number)`\n"
    )
    runtime = compile_program(parse_program(source), agent=LangChainAdapter(chat))
    try:
        assert runtime.run_main() == (7, 8)
    finally:
        runtime.artifacts.close()

    ends = "The final response which ends this conversation"
    assert [tool["description"] for tool in tools] == [ends, ends]
