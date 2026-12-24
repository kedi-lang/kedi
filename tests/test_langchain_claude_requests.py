from __future__ import annotations

from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from kedi.agent_adapter.adapters.langchain import direct
from kedi.agent_adapter.adapters.langchain.adapter import _chat_model_instance
from kedi.agent_adapter.adapters.langchain.messages import _apply_langchain_effort_settings
from kedi.agent_adapter.adapters.langchain.structured import (
    agent_response_format,
    as_earlier_claude,
    native_output_keeps,
    native_structured_output,
    unknown_claude,
)
from kedi.agent_adapter.direct import DirectOutput
from kedi.errors import KediExecutionError


class Scores(BaseModel):
    names: list[str]
    scores: dict[str, int]


class Names(BaseModel):
    names: list[str]


class Nested(BaseModel):
    inner: Scores


class Rows(BaseModel):
    rows: list[dict[str, int]]


def _claude(*, native: bool = True) -> ChatAnthropic:
    claude = ChatAnthropic(model_name="claude-sonnet-5-5", api_key="test")  # pyright: ignore[reportCallIssue]
    claude.profile = {"structured_output": native}
    return claude


def test_a_map_does_not_go_through_anthropic_native_output() -> None:
    # Anthropic's native output closes every object: `scores` would arrive as `{}`.
    claude = _claude()
    assert not native_output_keeps(claude, Scores.model_json_schema())
    assert not native_output_keeps(claude, Nested.model_json_schema())
    assert not native_output_keeps(claude, {"type": "object", "additionalProperties": True})
    assert not native_output_keeps(claude, {"type": "object"})
    assert native_output_keeps(claude, Names.model_json_schema())
    assert native_output_keeps(
        ChatOpenAI(model="gpt-5", api_key="test"), Scores.model_json_schema()
    )  # pyright: ignore[reportArgumentType]

    assert agent_response_format(claude, Names.model_json_schema()) == Names.model_json_schema()
    # An agent cannot fall back to a tool call (LangChain forces it, and these Claude models
    # refuse a forced tool choice), so it stops before the request instead of losing the map.
    with pytest.raises(KediExecutionError, match="'scores' is a map"):
        agent_response_format(claude, Scores.model_json_schema())
    with pytest.raises(KediExecutionError, match="'inner.scores' is a map"):
        agent_response_format(claude, Nested.model_json_schema())
    with pytest.raises(KediExecutionError, match="'rows' is a map"):
        agent_response_format(claude, Rows.model_json_schema())
    # Without native structured output LangChain already asks through a tool call: no loss.
    tools_only = _claude(native=False)
    assert agent_response_format(tools_only, Scores.model_json_schema()) == (
        Scores.model_json_schema()
    )


@pytest.mark.parametrize(
    ("model", "method"),
    [(Scores, "function_calling"), (Names, "json_schema")],
)
def test_direct_mode_asks_a_map_through_a_tool_call(
    monkeypatch: pytest.MonkeyPatch, model: type[BaseModel], method: str
) -> None:
    methods: list[str] = []

    def with_structured_output(
        self: Any, schema: Any, method: str = "function_calling", **_: Any
    ) -> Any:
        methods.append(method)
        return self

    monkeypatch.setattr(ChatAnthropic, "with_structured_output", with_structured_output)
    claude = _claude()
    output = DirectOutput(
        output_type=model, json_schema=model.model_json_schema(), wrapped=False, tools=()
    )
    direct._structured(claude, output)
    assert methods == [method]


# A version no langchain-anthropic release has a profile for.
UNKNOWN_CLAUDE = "claude-sonnet-5-99"
# The newest Sonnet langchain-anthropic 1.9.3 has a profile for.
NEWEST_KNOWN_SONNET = "claude-sonnet-5-6"


def _chat(model: str, **settings: Any) -> ChatAnthropic:
    return ChatAnthropic(model_name=model, api_key="test", **settings)  # pyright: ignore[reportCallIssue]


def test_a_claude_model_langchain_has_no_profile_for_is_set_up_as_its_earlier_version() -> None:
    # #461: without a profile LangChain forces the output tool, which Claude 5.6 refuses, and
    # caps the output at 4096 tokens.
    known = _chat(NEWEST_KNOWN_SONNET)
    raw = _chat(UNKNOWN_CLAUDE)
    assert not raw.profile
    assert raw.max_tokens == 4096
    assert unknown_claude(raw)
    assert not native_structured_output(raw)

    chat = as_earlier_claude(raw, max_tokens_given=False)

    assert chat.model == UNKNOWN_CLAUDE
    assert chat.profile == known.profile
    assert chat.max_tokens == known.max_tokens
    assert native_structured_output(chat)
    # LangChain still has no profile of its own for it.
    assert unknown_claude(chat)
    # A model id built for a run is set up the same way.
    built = _chat_model_instance(f"anthropic:{UNKNOWN_CLAUDE}")
    assert (built.profile, built.max_tokens) == (known.profile, known.max_tokens)


def test_only_an_unknown_claude_version_with_a_known_earlier_one_is_changed() -> None:
    known = _chat(NEWEST_KNOWN_SONNET)
    assert not unknown_claude(known)
    assert as_earlier_claude(known, max_tokens_given=False) is known

    # A given output limit stays.
    limited = as_earlier_claude(_chat(UNKNOWN_CLAUDE, max_tokens=900), max_tokens_given=True)
    assert limited.max_tokens == 900
    assert limited.profile == known.profile

    # A profile the program gave stays.
    own = _chat(UNKNOWN_CLAUDE)
    own.profile = {"structured_output": False}
    assert as_earlier_claude(own, max_tokens_given=False) is own

    # The first minor version falls back to the major one.
    first = as_earlier_claude(_chat("claude-mythos-5-0"), max_tokens_given=False)
    assert first.profile == _chat("claude-mythos-5").profile

    # No earlier version, a name without a version, and another provider are left alone.
    for chat in (
        _chat("claude-opus-9-1"),
        _chat("claude-next"),
        ChatOpenAI(model="gpt-99", api_key="test"),  # pyright: ignore[reportArgumentType]
    ):
        assert as_earlier_claude(chat, max_tokens_given=False) is chat


def test_direct_mode_offers_an_unknown_claude_model_the_output_tool_unforced() -> None:
    chat = as_earlier_claude(_chat(UNKNOWN_CLAUDE), max_tokens_given=False)
    output = DirectOutput(
        output_type=Scores, json_schema=Scores.model_json_schema(), wrapped=False, tools=()
    )

    offered = direct._structured(chat, output).first.steps__["raw"]

    assert [tool["name"] for tool in offered.kwargs["tools"]] == [direct.OUTPUT_NAME]
    assert "tool_choice" not in offered.kwargs
    # A model LangChain knows keeps LangChain's own way of asking.
    known = direct._structured(_chat("claude-haiku-4-5-20251001"), output)
    assert known.first.steps__["raw"].kwargs["tool_choice"] == {
        "type": "tool",
        "name": direct.OUTPUT_NAME,
    }


def test_an_offered_output_tool_is_read_from_the_call_or_left_unparsed() -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    replies = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": direct.OUTPUT_NAME, "args": {"scores": {"Rowan": 2}}, "id": "call-1"}
                ],
            ),
            AIMessage(content="I cannot score them."),
        ]
    )

    class Offering:
        def bind_tools(self, tools: list[Any]) -> Any:
            return RunnableLambda(lambda _messages: next(replies))

    runnable = direct._offered_tool(Offering(), Scores.model_json_schema())

    called = runnable.invoke([])
    assert called["parsed"] == {"scores": {"Rowan": 2}}
    assert called["parsing_error"] is None
    written = runnable.invoke([])
    assert written["parsed"] is None
    assert written["raw"].content == "I cannot score them."


@pytest.mark.parametrize(
    ("model", "effort", "sent"),
    [
        ("anthropic:claude-sonnet-5-5", "minimal", "low"),
        ("anthropic:claude-sonnet-5-5", "max", "xhigh"),
        ("openai:gpt-5", "minimal", "minimal"),
        ("openai:gpt-6.2-sol", "minimal", "low"),
        ("openrouter:openai/gpt-6.2-sol", "minimal", "minimal"),
    ],
)
def test_minimal_effort_is_the_lowest_level_a_model_takes(
    model: str, effort: str, sent: str
) -> None:
    # ChatAnthropic refuses `minimal`, and so does OpenAI for its newer models.
    settings: dict[str, Any] = {}
    _apply_langchain_effort_settings(settings, model, effort)
    assert settings in ({"reasoning_effort": sent}, {"reasoning": {"effort": sent}})
