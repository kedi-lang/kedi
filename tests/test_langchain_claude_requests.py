from __future__ import annotations

from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from kedi.agent_adapter.adapters.langchain import direct
from kedi.agent_adapter.adapters.langchain.messages import _apply_langchain_effort_settings
from kedi.agent_adapter.adapters.langchain.structured import (
    agent_response_format,
    native_output_keeps,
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


@pytest.mark.parametrize(
    ("model", "effort", "sent"),
    [
        ("anthropic:claude-sonnet-5-5", "minimal", "low"),
        ("anthropic:claude-sonnet-5-5", "max", "xhigh"),
        ("openai:gpt-5", "minimal", "minimal"),
    ],
)
def test_minimal_effort_on_claude_is_its_lowest_level(model: str, effort: str, sent: str) -> None:
    # ChatAnthropic refuses `minimal`: Claude's levels start at `low`.
    settings: dict[str, Any] = {}
    _apply_langchain_effort_settings(settings, model, effort)
    assert settings == {"reasoning_effort": sent}
