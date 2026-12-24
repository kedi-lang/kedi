"""``> settings: parallel_tool_calls`` on the LangChain adapter, read from the request each model builds."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from kedi.agent_adapter.adapters import LangChainAdapter
from kedi.agent_adapter.adapters.langchain.chat_model import tool_call_settings
from kedi.lang import compile_program, parse_program

QUESTION = "> artifacts:\n  enabled: false\n> settings:\n  parallel_tool_calls: false\n[depth] << How deep is berth 7?\n= <depth>\n"
WITH_TOOL = (
    "```\ndef sounding(berth: int) -> str:\n    return '6.5 m'\n```\n> use: sounding\n" + QUESTION
)


class _Answered:
    """Keeps the request the model would send, and answers it."""

    async def _agenerate(
        self: Any, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        del run_manager
        self.metadata["sent"].append(self._get_request_payload(messages, stop=stop, **kwargs))
        return ChatResult(generations=[ChatGeneration(message=AIMessage("6.5 m"))])


class _Claude(_Answered, ChatAnthropic):
    pass


class _OpenAI(_Answered, ChatOpenAI):
    pass


def _request(chat: Any, source: str, *, mode: str) -> dict[str, Any]:
    chat.metadata = {"sent": []}
    program = compile_program(parse_program(source), **{mode: LangChainAdapter(model=chat)})
    assert program.run_main() == "6.5 m"
    [sent] = chat.metadata["sent"]
    return sent


def _claude() -> _Claude:
    return _Claude(model_name="claude-sonnet-5-6", api_key="test")  # pyright: ignore[reportCallIssue]


def _openai() -> _OpenAI:
    return _OpenAI(model="gpt-5", api_key="test")  # pyright: ignore[reportArgumentType]


def test_claude_gets_the_setting_with_its_tools_as_anthropic_spells_it() -> None:
    sent = _request(_claude(), WITH_TOOL, mode="agent")
    assert [tool["name"] for tool in sent["tools"]] == ["sounding"]
    assert sent["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert "parallel_tool_calls" not in sent


def test_openai_gets_the_setting_with_its_tools() -> None:
    assert _request(_openai(), WITH_TOOL, mode="agent")["parallel_tool_calls"] is False


@pytest.mark.parametrize("chat", [_claude, _openai])
@pytest.mark.parametrize("mode", ["agent", "adapter"])
def test_a_request_without_tools_does_not_carry_the_setting(chat: Any, mode: str) -> None:
    sent = _request(chat(), QUESTION, mode=mode)
    assert "tools" not in sent
    assert "parallel_tool_calls" not in sent and "tool_choice" not in sent


def test_a_model_whose_tools_do_not_take_the_setting_is_left_alone() -> None:
    gemini = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash", api_key="test", model_kwargs={"parallel_tool_calls": False}
    )  # pyright: ignore[reportCallIssue]
    assert tool_call_settings(gemini) == (gemini, {})
    plain = _openai()
    assert tool_call_settings(plain) == (plain, {})
