"""The request ceiling's window comes from the model when Kedi knows it (#442)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_anthropic import ChatAnthropic
from pydantic_ai.models.function import FunctionModel

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.request.budget import model_context_window


@pytest.mark.parametrize(
    ("model", "window"),
    [
        ("anthropic/claude-sonnet-5-5", 1_000_000),
        ("anthropic:claude-opus-5-5", 1_000_000),
        ("openai:gpt-5-mini", 400_000),
        (SimpleNamespace(system="openai", model_name="gpt-5-mini"), 400_000),
        ("example:no-such-model", None),
        # Codex is not a genai-prices provider: no guess from OpenAI's same-named model.
        ("codex/gpt-6-luna", None),
        ("claude-sonnet-5-5", 1_000_000),
        (SimpleNamespace(system="example"), None),
    ],
)
def test_genai_prices_names_the_window(model: object, window: int | None) -> None:
    assert model_context_window(model) == window


def test_a_langchain_profile_names_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    chat = ChatAnthropic(model_name="claude-haiku-5-5")  # pyright: ignore[reportCallIssue]
    chat.profile = {"max_input_tokens": 123_456}
    assert model_context_window(chat) == 123_456

    assert LangChainAdapter("anthropic:claude-sonnet-5-5").context_window() == 1_000_000
    assert PydanticAdapter(FunctionModel(lambda *_: None)).context_window() is None


def test_an_adapter_asks_by_the_kedi_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    # A Codex model is an OpenAI model object, but Kedi does not know the Codex backend's window.
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    adapter = PydanticAdapter("openai/gpt-5-mini")
    assert adapter.context_window() == 400_000
    adapter._default_model = "codex/gpt-5-mini"
    assert adapter.context_window() is None
    langchain = LangChainAdapter("openai:gpt-5-mini")
    langchain._default_model = "codex/gpt-5-mini"
    assert langchain.context_window() is None
