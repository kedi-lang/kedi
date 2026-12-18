"""A model Kedi builds from its ID has the SDK's retries off: Kedi's request retries own them (#439)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.adapters.pydantic.compat import effective_model
from kedi.agent_adapter.adapters.pydantic.model_ids import ModelIdRetries
from kedi.agent_profile import AgentProfile
from kedi.run_budget import RunBudget, assert_no_hidden_model_retries, run_budget_scope


@pytest.fixture(autouse=True)
def _openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


def _sdk_retries(model: object) -> int:
    client = getattr(getattr(model, "provider", None), "client", None)
    return client.max_retries  # pyright: ignore[reportOptionalMemberAccess]


def test_a_pydantic_model_named_by_id_has_no_sdk_retries() -> None:
    adapter = PydanticAdapter("openai/gpt-5-mini")
    assert _sdk_retries(effective_model(adapter)) == 0
    # A request budget accepts it: Kedi can count every attempt.
    with run_budget_scope(RunBudget(request_limit=2)):
        assert_no_hidden_model_retries(effective_model(adapter))


def test_each_attempt_at_a_model_selected_by_id_has_no_sdk_retries() -> None:
    # Pydantic AI builds `> model:` and `> fallback:` models from their IDs at the attempt.
    from pydantic_ai.models import infer_model

    named = SimpleNamespace(model=infer_model("openai:gpt-5-mini"), model_id="openai:gpt-5-mini")
    given = SimpleNamespace(model=infer_model("openai:gpt-5-mini"), model_id=None)
    for context in (named, given):
        asyncio.run(ModelIdRetries().prepare_model_request(None, context))  # pyright: ignore[reportArgumentType]
    assert (_sdk_retries(named.model), _sdk_retries(given.model)) == (0, 2)

    # A model named in `> model:` and resolved by Kedi for direct mode or a budget.
    profile_named = PydanticAdapter("openai/gpt-5-mini")
    with profile_named.profile_override(AgentProfile(model="openai:gpt-5")):
        assert _sdk_retries(effective_model(profile_named, "openai:gpt-5")) == 0


def test_a_pydantic_model_object_keeps_its_own_retries() -> None:
    model = OpenAIChatModel(
        "gpt-5-mini", provider=OpenAIProvider(openai_client=AsyncOpenAI(api_key="sk-test"))
    )
    assert _sdk_retries(effective_model(PydanticAdapter(model))) == 2


def test_a_langchain_model_named_by_id_has_no_sdk_retries() -> None:
    chat = LangChainAdapter("openai:gpt-5-mini")._chat_model_for_run()
    assert chat.max_retries == 0
    assert chat.root_async_client.max_retries == 0

    # A `max_retries` setting keeps the SDK's own retries.
    kept = LangChainAdapter("openai:gpt-5-mini", model_settings={"max_retries": 3})
    assert kept._chat_model_for_run().max_retries == 3
