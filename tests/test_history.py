from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from time import sleep
from types import SimpleNamespace
from typing import Any, Callable, cast

import pytest
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import (
    OpenAIChatModel,
    OpenAIResponsesModel,
    OpenAIResponsesModelSettings,
)
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.models.zai import ZaiModel
from pydantic_ai.providers.alibaba import AlibabaProvider
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.azure import AzureProvider
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.moonshotai import MoonshotAIProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.providers.zai import ZaiProvider

import kedi.agent_adapter.adapters.langchain.messages as langchain_messages_module
import kedi.agent_adapter.adapters.langchain.middleware as langchain_middleware_module
import kedi.agent_adapter.adapters.pydantic.messages as pydantic_messages_module
import kedi.lsp.features.semantic_tokens as lsp_semantic_tokens_module
from kedi.agent_adapter import prefix_cache as prefix_cache_module
from kedi.agent_adapter.adapters.langchain.adapter import LangChainAdapter
from kedi.agent_adapter.adapters.pydantic.adapter import PydanticAdapter
from kedi.agent_adapter.conversation import AdapterConversationContext, ConversationState
from kedi.agent_adapter.meta import AdapterCapabilities
from kedi.agent_adapter.prefix_cache import (
    ProviderCachePolicy,
    langchain_cache_settings,
    langchain_prefix_cache_settings,
    langchain_provider_cache_policy,
    pydantic_cache_settings,
    pydantic_prefix_cache_settings,
    pydantic_provider_cache_policy,
)
from kedi.agent_profile import AgentProfile, block_agent_profile_scope
from kedi.artifacts import ArtifactHandle, ArtifactManager, ArtifactPolicy
from kedi.engine import ThreadEngine
from kedi.lang import compile_program, parse_program
from kedi.lang.ast import HistoryDirectiveStmt, ProfileDefStmt
from kedi.lang.parser.diagnostics import KediParseError
from kedi.lsp.features.diagnostics import compute_diagnostics
from kedi.lsp.features.semantic_tokens import compute_semantic_tokens_full
from tests.lsp_helpers import decode_semantic_tokens, hover_text_at
from tests.mock_adapter import MockAdapter


class StatefulHistoryAdapter(MockAdapter):
    capabilities = AdapterCapabilities(
        supports_structured_output=True,
        supports_tool_registration=True,
        supports_profile_override=True,
        supports_artifacts=True,
        supports_stateful_history=True,
        supports_history_replay=True,
    )

    def __init__(self) -> None:
        super().__init__()
        self._conversation: ContextVar[AdapterConversationContext | None] = ContextVar(
            "history_test_conversation",
            default=None,
        )
        self.resume_states: list[dict[str, Any] | None] = []
        self.fail = False

    @contextmanager
    def conversation_scope(
        self,
        conversation: AdapterConversationContext,
    ) -> Iterator[None]:
        token = self._conversation.set(conversation)
        try:
            yield
        finally:
            self._conversation.reset(token)

    def invoke_sync(self, *, prompt: str, **kwargs: Any) -> str:
        conversation = self._conversation.get()
        self.resume_states.append(None if conversation is None else dict(conversation.resume_state))
        if self.fail:
            raise RuntimeError("history test failure")
        if conversation is None:
            return "stateless"
        turn = int(conversation.resume_state.get("turn", 0)) + 1
        conversation.result_state["turn"] = turn
        return f"response-{turn}"


class DelayedStatefulHistoryAdapter(StatefulHistoryAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.observed: list[tuple[str, dict[str, Any]]] = []

    def invoke_sync(self, *, prompt: str, **kwargs: Any) -> str:
        conversation = self._conversation.get()
        assert conversation is not None
        resume = dict(conversation.resume_state)
        self.observed.append((prompt, resume))
        if "First" in prompt:
            sleep(0.03)
        turn = int(resume.get("turn", 0)) + 1
        conversation.result_state["turn"] = turn
        return f"response-{turn}"


def _openai_model(
    *,
    settings: OpenAIResponsesModelSettings | None = None,
) -> OpenAIResponsesModel:
    return OpenAIResponsesModel(
        "gpt-5.4",
        provider=OpenAIProvider(api_key="test"),
        settings=settings,
    )


def _openai_chat_model() -> OpenAIChatModel:
    return OpenAIChatModel(
        "gpt-5.4",
        provider=OpenAIProvider(api_key="test"),
    )


def _anthropic_model() -> AnthropicModel:
    return AnthropicModel(
        "claude-opus-4-6",
        provider=AnthropicProvider(api_key="test"),
    )


def _openrouter_model(*, settings: OpenRouterModelSettings | None = None) -> OpenRouterModel:
    return OpenRouterModel(
        "openai/gpt-5.6-luna",
        provider=OpenRouterProvider(api_key="test"),
        settings=settings,
    )


def _google_model() -> GoogleModel:
    return GoogleModel(
        "gemini-3.1-flash-lite-preview",
        provider=GoogleProvider(api_key="test"),
    )


def _azure_responses_model() -> OpenAIResponsesModel:
    return OpenAIResponsesModel(
        "gpt-5.4",
        provider=AzureProvider(
            azure_endpoint="https://test.openai.azure.com",
            api_version="2025-04-01-preview",
            api_key="test",
        ),
    )


class _ProviderModel:
    def __init__(self, system: str, *, settings: dict[str, Any] | None = None) -> None:
        self.system = system
        self.settings = settings


def test_history_directive_parses_at_top_level_procedure_and_profile() -> None:
    source = """
> history: enabled

> profile: stateless:
    > history: disabled

@remember():
    > history: enabled
    = ok
"""
    program = parse_program(source)

    directive = program.ordered_toplevel[0]
    assert isinstance(directive, HistoryDirectiveStmt)
    assert directive.enabled is True
    profile = program.ordered_toplevel[1]
    assert isinstance(profile, ProfileDefStmt)
    assert profile.history_members[0].enabled is False


@pytest.mark.parametrize("value", ["true", "on", "yes", "automatic"])
def test_history_directive_rejects_noncanonical_values(value: str) -> None:
    with pytest.raises(KediParseError, match="history directive|unexpected source"):
        parse_program(f"> history: {value}\n")


def test_history_defaults_to_stateless_and_enabled_reuses_checkpoint() -> None:
    stateless_adapter = StatefulHistoryAdapter()
    stateless = compile_program(
        parse_program("[answer] << Stateless.\n= <answer>\n"),
        agent=stateless_adapter,
    )
    assert stateless.run_main() == "stateless"
    assert stateless_adapter.resume_states == [None]

    adapter = StatefulHistoryAdapter()
    runtime = compile_program(
        parse_program("> history: enabled\n[first] << First.\n[second] << Second.\n= <second>\n"),
        agent=adapter,
    )
    assert runtime.run_main() == "response-2"
    assert adapter.resume_states == [{}, {"turn": 1}]


def test_parallel_history_turns_execute_in_source_order() -> None:
    adapter = DelayedStatefulHistoryAdapter()
    runtime = compile_program(
        parse_program("> history: enabled\n[first] << First.\n[second] << Second.\n= <second>\n"),
        agent=adapter,
        engine=ThreadEngine(max_workers=2),
    )

    try:
        assert runtime.run_main() == "response-2"
    finally:
        runtime._engine.shutdown()

    assert adapter.observed == [
        ("First.", {}),
        ("Second.", {"turn": 1}),
    ]


@pytest.mark.parametrize("failure_mode", ["raise", "failed_future", "cancelled_future"])
def test_parallel_engine_admission_failure_retires_reserved_history_turn(
    failure_mode: str,
) -> None:
    class FailingEngine:
        parallel = True

        def schedule(self, _deps: Any, _job: Any) -> Future[Any]:
            if failure_mode == "raise":
                raise RuntimeError("schedule failed")
            future: Future[Any] = Future()
            if failure_mode == "failed_future":
                future.set_exception(RuntimeError("submission failed"))
            else:
                future.cancel()
            return future

    state = ConversationState(session_id=f"engine-{failure_mode}")
    adapter = StatefulHistoryAdapter()
    source = "> history: enabled\n[answer] << First.\n= <answer>\n"
    failed_runtime = compile_program(
        parse_program(source),
        agent=adapter,
        engine=FailingEngine(),
        conversation_state=state,
    )

    with pytest.raises(Exception):
        failed_runtime.run_main()

    retry_runtime = compile_program(
        parse_program(source),
        agent=adapter,
        conversation_state=state,
    )
    assert retry_runtime.run_main() == "response-1"
    state.close()


def test_parallel_template_schedule_failure_retires_reserved_history_turn() -> None:
    class FailingEngine:
        parallel = True

        @staticmethod
        def schedule(_deps: Any, _job: Any) -> Future[Any]:
            raise RuntimeError("schedule failed")

    state = ConversationState(session_id="template-schedule-failure")
    runtime = compile_program(
        parse_program("> history: enabled\n>> Return [answer].\n= <answer>\n"),
        agent=StatefulHistoryAdapter(),
        engine=FailingEngine(),
        conversation_state=state,
    )

    with pytest.raises(RuntimeError, match="schedule failed"):
        runtime.run_main()

    with state.adapter_turn("test") as later:
        assert later.turn_sequence == 1
    state.close()


def test_claim_preparation_failure_retires_reserved_history_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = ConversationState(session_id="claim-preparation-failure")
    profile = AgentProfile(history=True, artifacts=ArtifactPolicy(enabled=False))
    runtime = compile_program(
        parse_program(""),
        agent=StatefulHistoryAdapter(),
        default_agent_profile=profile,
        conversation_state=state,
    )

    def fail_instruction_assembly(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("instruction assembly failed")

    monkeypatch.setattr(runtime, "_agent_instruction_parts", fail_instruction_assembly)
    with block_agent_profile_scope(profile):
        with pytest.raises(RuntimeError, match="instruction assembly failed"):
            runtime._evaluate_claim("Kedi is typed")

    with state.adapter_turn("test") as later:
        assert later.turn_sequence == 1
    state.close()


def test_lane_fingerprint_failure_does_not_reserve_a_history_turn() -> None:
    state = ConversationState(session_id="invalid-lane")
    adapter = StatefulHistoryAdapter()
    runtime = compile_program(
        parse_program(""),
        agent=adapter,
        conversation_state=state,
    )
    invalid_profile = SimpleNamespace(
        history=True,
        model=None,
        effort=None,
        settings={1: "integer", "1": "string"},
        mcp_servers=(),
    )

    with pytest.raises(TypeError):
        runtime._reserve_conversation_turn(cast(Any, invalid_profile), adapter, ())

    assert state.reserve_turn().sequence == 0
    state.close()


def test_profile_history_policy_enables_shared_context() -> None:
    adapter = StatefulHistoryAdapter()
    source = """
> profile: memory:
    > history: enabled

> use: memory
[first] << First.
[second] << Second.
= <second>
"""
    runtime = compile_program(parse_program(source), agent=adapter)

    assert runtime.run_main() == "response-2"
    assert adapter.resume_states == [{}, {"turn": 1}]


def test_nested_history_disabled_does_not_read_or_mutate_outer_checkpoint() -> None:
    class PromptStateAdapter(StatefulHistoryAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.states_by_prompt: dict[str, dict[str, Any] | None] = {}

        def invoke_sync(self, *, prompt: str, **kwargs: Any) -> str:
            conversation = self._conversation.get()
            self.states_by_prompt[prompt] = (
                None if conversation is None else dict(conversation.resume_state)
            )
            return super().invoke_sync(prompt=prompt, **kwargs)

    adapter = PromptStateAdapter()
    source = """
@stateless_call():
    > history: disabled
    [middle] << Middle.
    = <middle>

> history: enabled
[first] << First.
`stateless_call()`
[second] << Second.
= <second>
"""
    runtime = compile_program(parse_program(source), agent=adapter)

    assert runtime.run_main() == "response-2"
    assert adapter.states_by_prompt == {
        "First.": {},
        "Middle.": None,
        "Second.": {"turn": 1},
    }


def test_failed_history_turn_does_not_commit_implicit_state() -> None:
    adapter = StatefulHistoryAdapter()
    runtime = compile_program(
        parse_program("> history: enabled\n[answer] << Fail.\n= <answer>\n"),
        agent=adapter,
    )
    adapter.fail = True
    with pytest.raises(Exception, match="history test failure"):
        runtime.run_main()

    adapter.fail = False
    assert runtime.run_main() == "response-1"
    assert adapter.resume_states == [{}, {}]


def test_history_enabled_rejects_adapter_without_stateful_capability() -> None:
    runtime = compile_program(
        parse_program("> history: enabled\n[answer] << Hello.\n= <answer>\n"),
        agent=MockAdapter(),
    )

    with pytest.raises(Exception, match="does not support stateful history"):
        runtime.run_main()


def test_conversation_cache_keys_are_stable_opaque_adapter_scoped_and_epoch_bound() -> None:
    state = ConversationState(session_id="private-session-id")
    with state.adapter_turn("pydantic") as first:
        first.result_state["turn"] = 1
    with state.adapter_turn("pydantic") as second:
        pydantic_key = second.cache_key
        assert second.resume_state == {"turn": 1}
    with state.adapter_turn("langchain") as other:
        langchain_key = other.cache_key

    assert pydantic_key == first.cache_key
    assert pydantic_key != langchain_key
    assert "private-session-id" not in pydantic_key

    state.advance_cache_epoch()
    with state.adapter_turn("pydantic") as after_epoch:
        assert after_epoch.cache_key != pydantic_key
        assert after_epoch.resume_state == {}
    state.close()


def test_compaction_rotates_cache_epoch_and_seeds_it_with_compacted_state() -> None:
    state = ConversationState(session_id="compaction-session")
    with state.adapter_turn("langchain") as other:
        other.result_state["continuation"] = "stale"
    with state.adapter_turn("pydantic") as first:
        first.result_state["pydantic_messages"] = ["old-prefix"]

    previous_key = first.cache_key
    with state.adapter_turn("pydantic") as compacted:
        compacted.result_state["pydantic_messages"] = ["compacted-prefix"]
        compacted.cache_prefix_changed = True

    assert state.cache_epoch == 1
    with state.adapter_turn("pydantic") as after_compaction:
        assert after_compaction.cache_key != previous_key
        assert after_compaction.resume_state == {"pydantic_messages": ["compacted-prefix"]}
    with state.adapter_turn("langchain") as cleared_lane:
        assert cleared_lane.resume_state == {}
    state.close()


def test_conversation_native_resource_cleanup_tracks_committed_lanes() -> None:
    state = ConversationState(session_id="native-cleanup")
    cleaned: list[str] = []

    with state.adapter_turn("codex") as first:
        first.result_state["thread"] = "one"
        first.cleanup = lambda: cleaned.append("one")
    with state.adapter_turn("codex") as replacement:
        replacement.result_state["thread"] = "two"
        replacement.cleanup = lambda: cleaned.append("two")
    assert cleaned == ["one"]

    with pytest.raises(RuntimeError, match="failed turn"):
        with state.adapter_turn("codex") as failed:
            failed.cleanup = lambda: cleaned.append("failed")
            raise RuntimeError("failed turn")
    assert cleaned == ["one", "failed"]

    with state.adapter_turn("codex") as resumed:
        assert resumed.resume_state == {"thread": "two"}
        resumed.cleanup = None
    assert cleaned == ["one", "failed", "two"]

    state.close()


def test_conversation_epoch_and_close_cleanup_are_best_effort() -> None:
    state = ConversationState(session_id="native-cleanup-epoch")
    cleaned: list[str] = []

    with state.adapter_turn("codex") as turn:
        turn.cleanup = lambda: cleaned.append("epoch")
    assert state.advance_cache_epoch() == 1
    assert cleaned == ["epoch"]

    def broken_cleanup() -> None:
        cleaned.append("close")
        raise RuntimeError("cleanup failed")

    with state.adapter_turn("claude") as turn:
        turn.cleanup = broken_cleanup
    state.close()
    assert cleaned == ["epoch", "close"]


def test_conversation_can_borrow_artifacts_without_owning_their_lifecycle() -> None:
    artifacts = ArtifactManager(session_id="shared-session")
    state = ConversationState(artifacts=artifacts)

    assert state.cache_epoch == 0
    with pytest.raises(ValueError, match="session IDs must match"):
        ConversationState(session_id="other-session", artifacts=artifacts)
    state.close()

    stored = artifacts.artifactize(
        "still open",
        policy=ArtifactPolicy.patch({"enabled": True, "threshold": 1}),
    )
    assert isinstance(stored, ArtifactHandle)
    artifacts.close()


def test_pydantic_prefix_cache_defaults_preserve_explicit_settings() -> None:
    conversation = AdapterConversationContext(cache_key="cache-key")
    defaults = pydantic_prefix_cache_settings(
        {},
        model=_openai_model(),
        conversation=conversation,
    )
    assert defaults == {
        "openai_prompt_cache_key": "cache-key",
        "openai_previous_response_id": "auto",
    }
    explicit = pydantic_prefix_cache_settings(
        {
            "openai_prompt_cache_key": "caller-key",
            "openai_previous_response_id": "response-id",
        },
        model=_openai_model(),
        conversation=conversation,
    )
    assert explicit["openai_prompt_cache_key"] == "caller-key"
    assert explicit["openai_previous_response_id"] == "response-id"
    storage_disabled = pydantic_prefix_cache_settings(
        {},
        model=_openai_model(settings={"openai_store": False}),
        conversation=conversation,
    )
    assert storage_disabled == {"openai_prompt_cache_key": "cache-key"}
    explicit_storage_disabled = pydantic_prefix_cache_settings(
        {
            "openai_store": False,
            "openai_previous_response_id": "caller-response-id",
        },
        model=_openai_model(),
        conversation=conversation,
    )
    assert explicit_storage_disabled == {
        "openai_prompt_cache_key": "cache-key",
        "openai_previous_response_id": "caller-response-id",
        "openai_store": False,
    }
    assert pydantic_prefix_cache_settings(
        {},
        model=_openai_chat_model(),
        conversation=conversation,
    ) == {"openai_prompt_cache_key": "cache-key"}
    assert pydantic_prefix_cache_settings(
        {},
        model=_openrouter_model(),
        conversation=conversation,
    ) == {
        "openrouter_cache_instructions": True,
        "openrouter_cache_messages": True,
        "openrouter_cache_tool_definitions": True,
    }
    openrouter_explicit = pydantic_prefix_cache_settings(
        {
            "extra_body": {"run_setting": True},
            "openrouter_cache_messages": False,
        },
        model=_openrouter_model(
            settings=cast(
                OpenRouterModelSettings,
                {
                    "openrouter_cache_instructions": "1h",
                },
            )
        ),
        conversation=conversation,
    )
    assert openrouter_explicit == {
        "extra_body": {"run_setting": True},
        "openrouter_cache_messages": False,
        "openrouter_cache_tool_definitions": True,
    }
    invalid_extra_body = pydantic_prefix_cache_settings(
        {"extra_body": "provider-validates-this"},
        model=_openrouter_model(),
        conversation=conversation,
    )
    assert invalid_extra_body == {
        "extra_body": "provider-validates-this",
        "openrouter_cache_instructions": True,
        "openrouter_cache_messages": True,
        "openrouter_cache_tool_definitions": True,
    }
    anthropic = pydantic_prefix_cache_settings(
        {"anthropic_cache_messages": False},
        model=_anthropic_model(),
        conversation=conversation,
    )
    assert anthropic == {"anthropic_cache_messages": False}
    assert pydantic_prefix_cache_settings(
        {},
        model=_anthropic_model(),
        conversation=conversation,
    ) == {"anthropic_cache": True}
    assert pydantic_prefix_cache_settings(
        {"temperature": 0.1},
        model=_google_model(),
        conversation=conversation,
    ) == {"temperature": 0.1}

    moonshot = pydantic_prefix_cache_settings(
        {},
        model=_ProviderModel("moonshotai"),
        conversation=conversation,
    )
    assert moonshot == {"openai_prompt_cache_key": "cache-key"}
    azure = pydantic_prefix_cache_settings(
        {},
        model=_ProviderModel("azure"),
        conversation=conversation,
    )
    assert azure == {"openai_prompt_cache_key": "cache-key"}
    assert pydantic_prefix_cache_settings(
        {},
        model=_azure_responses_model(),
        conversation=conversation,
    ) == {
        "openai_prompt_cache_key": "cache-key",
        "openai_previous_response_id": "auto",
    }
    bedrock = pydantic_prefix_cache_settings(
        {},
        model=_ProviderModel(
            "bedrock",
            settings={"bedrock_cache_messages": "1h"},
        ),
        conversation=conversation,
    )
    assert bedrock == {
        "bedrock_cache_instructions": True,
        "bedrock_cache_tool_definitions": True,
    }
    for provider in ("alibaba", "zai", "deepseek", "xai"):
        assert pydantic_prefix_cache_settings(
            {"temperature": 0.1},
            model=_ProviderModel(provider),
            conversation=conversation,
        ) == {"temperature": 0.1}

    alibaba_model = OpenAIChatModel(
        "qwen-plus",
        provider=AlibabaProvider(api_key="test"),
    )
    assert (
        pydantic_prefix_cache_settings(
            {},
            model=alibaba_model,
            conversation=conversation,
        )
        == {}
    )


def test_langchain_storage_disable_detection_covers_run_and_model_flags() -> None:
    assert prefix_cache_module._langchain_response_storage_disabled(
        {"store": False},
        "openai:gpt-test",
    )
    assert prefix_cache_module._langchain_response_storage_disabled(
        {},
        SimpleNamespace(store=False),
    )


def test_provider_cache_policy_matrix_covers_supported_backends() -> None:
    assert pydantic_provider_cache_policy(_openai_model()) == ProviderCachePolicy(
        provider="openai",
        backend="openai_responses",
        prefix_cache_mode="automatic",
        stable_cache_key=True,
        continuation=True,
    )
    assert pydantic_provider_cache_policy(_openai_chat_model()).backend == "openai_chat"
    assert pydantic_provider_cache_policy(_anthropic_model()).prefix_cache_mode == (
        "explicit_breakpoints"
    )
    assert pydantic_provider_cache_policy(_openrouter_model()).exact_response_cache is True
    assert pydantic_provider_cache_policy(_azure_responses_model()) == ProviderCachePolicy(
        provider="azure",
        backend="azure_responses",
        prefix_cache_mode="automatic",
        stable_cache_key=True,
        continuation=True,
    )
    google = pydantic_provider_cache_policy(_google_model())
    assert google == ProviderCachePolicy(
        provider="google",
        backend="google",
        prefix_cache_mode="automatic",
        explicit_resource_cache=True,
    )
    assert pydantic_provider_cache_policy(object()).prefix_cache_mode == "unsupported"

    expected_backends = {
        "moonshotai": "moonshot",
        "alibaba": "alibaba",
        "zai": "zai",
        "bedrock": "bedrock",
        "azure": "azure_chat",
        "deepseek": "deepseek",
        "xai": "xai",
    }
    for provider, backend in expected_backends.items():
        assert pydantic_provider_cache_policy(_ProviderModel(provider)).backend == backend

    native_models = [
        (
            ZaiModel(
                "glm-4.7-flash",
                provider=ZaiProvider(api_key="test"),
            ),
            "zai",
        ),
        (
            OpenAIChatModel(
                "deepseek-chat",
                provider=DeepSeekProvider(api_key="test"),
            ),
            "deepseek",
        ),
        (
            OpenAIChatModel(
                "kimi-k2.5",
                provider=MoonshotAIProvider(api_key="test"),
            ),
            "moonshot",
        ),
    ]
    for model, backend in native_models:
        assert pydantic_provider_cache_policy(model).backend == backend

    assert langchain_provider_cache_policy("google_genai:gemini-3.5-flash") == google
    assert langchain_provider_cache_policy("google-vertexai:gemini-3.5-flash") == google
    assert langchain_provider_cache_policy("openai:gpt-5.4").continuation is True
    assert langchain_provider_cache_policy("gpt-5.4").backend == "unknown"
    assert langchain_provider_cache_policy(object()).backend == "unknown"
    for provider, backend in {
        "moonshot": "moonshot",
        "alibaba": "alibaba",
        "zai": "zai",
        "bedrock_converse": "bedrock",
        "azure_openai": "azure_chat",
        "deepseek": "deepseek",
        "xai": "xai",
    }.items():
        assert langchain_provider_cache_policy(f"{provider}:model").backend == backend


def test_langchain_prefix_cache_defaults_are_provider_aware_and_non_destructive() -> None:
    conversation = AdapterConversationContext(cache_key="cache-key")
    defaults = langchain_prefix_cache_settings(
        {},
        model="openai:gpt-5.4",
        conversation=conversation,
    )
    assert defaults == {
        "model_kwargs": {"prompt_cache_key": "cache-key"},
        "use_previous_response_id": True,
    }
    explicit = langchain_prefix_cache_settings(
        {
            "model_kwargs": {"prompt_cache_key": "caller-key", "store": False},
            "use_previous_response_id": False,
        },
        model="openai:gpt-5.4",
        conversation=conversation,
    )
    assert explicit == {
        "model_kwargs": {"prompt_cache_key": "caller-key", "store": False},
        "use_previous_response_id": False,
    }
    storage_disabled = langchain_prefix_cache_settings(
        {"model_kwargs": {"store": False}},
        model="openai:gpt-5.4",
        conversation=conversation,
    )
    assert storage_disabled == {
        "model_kwargs": {"prompt_cache_key": "cache-key", "store": False},
    }
    assert langchain_prefix_cache_settings(
        {"temperature": 0.2},
        model="anthropic:claude-opus-4-6",
        conversation=conversation,
    ) == {"temperature": 0.2}
    assert langchain_prefix_cache_settings(
        {},
        model="openrouter:openai/gpt-5.6-luna",
        conversation=conversation,
    ) == {"session_id": "cache-key"}

    chat_openai = type("ChatOpenAI", (), {"__module__": "langchain_openai.chat_models"})()
    chat_anthropic = type(
        "ChatAnthropic",
        (),
        {"__module__": "langchain_anthropic.chat_models"},
    )()
    chat_openrouter = type(
        "ChatOpenRouter",
        (),
        {"__module__": "langchain_openrouter.chat_models", "session_id": "caller-session"},
    )()
    chat_google = type(
        "ChatGoogleGenerativeAI",
        (),
        {"__module__": "langchain_google_genai.chat_models"},
    )()
    assert (
        langchain_prefix_cache_settings(
            {},
            model=chat_openai,
            conversation=conversation,
        )["use_previous_response_id"]
        is True
    )
    assert (
        langchain_prefix_cache_settings(
            {},
            model=chat_anthropic,
            conversation=conversation,
        )
        == {}
    )
    assert langchain_prefix_cache_settings(
        {},
        model="moonshot:kimi-k2.6",
        conversation=conversation,
    ) == {"model_kwargs": {"prompt_cache_key": "cache-key"}}
    assert langchain_prefix_cache_settings(
        {},
        model="azure_openai:gpt-5.4",
        conversation=conversation,
    ) == {"model_kwargs": {"prompt_cache_key": "cache-key"}}
    for provider in ("alibaba", "zai", "bedrock", "deepseek", "xai"):
        assert langchain_prefix_cache_settings(
            {"temperature": 0.1},
            model=f"{provider}:model",
            conversation=conversation,
        ) == {"temperature": 0.1}
    assert langchain_prefix_cache_settings(
        {},
        model=chat_openrouter,
        conversation=conversation,
    ) == {"session_id": "caller-session"}
    assert langchain_prefix_cache_settings(
        {"temperature": 0.1},
        model=chat_google,
        conversation=conversation,
    ) == {"temperature": 0.1}
    assert (
        langchain_prefix_cache_settings(
            {},
            model=object(),
            conversation=conversation,
        )
        == {}
    )


def test_langchain_provider_detection_handles_native_and_openai_compatible_models() -> None:
    model_classes = {
        ("langchain_openai.chat_models", "AzureChatOpenAI"): "azure_chat",
        ("langchain_aws.chat_models", "ChatBedrockConverse"): "bedrock",
        ("langchain_deepseek.chat_models", "ChatDeepSeek"): "deepseek",
        ("langchain_xai.chat_models", "ChatXAI"): "xai",
        ("langchain_community.chat_models", "MoonshotChat"): "moonshot",
        ("langchain_community.chat_models", "ChatTongyi"): "alibaba",
        ("langchain_community.chat_models", "ChatZhipuAI"): "zai",
    }
    for (module, name), backend in model_classes.items():
        model = type(name, (), {"__module__": module})()
        assert langchain_provider_cache_policy(model).backend == backend

    from langchain_openai import ChatOpenAI

    compatible_urls = {
        "https://api.moonshot.cn/v1": "moonshot",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1": "alibaba",
        "https://api.deepseek.com": "deepseek",
        "https://api.z.ai/api/paas/v4": "zai",
    }
    for base_url, backend in compatible_urls.items():
        model = ChatOpenAI(model="test", api_key="test", base_url=base_url)
        assert langchain_provider_cache_policy(model).backend == backend

    # OpenAI's own API takes OpenAI's cache features. Another OpenAI-compatible server (vLLM,
    # Ollama) may serve Chat Completions only: no prompt_cache_key, no forced Responses API,
    # unless the model opts into Responses.
    official = ChatOpenAI(model="test", api_key="test", base_url="https://api.openai.com/v1")
    assert langchain_provider_cache_policy(official).backend == "openai_responses"
    local = ChatOpenAI(model="test", api_key="test", base_url="http://127.0.0.1:8000/v1")
    assert langchain_provider_cache_policy(local).backend == "unknown"
    conversation = AdapterConversationContext(cache_key="cache-key")
    assert langchain_cache_settings({}, model=local, conversation=conversation) == {}
    responses = ChatOpenAI(
        model="test", api_key="test", base_url="http://127.0.0.1:8000/v1", use_responses_api=True
    )
    assert langchain_provider_cache_policy(responses).backend == "openai_responses"


def test_langchain_bedrock_uses_native_prompt_cache_middleware() -> None:
    from langchain_aws.middleware.prompt_caching import BedrockPromptCachingMiddleware

    bedrock = type(
        "ChatBedrockConverse",
        (),
        {"__module__": "langchain_aws.chat_models"},
    )()
    assert langchain_middleware_module._langchain_cache_middleware(bedrock, enabled=False) == []

    middleware = langchain_middleware_module._langchain_cache_middleware(bedrock, enabled=True)
    assert len(middleware) == 1
    assert isinstance(middleware[0], BedrockPromptCachingMiddleware)


def test_openrouter_response_cache_is_explicit_validated_and_provider_specific() -> None:
    pydantic_settings = pydantic_cache_settings(
        {
            "response_cache": True,
            "response_cache_ttl": 3600,
            "extra_headers": {"X-Caller": "preserved"},
        },
        model=_openrouter_model(),
    )
    assert pydantic_settings == {
        "extra_headers": {
            "X-Caller": "preserved",
            "X-OpenRouter-Cache": "true",
            "X-OpenRouter-Cache-TTL": "3600",
        }
    }
    langchain_settings = langchain_cache_settings(
        {
            "response_cache": True,
            "response_cache_ttl": 60,
            "model_kwargs": {"temperature": 0},
        },
        model="openrouter:google/gemini-3.1-flash-lite-preview",
    )
    assert langchain_settings == {
        "model_kwargs": {
            "temperature": 0,
            "http_headers": {
                "X-OpenRouter-Cache": "true",
                "X-OpenRouter-Cache-TTL": "60",
            },
        }
    }

    assert (
        pydantic_cache_settings(
            {"response_cache": False},
            model=_openai_model(),
        )
        == {}
    )
    with pytest.raises(ValueError, match="not supported by the selected model provider"):
        pydantic_cache_settings(
            {"response_cache": True},
            model=_openai_model(),
        )
    with pytest.raises(ValueError, match="requires response_cache"):
        langchain_cache_settings(
            {"response_cache_ttl": 300},
            model="openrouter:openai/gpt-5.6-luna",
        )
    with pytest.raises(ValueError, match="between 1 and 86400"):
        pydantic_cache_settings(
            {
                "response_cache": True,
                "response_cache_ttl": 86_401,
            },
            model=_openrouter_model(),
        )
    with pytest.raises(ValueError, match="response_cache must be true or false"):
        pydantic_cache_settings(
            {"response_cache": 1},
            model=_openrouter_model(),
        )
    for invalid_ttl in (True, "300"):
        with pytest.raises(ValueError, match="response_cache_ttl must be an integer"):
            pydantic_cache_settings(
                {"response_cache": True, "response_cache_ttl": invalid_ttl},
                model=_openrouter_model(),
            )

    no_ttl = pydantic_cache_settings(
        {"response_cache": True},
        model=_openrouter_model(),
    )
    assert no_ttl == {"extra_headers": {"X-OpenRouter-Cache": "true"}}
    with pytest.raises(ValueError, match="model_kwargs must be a mapping"):
        langchain_cache_settings(
            {"response_cache": True, "model_kwargs": "invalid"},
            model="openrouter:openai/gpt-5.6-luna",
        )


def test_openrouter_response_cache_rejects_conflicting_headers() -> None:
    with pytest.raises(ValueError, match="X-OpenRouter-Cache conflicts"):
        pydantic_cache_settings(
            {
                "response_cache": True,
                "extra_headers": {"x-openrouter-cache": "false"},
            },
            model=_openrouter_model(),
        )
    with pytest.raises(ValueError, match="X-OpenRouter-Cache-TTL conflicts"):
        langchain_cache_settings(
            {
                "response_cache": True,
                "response_cache_ttl": 300,
                "model_kwargs": {"http_headers": {"x-openrouter-cache-ttl": "600"}},
            },
            model="openrouter:openai/gpt-5.6-luna",
        )


def test_pydantic_run_kwargs_receive_conversation_cache_defaults() -> None:
    adapter = PydanticAdapter(_openai_model())
    conversation = AdapterConversationContext(cache_key="runtime-cache-key")

    with adapter.conversation_scope(conversation):
        run_kwargs = adapter._run_kwargs({}, tool_specs=())

    assert run_kwargs["model_settings"] == {
        "openai_prompt_cache_key": "runtime-cache-key",
        "openai_previous_response_id": "auto",
    }

    with adapter.conversation_scope(conversation):
        explicit = adapter._run_kwargs(
            {"model_settings": {"openai_prompt_cache_key": "caller-key"}},
            tool_specs=(),
        )
    explicit_settings = cast(dict[str, Any], explicit["model_settings"])
    assert explicit_settings["openai_prompt_cache_key"] == "caller-key"

    storage_disabled = PydanticAdapter(_openai_model(settings={"openai_store": False}))
    with storage_disabled.conversation_scope(conversation):
        storage_disabled_kwargs = storage_disabled._run_kwargs({}, tool_specs=())
    assert storage_disabled_kwargs["model_settings"] == {
        "openai_prompt_cache_key": "runtime-cache-key",
    }

    anthropic = PydanticAdapter(_anthropic_model())
    with anthropic.conversation_scope(conversation):
        dynamic = anthropic._run_kwargs(
            {
                "model_settings": lambda _ctx: {
                    "anthropic_cache_messages": False,
                }
            },
            tool_specs=(),
        )
    settings_factory = dynamic["model_settings"]
    assert callable(settings_factory)
    assert cast(Callable[[Any], dict[str, Any]], settings_factory)(object()) == {
        "anthropic_cache_messages": False
    }

    async def unused_model(_messages: Any, _info: Any) -> Any:
        raise AssertionError("model must not run while settings are inspected")

    provider_neutral = PydanticAdapter(FunctionModel(unused_model))
    with provider_neutral.conversation_scope(conversation):
        neutral_kwargs = provider_neutral._run_kwargs({}, tool_specs=())
    assert "model_settings" not in neutral_kwargs


def test_adapter_run_settings_translate_openrouter_response_cache() -> None:
    profile = AgentProfile(
        settings={
            "response_cache": True,
            "response_cache_ttl": 900,
        }
    )
    pydantic = PydanticAdapter(_openrouter_model())
    with pydantic.profile_override(profile):
        run_kwargs = pydantic._run_kwargs({}, tool_specs=())

    assert run_kwargs["model_settings"] == {
        "extra_headers": {
            "X-OpenRouter-Cache": "true",
            "X-OpenRouter-Cache-TTL": "900",
        }
    }

    langchain = LangChainAdapter("openrouter:openai/gpt-5.6-luna")
    with langchain.profile_override(profile):
        settings = langchain._settings_for_run("openrouter:openai/gpt-5.6-luna")

    assert settings == {
        "model_kwargs": {
            "http_headers": {
                "X-OpenRouter-Cache": "true",
                "X-OpenRouter-Cache-TTL": "900",
            }
        }
    }

    unsupported = PydanticAdapter(_openai_model())
    with unsupported.profile_override(profile):
        with pytest.raises(
            ValueError,
            match="not supported by the selected model provider",
        ):
            unsupported._run_kwargs({}, tool_specs=())


def test_response_cache_settings_are_known_provider_neutral_dsl_settings() -> None:
    source = """> adapter: pydantic
> model: openrouter:google/gemini-3.1-flash-lite-preview
> settings:
    response_cache: true
    response_cache_ttl: 900
"""

    assert compute_diagnostics(source, "/tmp/response-cache.kedi") == []
    assert "response_cache" in hover_text_at(
        source,
        "/tmp/response-cache.kedi",
        "settings",
    )


def test_pydantic_native_run_captures_and_replays_complete_history() -> None:
    observed: list[list[ModelMessage]] = []

    async def respond(messages: list[ModelMessage], _info: Any) -> ModelResponse:
        observed.append(list(messages))
        return ModelResponse(parts=[TextPart(f"response-{len(observed)}")])

    adapter = PydanticAdapter(FunctionModel(respond))
    state = ConversationState()
    with state.adapter_turn(adapter.shortname) as first:
        with adapter.conversation_scope(first):
            assert adapter.run_sync("first prompt").output == "response-1"
    first_messages = first.result_state["pydantic_messages"]

    with state.adapter_turn(adapter.shortname) as second:
        with adapter.conversation_scope(second):
            assert adapter.run_sync("second prompt").output == "response-2"
    second_messages = second.result_state["pydantic_messages"]

    assert len(observed) == 2
    assert len(observed[1]) > len(observed[0])
    assert second_messages[: len(first_messages)] == first_messages
    state.close()


def test_pydantic_compaction_marks_only_a_new_prefix_rewrite() -> None:
    old_compaction = ModelResponse(parts=[CompactionPart(content="old summary")])
    ordinary_response = ModelResponse(parts=[TextPart("answer")])
    new_compaction = ModelResponse(parts=[CompactionPart(content="new summary")])

    class Result:
        def __init__(self, new_messages: list[ModelMessage]) -> None:
            self._new_messages = new_messages

        def all_messages(self) -> list[ModelMessage]:
            return [old_compaction, *self._new_messages]

        def new_messages(self) -> list[ModelMessage]:
            return list(self._new_messages)

    replayed = AdapterConversationContext()
    pydantic_messages_module._capture_conversation_messages(replayed, Result([ordinary_response]))
    assert replayed.cache_prefix_changed is False

    compacted = AdapterConversationContext()
    pydantic_messages_module._capture_conversation_messages(compacted, Result([new_compaction]))
    assert compacted.cache_prefix_changed is True
    assert compacted.result_state["pydantic_messages"][-1]["parts"][0]["part_kind"] == (
        "compaction"
    )


def test_langchain_adapter_applies_prefix_defaults_inside_conversation_scope() -> None:
    adapter = LangChainAdapter("openai:gpt-5.4")
    conversation = AdapterConversationContext(cache_key="adapter-cache-key")

    with adapter.conversation_scope(conversation):
        settings = adapter._settings_for_run("openai:gpt-5.4")

    assert settings["model_kwargs"]["prompt_cache_key"] == "adapter-cache-key"
    assert settings["use_previous_response_id"] is True

    openrouter = LangChainAdapter("openrouter:openai/gpt-5.6-luna")
    with openrouter.conversation_scope(conversation):
        openrouter_settings = openrouter._settings_for_run("openrouter:openai/gpt-5.6-luna")
    assert openrouter_settings["session_id"] == "adapter-cache-key"


def test_langchain_uses_native_cache_blocks_without_accumulating_markers() -> None:
    from langchain_core.messages import HumanMessage, SystemMessage, message_to_dict

    adapter = LangChainAdapter("openrouter:google/gemini-3.1-flash-lite-preview")
    model = type(
        "ChatOpenRouter",
        (),
        {"__module__": "langchain_openrouter.chat_models"},
    )()
    conversation = AdapterConversationContext(cache_key="adapter-cache-key")
    old_message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": "old prompt",
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )
    conversation.resume_state["langchain_messages"] = [message_to_dict(old_message)]

    with adapter.conversation_scope(conversation):
        system_prompt = adapter._cache_aware_system_prompt("stable instructions", model=model)
        messages = adapter._messages_for_prompt("new prompt", model=model, system=None)

    assert isinstance(system_prompt, SystemMessage)
    assert system_prompt.content == [
        {
            "type": "text",
            "text": "stable instructions",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert messages[0].content == [{"type": "text", "text": "old prompt"}]
    assert messages[1].content == [
        {
            "type": "text",
            "text": "new prompt",
            "cache_control": {"type": "ephemeral"},
        }
    ]


def test_langchain_cache_blocks_cover_native_content_shapes_and_noop_paths() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import HumanMessage

    adapter = LangChainAdapter("openai:gpt-5.4")
    conversation = AdapterConversationContext(cache_key="adapter-cache-key")
    with adapter.conversation_scope(conversation):
        assert adapter._cache_aware_system_prompt("instructions", model=object()) == (
            "instructions"
        )

    assert langchain_messages_module._langchain_uses_explicit_cache_blocks(None) is False

    content_message = HumanMessage(
        content=[
            "raw block",
            {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
            {"type": "text", "text": "cache this"},
        ]
    )
    marked = langchain_messages_module._langchain_with_cache_control(content_message)
    assert marked.content[-1]["cache_control"] == {"type": "ephemeral"}

    image_only = HumanMessage(
        content=[{"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}]
    )
    assert langchain_messages_module._langchain_with_cache_control(image_only) is image_only

    unsupported = SimpleNamespace(content=object())
    assert langchain_messages_module._langchain_with_cache_control(unsupported) is unsupported
    assert langchain_messages_module._langchain_without_cache_control(unsupported) is unsupported

    unmarked = HumanMessage(content=["raw block", {"type": "text", "text": "plain"}])
    assert langchain_messages_module._langchain_without_cache_control(unmarked) is unmarked


def test_langchain_replays_complete_message_history_including_tool_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    adapter = LangChainAdapter("openai:gpt-5.4")
    payloads: list[list[Any]] = []

    class FakeAgent:
        async def ainvoke(self, payload: dict[str, Any], config: Any = None) -> dict[str, Any]:
            messages = list(payload["messages"])
            payloads.append(messages)
            if len(payloads) == 1:
                return {
                    "messages": [
                        *messages,
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "lookup",
                                    "args": {"query": "Kedi"},
                                    "id": "call-1",
                                    "type": "tool_call",
                                }
                            ],
                        ),
                        ToolMessage(content="tool result", tool_call_id="call-1"),
                        AIMessage(content="first answer"),
                    ]
                }
            return {"messages": [*messages, AIMessage(content="second answer")]}

    monkeypatch.setattr(adapter, "_chat_model_for_run", lambda: object())
    monkeypatch.setattr(adapter, "_tools_for_run", _empty_async_tools)
    monkeypatch.setattr(adapter, "_create_agent", lambda **_kwargs: FakeAgent())

    state = ConversationState()
    with state.adapter_turn(adapter.shortname) as first:
        with adapter.conversation_scope(first):
            assert adapter.invoke_sync(prompt="first prompt") == "first answer"
    with state.adapter_turn(adapter.shortname) as second:
        with adapter.conversation_scope(second):
            assert adapter.invoke_sync(prompt="second prompt") == "second answer"

    assert isinstance(payloads[0][0], HumanMessage)
    assert [type(message) for message in payloads[1]] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
        HumanMessage,
    ]
    assert payloads[1][2].content == "tool result"
    state.close()


def test_langchain_history_ignores_incomplete_or_invalid_message_snapshots() -> None:
    from langchain_core.messages import HumanMessage

    adapter = LangChainAdapter("openai:gpt-5.4")
    conversation = AdapterConversationContext()

    with adapter.conversation_scope(conversation):
        messages = adapter._messages_for_prompt("fresh prompt", system=None)
        adapter._capture_conversation_messages("not a mapping")
        adapter._capture_conversation_messages({"messages": "not a sequence"})
        adapter._capture_conversation_messages({"messages": [object()]})

    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)
    assert conversation.result_state == {}


def test_langchain_history_does_not_commit_request_time_cache_markers() -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    adapter = LangChainAdapter("anthropic:claude-sonnet-4-5")
    conversation = AdapterConversationContext()
    marked = langchain_messages_module._langchain_with_cache_control(
        HumanMessage(content="cache this turn")
    )

    with adapter.conversation_scope(conversation):
        adapter._capture_conversation_messages({"messages": [marked, AIMessage(content="done")]})

    serialized = conversation.result_state["langchain_messages"]
    assert isinstance(serialized, list)
    assert "cache_control" not in str(serialized)


async def _empty_async_tools() -> list[Any]:
    return []


def test_history_lsp_hover_highlighting_and_unsupported_adapter_error() -> None:
    source = "> agent: acp\n> history: enabled\n"
    hover = hover_text_at(source, "/tmp/history.kedi", "enabled")
    assert "conversation continuity" in hover
    assert "default is disabled" in hover

    tokens = decode_semantic_tokens(compute_semantic_tokens_full(source, "/tmp/history.kedi").data)
    # Resolve through the public legend instead of coupling to hard-coded token positions.

    keyword = lsp_semantic_tokens_module.SEMANTIC_TOKEN_TYPES.index("keyword")
    string = lsp_semantic_tokens_module.SEMANTIC_TOKEN_TYPES.index("string")
    assert any(line == 1 and token_type == keyword for line, _, _, token_type, _ in tokens)
    assert any(line == 1 and token_type == string for line, _, _, token_type, _ in tokens)

    diagnostics = compute_diagnostics(source, "/tmp/history.kedi")
    assert any(
        diagnostic.code == "K-ADAPTER-HISTORY"
        and diagnostic.severity is not None
        and "stateful conversation history" in diagnostic.message
        for diagnostic in diagnostics
    )

    profile_source = """
> profile: memory:
    > agent: acp
    > history: enabled

> use: memory
"""
    profile_hover = hover_text_at(profile_source, "/tmp/history-profile.kedi", "enabled")
    assert "stored in this profile" in profile_hover
    profile_diagnostics = compute_diagnostics(profile_source, "/tmp/history-profile.kedi")
    assert any(diagnostic.code == "K-ADAPTER-HISTORY" for diagnostic in profile_diagnostics)
