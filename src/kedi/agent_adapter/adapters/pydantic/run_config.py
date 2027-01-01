from __future__ import annotations

from collections.abc import Callable
from typing import (
    TYPE_CHECKING,
    Any,
    Mapping,
    Sequence,
    cast,
)

from pydantic_ai import (
    Agent,
)
from pydantic_ai.models import Model
from pydantic_ai.tools import (
    RunContext,
)

from kedi.agent_adapter.adapters.pydantic.approval_gate import (
    ApprovalGate,
    GatedAgent,
    bring_tools,
)
from kedi.agent_adapter.adapters.pydantic.capabilities import (
    _KediEmptyToolResultCapability,
    _KediRequiredToolCapability,
    _KediTelemetryCapability,
    _KediToolResultCapability,
    _OutputGuardCorrection,
    _SubmittedOutputValidation,
)
from kedi.agent_adapter.adapters.pydantic.compat import effective_model
from kedi.agent_adapter.adapters.pydantic.hooks import _KediHookCapability
from kedi.agent_adapter.adapters.pydantic.tools import _approval_required_toolset, _toolset_sequence
from kedi.agent_adapter.codemode import CodeModeLimits
from kedi.agent_adapter.codemode.pydantic import (
    PydanticCodeModeCapability,
    pydantic_code_mode_capability,
)
from kedi.agent_adapter.codemode.submissions import request_submissions
from kedi.agent_adapter.compaction.native_settings import with_pydantic_native_compaction
from kedi.agent_adapter.conversation import AdapterConversationContext
from kedi.agent_adapter.hooks import current_hook_dispatcher
from kedi.agent_adapter.prefix_cache import has_response_cache_settings, pydantic_cache_settings
from kedi.agent_adapter.request import (
    current_agent_run_request,
)
from kedi.agent_adapter.request.agent_limits import agent_call_limits
from kedi.agent_adapter.request.context import run_sandbox_snapshots
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import normalize_codemode_settings
from kedi.agent_profile.settings import PYDANTIC_MODEL_SETTING_KEYS, pydantic_model_settings
from kedi.effort import pydantic_effort_value
from kedi.run_budget import assert_run_budget_supported, current_run_budget

if TYPE_CHECKING:
    from kedi.agent_adapter.adapters.pydantic.adapter import PydanticAdapter


def _responses_session_model(
    agent: Agent[Any, Any],
    model: Model | str | None,
) -> Model | None:
    if not (
        hasattr(agent, "_model")
        and hasattr(agent, "_override_root_capability")
        and callable(getattr(agent, "_get_model_outside_run", None))
    ):
        return cast("Model", model) if callable(getattr(model, "responses_session", None)) else None
    selected_model = effective_model(agent, model)
    return selected_model if callable(getattr(selected_model, "responses_session", None)) else None


def require_claim_threshold(selected: Callable[[], object]) -> None:
    """A Kedi claim on Jev needs the model that enforces Kedi's decision threshold, in either
    mode: the upstream TypeSafeModel would answer with its own fixed policy. ``selected``
    resolves the model, only for a claim."""

    request = current_agent_run_request()
    if request is None or request.prompt.kind != "claim":
        return
    model = selected()
    if getattr(model, "system", None) == "typesafe" and not getattr(
        model, "supports_decision_threshold", False
    ):
        raise ValueError(
            "Kedi Jev claims require kedi_typesafe.TypeSafeModel to enforce decision_boolean_threshold; "
            "the upstream TypeSafeModel uses a fixed decision policy"
        )


def _run_kwargs(
    self: PydanticAdapter[Any, Any],
    kwargs: Mapping[str, Any],
    *,
    tool_specs: Sequence[ToolSpec],
) -> dict[str, object]:
    run_kwargs: dict[str, object] = dict(kwargs)
    require_claim_threshold(
        lambda: effective_model(self, cast("Model | str | None", run_kwargs.get("model")))
    )
    self._apply_default_usage_limits(run_kwargs)
    if self.active_profile.retries is not None:
        # `> retries:` replaces the agent's output-validation retries; tool retries keep theirs.
        run_kwargs["retries"] = {"output": self.active_profile.retries}
    instructions = self.active_profile.call_instructions(
        cast("str | None", run_kwargs.get("instructions"))
    )
    if instructions is not None:
        run_kwargs["instructions"] = instructions
    settings = self.active_profile.settings
    # Names Pydantic AI does not know reach a model whose class declares them.
    model_settings = pydantic_model_settings(
        settings,
        effective_model(self, cast("Model | str | None", run_kwargs.get("model")))
        if set(settings) - PYDANTIC_MODEL_SETTING_KEYS
        else None,
    )
    if self.active_profile.effort is not None:
        model_settings["thinking"] = pydantic_effort_value(self.active_profile.effort)
        # OpenAI-specific defaults otherwise take precedence over unified thinking.
        model_settings["openai_reasoning_effort"] = None
    if model_settings:
        existing_settings = run_kwargs.get("model_settings")
        if callable(existing_settings):
            run_kwargs["model_settings"] = _profile_model_settings(
                cast(
                    "Callable[[RunContext[Any]], Mapping[str, Any]]",
                    existing_settings,
                ),
                model_settings,
            )
        elif isinstance(existing_settings, Mapping):
            run_kwargs["model_settings"] = {**existing_settings, **model_settings}
        else:
            run_kwargs["model_settings"] = model_settings
    conversation = self._subagent_conversation_var.get()
    self._apply_conversation_history(run_kwargs, conversation)
    existing_settings = run_kwargs.get("model_settings")
    adapter_conversation = (
        conversation if isinstance(conversation, AdapterConversationContext) else None
    )
    needs_cache_settings = (
        adapter_conversation is not None
        or callable(existing_settings)
        or (
            isinstance(existing_settings, Mapping)
            and has_response_cache_settings(cast("Mapping[str, Any]", existing_settings))
        )
    )
    if not needs_cache_settings:
        selected_model = None
    else:
        selected_model = effective_model(
            self,
            cast("Model | str | None", run_kwargs.get("model")),
        )
    if callable(existing_settings) and selected_model is not None:
        run_kwargs["model_settings"] = _cached_model_settings(
            cast(
                "Callable[[RunContext[Any]], Mapping[str, Any]]",
                existing_settings,
            ),
            model=selected_model,
            conversation=adapter_conversation,
        )
    elif selected_model is not None:
        configured_settings = self.model_settings
        cache_settings = pydantic_cache_settings(
            {
                **(
                    cast("Mapping[str, Any]", configured_settings)
                    if isinstance(configured_settings, Mapping)
                    else {}
                ),
                **(
                    cast("Mapping[str, Any]", existing_settings)
                    if isinstance(existing_settings, Mapping)
                    else {}
                ),
            },
            model=selected_model,
            conversation=adapter_conversation,
        )
        if cache_settings:
            run_kwargs["model_settings"] = cache_settings
    toolsets = self._toolsets_for_run()
    caller_toolsets = _toolset_sequence(run_kwargs.get("toolsets"))
    run_capabilities = [
        *_capability_list(run_kwargs.get("capabilities")),
        *(native.for_framework("pydantic") for native in self.active_profile.native_capabilities),
    ]
    budget = current_run_budget()
    assert_run_budget_supported(
        self,
        opaque_tools=bool(caller_toolsets)
        or bool(self.active_profile.mcp_servers)
        or any((tool.metadata or {}).get("source") == "external" for tool in tool_specs)
        or bool(
            budget is not None
            and budget.has_limit("tool_attempt")
            and (self._has_native_approval_tools() or bring_tools(run_capabilities))
        ),
    )
    if caller_toolsets or toolsets:
        run_kwargs["toolsets"] = [
            *(
                _approval_required_toolset(
                    toolset,
                    adapter_shortname=self.shortname,
                )
                for toolset in caller_toolsets
            ),
            *(toolsets or ()),
        ]
    capabilities = run_capabilities
    from kedi.agent_adapter.request.retry import request_retry_limit

    from .closed_tool import ClosedTool
    from .fallback import RequestFallbackCapability
    from .model_ids import ModelIdRetries
    from .request_retry import RequestRetryCapability
    from .system_prompt import AnthropicSystemPrompt
    from .typed_output import MapAnswers

    if budget is not None:
        from .budget import ModelAdmissionCapability

        capabilities = _with_capability(
            capabilities, ModelAdmissionCapability, ModelAdmissionCapability
        )

    alternatives = self.active_profile.fallback_models
    if alternatives is None:
        alternatives = self.fallback_models
    if alternatives:
        capabilities = _with_capability(
            capabilities,
            RequestFallbackCapability,
            lambda: RequestFallbackCapability(
                [
                    self._resolve_model(model) if isinstance(model, str) else model
                    for model in alternatives
                ]
            ),
        )

    capabilities = _with_capability(
        capabilities,
        RequestRetryCapability,
        lambda: RequestRetryCapability(
            request_retry_limit(self.active_profile.settings, self.request_retries)
        ),
    )
    capabilities = _with_capability(capabilities, ModelIdRetries, ModelIdRetries)
    capabilities = _with_capability(capabilities, ClosedTool, ClosedTool)
    capabilities = _with_capability(capabilities, MapAnswers, MapAnswers)
    # After the two that settle which tools a request offers.
    capabilities = _with_capability(capabilities, AnthropicSystemPrompt, AnthropicSystemPrompt)
    from .user_capabilities import deferred_run_capabilities

    deferred = deferred_run_capabilities(self, tool_specs)
    if deferred:
        capabilities.extend(deferred)
    if self.active_history_processor is not None:
        from .history_processing import reject_conflicting_history_capabilities

        reject_conflicting_history_capabilities(capabilities)
        reject_conflicting_history_capabilities(self._agent_init_kwargs.get("capabilities"))
    if self.active_tool_reason:
        from .reason import ToolReasonCapability

        capabilities = _with_capability(
            capabilities, ToolReasonCapability, lambda: ToolReasonCapability(self)
        )
    approval_resolution = self.active_approval_resolution
    dispatcher = current_hook_dispatcher()
    if (
        self.active_profile.capabilities
        or any((tool.metadata or {}).get("source") != "external" for tool in tool_specs)
        or (
            dispatcher is not None
            and any(
                dispatcher.handlers_for(event)
                for event in (
                    "pre_tool_use",
                    "post_tool_use",
                    "post_tool_use_failure",
                    "post_tool_result_failure",
                )
            )
        )
    ):
        capabilities = _with_capability(
            capabilities,
            _KediHookCapability,
            lambda: _KediHookCapability(self),
        )
    # Every run lowers tool media; artifact admission applies only inside a Kedi scope.
    capabilities = _with_capability(
        capabilities,
        _KediToolResultCapability,
        lambda: _KediToolResultCapability(
            self,
            frozenset(tool.name for tool in tool_specs if tool.deferred_capability is not None),
        ),
    )
    codemode = normalize_codemode_settings(
        self.active_profile.codemode or getattr(self, "codemode", None)
    )
    submissions = request_submissions()
    if submissions is not None and (codemode is None or not codemode.enabled):
        raise ValueError("submit_outputs requires CodeMode to be enabled")
    if codemode is not None and codemode.enabled:
        if approval_resolution == "external":
            raise ValueError(
                "Pydantic CodeMode requires inline Kedi approval resolution; "
                "external deferred approval is not supported inside execute_code"
            )
        capabilities = _with_capability(
            capabilities,
            PydanticCodeModeCapability,
            lambda: pydantic_code_mode_capability(
                limits=CodeModeLimits(**codemode.limit_values()),
                preload_tools=codemode.preload_tools,
                submissions=submissions,
                snapshots=run_sandbox_snapshots(codemode),
            ),
        )
    if submissions is not None:
        # The turn's result is the submitted fields; its final text may be empty.
        run_kwargs["output_type"] = str | None
        capabilities = _with_capability(
            capabilities,
            _SubmittedOutputValidation,
            lambda: _SubmittedOutputValidation(submissions),
        )
    guards = self.active_profile.guards
    if guards is not None and guards.output:
        capabilities = _with_capability(
            capabilities,
            _OutputGuardCorrection,
            lambda: _OutputGuardCorrection(guards.output, submissions),
        )
    # Always there: a capability can bring its tools once the run has started.
    if approval_resolution == "kedi":
        capabilities = self._with_deferred_approval_capability(capabilities)
    else:
        capabilities = self._with_external_approval_capability(capabilities)
    capabilities = _with_capability(capabilities, ApprovalGate, lambda: ApprovalGate(self))
    capabilities = _with_capability(
        capabilities, _KediEmptyToolResultCapability, _KediEmptyToolResultCapability
    )
    if any((tool.metadata or {}).get("required_before_output") is True for tool in tool_specs):
        capabilities = _with_capability(
            capabilities,
            _KediRequiredToolCapability,
            _KediRequiredToolCapability,
        )
    compaction = self.active_profile.compaction
    if (
        self.active_profile.history is True
        and compaction is not None
        and compaction.mode == "native"
    ):
        selected_model = effective_model(
            self,
            cast("Model | str | None", run_kwargs.get("model")),
        )
        capabilities = with_pydantic_native_compaction(
            capabilities,
            model=selected_model,
            settings=compaction,
        )
    from kedi import _durability

    hook = _durability._active()
    if hook is not None:
        # A durability hook (#119) sees each request and tool call; without one, nothing changes.
        from .durability import KediDurabilityCapability

        capabilities = _with_capability(
            capabilities,
            KediDurabilityCapability,
            lambda: KediDurabilityCapability(
                hook,
                self._tool_spec,
                _durability._model_name(
                    effective_model(self, cast("Model | str | None", run_kwargs.get("model")))
                ),
            ),
        )
    run_kwargs["capabilities"] = self._with_telemetry_capability(capabilities)
    return run_kwargs


def _apply_default_usage_limits(
    self: PydanticAdapter[Any, Any], run_kwargs: dict[str, object]
) -> None:
    if run_kwargs.get("usage_limits") is None:
        default = getattr(self, "_default_usage_limits", None)
        run_kwargs["usage_limits"] = agent_call_limits() if default is None else default


def _with_telemetry_capability(
    self: PydanticAdapter[Any, Any], existing: object | None
) -> list[Any]:
    from kedi.telemetry import owns_native_spans

    if existing is None:
        capabilities: list[Any] = []
    elif isinstance(existing, (list, tuple)):
        capabilities = list(existing)
    else:
        raise TypeError("Pydantic AI capabilities must be a list or tuple.")
    if (
        owns_native_spans("pydantic", "run_agent")
        and self.native_telemetry_enabled("run_agent")
        and not any(isinstance(capability, _KediTelemetryCapability) for capability in capabilities)
    ):
        capabilities.append(_KediTelemetryCapability())
    return capabilities


def _capability_list(existing: object | None) -> list[Any]:
    if existing is None:
        return []
    if not isinstance(existing, (list, tuple)):
        raise TypeError("Pydantic AI capabilities must be a list or tuple.")
    return list(existing)


def _with_capability(
    existing: object | None,
    capability_type: type[Any],
    factory: Callable[[], Any],
) -> list[Any]:
    capabilities = _capability_list(existing)
    if not any(isinstance(capability, capability_type) for capability in capabilities):
        capabilities.append(factory())
    return capabilities


def _profile_model_settings(
    settings_factory: Callable[[RunContext[Any]], Mapping[str, Any]],
    profile_settings: Mapping[str, Any],
) -> Callable[[RunContext[Any]], dict[str, Any]]:
    def merged(ctx: RunContext[Any]) -> dict[str, Any]:
        return {**settings_factory(ctx), **profile_settings}

    return merged


def _cached_model_settings(
    settings_factory: Callable[[RunContext[Any]], Mapping[str, Any]],
    *,
    model: object,
    conversation: AdapterConversationContext | None,
) -> Callable[[RunContext[Any]], dict[str, Any]]:
    def merged(ctx: RunContext[Any]) -> dict[str, Any]:
        return pydantic_cache_settings(
            settings_factory(ctx),
            model=model,
            conversation=conversation,
        )

    return merged


def _agent_for_produce(self: PydanticAdapter[Any, Any]) -> Agent[Any, Any]:
    from kedi.tool_context import inside_kedi_tool_call

    if not inside_kedi_tool_call() and self._isolated_run_depth.get() == 0:
        return self
    # A call made inside a tool runs on an agent without the adapter's constructor tools and
    # toolsets: it gets them through its per-run toolsets, with approval.
    init_kwargs = {
        name: value
        for name, value in self._agent_init_kwargs.items()
        if name not in {"tools", "toolsets"}
    }
    # The adapter's own model, not another one from its ID: that would keep the SDK's retries.
    return GatedAgent(self.model, **init_kwargs)
