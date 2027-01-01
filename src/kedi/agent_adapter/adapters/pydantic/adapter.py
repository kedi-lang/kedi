from __future__ import annotations

import inspect
from collections.abc import AsyncGenerator, Callable
from contextlib import (
    AbstractAsyncContextManager,
    ExitStack,
    asynccontextmanager,
    contextmanager,
    nullcontext,
)
from contextvars import ContextVar
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Generator, Literal, Mapping, Sequence, cast, overload

from pydantic import TypeAdapter, ValidationError
from pydantic_ai import (
    Agent,
    AgentModelSettings,
    AgentRetries,
    AgentSpec,
    CancellationToken,
    Conversation,
    ModelRetry,
)
from pydantic_ai.agent.abstract import AgentInstructions, AgentMetadata, RunOutputDataT
from pydantic_ai.capabilities import (
    AgentCapability,
)
from pydantic_ai.messages import (
    BinaryImage,
    ModelMessage,
    UserContent,
)
from pydantic_ai.models import KnownModelName, Model
from pydantic_ai.output import OutputDataT, OutputSpec, TextOutput
from pydantic_ai.run import AgentRun
from pydantic_ai.tools import (
    AgentDepsT,
    DeferredToolResults,
    RunContext,
    ToolDefinition,
)
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from typing_extensions import Self

from kedi.agent_adapter.adapters.pydantic import hooks as _hooks
from kedi.agent_adapter.adapters.pydantic import messages as _messages
from kedi.agent_adapter.adapters.pydantic import run_config as _run_config
from kedi.agent_adapter.adapters.pydantic import tools as _tools
from kedi.agent_adapter.adapters.pydantic.approval_gate import bring_tools
from kedi.agent_adapter.adapters.pydantic.budget import budget_model
from kedi.agent_adapter.adapters.pydantic.capabilities import (
    _KediDeferredApprovalCapability,
    _KediExternalApprovalCapability,
    _SubagentOutputValidation,
    agent_event_capabilities,
)
from kedi.agent_adapter.adapters.pydantic.compat import (
    application_toolset_count,
    effective_model,
    has_application_tools,
    infer_agent_name,
)
from kedi.agent_adapter.adapters.pydantic.run_config import (
    _responses_session_model,
    _with_capability,
)
from kedi.agent_adapter.adapters.pydantic.tools import (
    _DEFAULT_TOOL_RETRIES,
    PydanticApprovalResolution,
    _external_tool_spec,
    pydantic_tool_from_spec,
)
from kedi.agent_adapter.approvals.policy import ApprovalPolicy
from kedi.agent_adapter.compaction.archive import HistoryArchiveSettings
from kedi.agent_adapter.conversation import AdapterConversationContext
from kedi.agent_adapter.direct import DirectOutput
from kedi.agent_adapter.events import agent_event_run, current_agent_run_identity
from kedi.agent_adapter.history.processing import (
    HistoryProcessorCallback,
    HistoryProcessorCondition,
    HistoryProcessorRunner,
    warn_history_processor_cache,
)
from kedi.agent_adapter.hooks import (
    HookHandler,
    HookRegistrationMixin,
    ToolOrigin,
    hooked_agent_run,
    native_agent_hook_run,
)
from kedi.agent_adapter.invocation import InvocationUsage, invocation_observer, report_invocation
from kedi.agent_adapter.meta import (
    AdapterCapabilities,
    AgentAdapterKind,
    HookCapabilities,
    TemplatePromptMode,
)
from kedi.agent_adapter.model_resolution import resolve_pydantic_model
from kedi.agent_adapter.models import (
    close_typesafe_model_current,
    is_decision_model_id,
    model_factory,
    model_template_prompt_mode,
    pydantic_model_id,
    without_sdk_retries,
)
from kedi.agent_adapter.output_schema import build_output_model
from kedi.agent_adapter.pydantic_decisions import adopt_decision_model
from kedi.agent_adapter.request.context import tool_media_scope
from kedi.agent_adapter.request.media import (
    media_validation_context,
    no_image_to_name,
    request_attaches,
    tools_may_return_media,
)
from kedi.agent_adapter.responses_session import model_responses_session as _model_responses_session
from kedi.agent_adapter.responses_session import model_responses_turn as _model_responses_turn
from kedi.agent_adapter.subagents import (
    SubagentConversationContext,
    SubagentExecutionRequest,
    SubagentOutputState,
)
from kedi.agent_adapter.subagents.attempts import DelegationFailurePolicy, delegation_scope
from kedi.agent_adapter.subagents.limits import SubagentUsageLimits
from kedi.agent_adapter.tools.execution import (
    with_required_before_output,
)
from kedi.agent_adapter.tools.scope import (
    ToolScope,
    required_tool_call_scope,
)
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import AgentProfile, CodeModeSettings, adapter_codemode_settings
from kedi.agent_profile.settings import (
    KEDI_RUNTIME_SETTING_KEYS,
    PYDANTIC_MODEL_SETTING_KEYS,
    media_limit_bytes,
    pydantic_model_settings,
    speech_voice,
    tool_reason_enabled,
)
from kedi.errors import validation_summary
from kedi.resolved_types import ResolvedKediType
from kedi.run_budget import current_run_budget

if TYPE_CHECKING:
    from pydantic_ai.tools import Tool as PydanticTool

    from kedi.packages.adapters import PackageModel


def _takes_tools(model: object) -> bool:
    """Whether a configured model accepts function tools, judged without a provider."""

    if isinstance(model, Model):
        return bool(model.profile.get("supports_tools", True))
    if isinstance(model, str):
        from pydantic_ai.models import infer_model_profile

        return bool(infer_model_profile(model).get("supports_tools", True))
    return True


def _named_image(text: str) -> Any:
    """The image a model names in plain text: a model that may draw instead is not made to call
    the output tool."""

    from kedi.media import Image

    try:
        return TypeAdapter(Image).validate_python(text, context=media_validation_context())
    except ValidationError as exc:
        raise ModelRetry(f"{validation_summary(exc)}. Write only the name, or draw it.") from exc


def _with_media_names(context: Any) -> Callable[[RunContext[Any]], Any]:
    """The agent's validation context with the current request's media names added."""

    def build(run_context: RunContext[Any]) -> Any:
        own = context(run_context) if callable(context) else context
        return media_validation_context(own)

    return build


class PydanticAdapter(HookRegistrationMixin, Agent[AgentDepsT, OutputDataT]):
    """
    Adapter to use Pydantic AI agents.
    """

    kind: AgentAdapterKind = "agent-framework"
    shortname = "pydantic"
    native_framework = "pydantic"
    supports_native_subagent_resume = True
    fallback_models: tuple[Model | str, ...] = ()
    approval_resolution: PydanticApprovalResolution
    subagent_approval_resolution: PydanticApprovalResolution | None
    capabilities = AdapterCapabilities(
        supports_capabilities=True,
        supports_deferred_tools=True,
        supports_structured_output=True,
        supports_tool_registration=True,
        supports_mcp=True,
        supports_profile_override=True,
        supports_model_override=True,
        supports_model_fallback=True,
        supports_effort=True,
        supports_settings=True,
        supports_codemode=True,
        supports_codemode_submit_outputs=True,
        supports_native_approvals=True,
        supports_native_approval_handler=True,
        supports_subagents=True,
        supports_background_subagents=True,
        supports_live_subagent_input=hasattr(AgentRun, "enqueue"),
        supports_subagent_interrupt=hasattr(AgentRun, "enqueue"),
        supports_artifacts=True,
        supports_native_artifacts=True,
        supports_stateful_history=True,
        supports_history_replay=True,
        supports_history_processing=True,
        supports_native_compaction=True,
        supports_stream_events=True,
        supports_text_deltas=True,
        supports_audio_deltas=True,
        supports_partial_outputs=True,
        supports_sessions=True,
        supports_request_budget=True,
        supports_tool_attempt_budget=True,
        supports_input_token_budget=True,
        supports_token_usage=True,
        supports_media_input=True,
        supports_image_output=True,
        supports_audio_output=True,
        hooks=HookCapabilities.full(
            tool_bridge="native",
            tool_origins=frozenset({"kedi", "mcp", "adapter_native"}),
        ),
        settings=PYDANTIC_MODEL_SETTING_KEYS | KEDI_RUNTIME_SETTING_KEYS,
    )

    def native_telemetry_enabled(self, operation: str) -> bool:
        """Report per-agent native ownership without relying on process-global state."""

        return operation in {"run_agent", "chat", "call_tool"} and self.instrument is not False

    def speech_runs_natively(self, *, streamed: bool) -> bool:
        """Never: speech runs in a realtime session or one model request, outside any agent run,
        so Pydantic AI's instrumentation does not see it."""

        return False

    def supports_artifact_contract(self, profile: AgentProfile) -> bool:
        """Return whether the active model can receive artifact management tools.

        Decision models and models that take no tools (image models, for example) cannot.
        """

        if profile.package_model is not None:
            assert profile.model is not None
            return _takes_tools(self._resolve_model(profile.model, profile.package_model))
        if profile.model is not None:
            return not is_decision_model_id(profile.model) and _takes_tools(profile.model)
        model = getattr(self, "_agent_model_arg", None)
        return model_template_prompt_mode(model) != "decision" and _takes_tools(model)

    def template_prompt_mode(self, profile: AgentProfile) -> TemplatePromptMode:
        from .compat import configured_prompt_model

        # The model this profile's request runs on: the one its own override selects (a judge or
        # a tool's template inside an agent run names its model), else the one already in force.
        override = self._profile_override_kwargs(profile).get("model")
        model = override if override is not None else configured_prompt_model(self, profile.model)
        if isinstance(model, str) and not is_decision_model_id(model):
            # An embedding's resolver (a notebook's) may build a custom model for this id, and
            # that model's own `kedi_prompt_mode` decides.
            model = resolve_pydantic_model(pydantic_model_id(model))
        return model_template_prompt_mode(model)

    @classmethod
    def for_conformance(cls, base_url: str) -> Self:
        """An adapter on the conformance kit's OpenAI-compatible endpoint (``kedi adapter check``)."""

        from openai import AsyncOpenAI
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        # A request budget counts every request, so the client makes no hidden retries.
        client = AsyncOpenAI(base_url=f"{base_url}/v1", api_key="conformance", max_retries=0)
        provider = OpenAIProvider(openai_client=client)
        return cls(OpenAIChatModel("conformance", provider=provider), request_retries=0)

    def __init__(
        self,
        model: str | Model | None = None,
        *,
        model_settings: dict[str, Any] | None = None,
        fallback_models: Sequence[Model | str] | None = None,
        approval_resolution: PydanticApprovalResolution = "kedi",
        subagent_approval_resolution: PydanticApprovalResolution | None = None,
        subagent_failure_policy: DelegationFailurePolicy = "fail_closed",
        codemode: bool | CodeModeSettings = False,
        query_artifact: bool = False,
        tool_reason: bool = False,
        request_retries: int = 2,
        media_limit: int | None = None,
        hook_handler: HookHandler | None = None,
        default_usage_limits: UsageLimits | None = None,
        history_archive: HistoryArchiveSettings | None = None,
        history_processor: HistoryProcessorCallback[ModelMessage] | None = None,
        history_processor_condition: HistoryProcessorCondition | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the native Pydantic AI adapter.

        ``model`` may be LiteLLM-style (``vendor/a/b``) or Pydantic-style
        (``vendor:a/b``). ``approval_resolution='kedi'`` resolves deferred tool
        calls with the active Kedi policy. ``'external'`` keeps those calls
        deferred for an outer controller such as an ACP runtime.
        """
        self._init_hook_registration(hook_handler)
        if not isinstance(query_artifact, bool):
            raise TypeError("query_artifact must be a boolean")
        self.query_artifact = query_artifact
        if not isinstance(tool_reason, bool):
            raise TypeError("tool_reason must be a boolean")
        self.tool_reason = tool_reason
        from kedi.agent_adapter.request.retry import request_retry_limit

        self.request_retries = request_retry_limit({}, request_retries)
        from .fallback import fallback_models as normalize_fallback_models

        self.fallback_models = normalize_fallback_models(fallback_models)
        self.media_limit = media_limit_bytes({}, default=media_limit)
        self._tool_reasons_var: ContextVar[dict[str, str | None]] = ContextVar(
            f"kedi_pydantic_tool_reasons_{id(self)}", default={}
        )
        self._tool_scope = ToolScope()
        self._tool_spec_scope = ToolScope()
        self._profile_stack_var: ContextVar[tuple[AgentProfile, ...]] = ContextVar(
            f"kedi_pydantic_profile_stack_{id(self)}",
            default=(),
        )
        # Set while a profile has moved requests to another model: the model in force before
        # (a native override, or None for the adapter's own model), in a 1-tuple.
        self._model_before_profiles_var: ContextVar[tuple[object | None] | None] = ContextVar(
            f"kedi_pydantic_model_before_profiles_{id(self)}",
            default=None,
        )
        self._isolated_run_depth: ContextVar[int] = ContextVar(
            f"kedi_pydantic_isolated_run_depth_{id(self)}",
            default=0,
        )
        self._approval_ceiling_var: ContextVar[tuple[ApprovalPolicy | None, ...]] = ContextVar(
            f"kedi_pydantic_approval_ceiling_{id(self)}",
            default=(),
        )
        self._approval_resolution_var: ContextVar[PydanticApprovalResolution | None] = ContextVar(
            f"kedi_pydantic_approval_resolution_{id(self)}",
            default=None,
        )
        self._run_tool_specs_var: ContextVar[tuple[ToolSpec, ...] | None] = ContextVar(
            f"kedi_pydantic_run_tool_specs_{id(self)}",
            default=None,
        )
        self._hook_arguments_var: ContextVar[dict[str, dict[str, Any]]] = ContextVar(
            f"kedi_pydantic_hook_arguments_{id(self)}",
            default={},
        )
        self._hook_tools_var: ContextVar[dict[str, tuple[ToolSpec, ToolOrigin]]] = ContextVar(
            f"kedi_pydantic_hook_tools_{id(self)}",
            default={},
        )
        self._hook_started_var: ContextVar[dict[str, float]] = ContextVar(
            f"kedi_pydantic_hook_started_{id(self)}",
            default={},
        )
        self._subagent_conversation_var: ContextVar[
            AdapterConversationContext | SubagentConversationContext | None
        ] = ContextVar(
            f"kedi_pydantic_subagent_conversation_{id(self)}",
            default=None,
        )
        self._subagent_output_state_var: ContextVar[SubagentOutputState | None] = ContextVar(
            f"kedi_pydantic_subagent_output_state_{id(self)}",
            default=None,
        )
        if subagent_failure_policy not in {"recover", "fail_closed"}:
            raise ValueError(f"Unknown subagent failure policy: {subagent_failure_policy!r}")
        if approval_resolution not in {"kedi", "external"}:
            raise ValueError(f"Unknown approval resolution owner: {approval_resolution!r}")
        if subagent_approval_resolution not in {None, "kedi", "external"}:
            raise ValueError(
                f"Unknown subagent approval resolution owner: {subagent_approval_resolution!r}"
            )
        self.approval_resolution = approval_resolution
        self.subagent_approval_resolution = subagent_approval_resolution
        self._subagent_failure_policy: DelegationFailurePolicy = subagent_failure_policy
        self._default_usage_limits = default_usage_limits
        self.codemode = adapter_codemode_settings(codemode)
        self._model_overrides: dict[tuple[PackageModel | None, str], Model] = {}
        logical_model = model if isinstance(model, str) else None
        if isinstance(model, str):
            model = self._resolve_model(model)
        else:
            model = adopt_decision_model(model)
        self._agent_model_arg = model
        self._default_model = logical_model
        if model_settings:
            # Native constructor settings include provider-specific keys, unlike DSL settings.
            kwargs["model_settings"] = dict(model_settings)
        kwargs.setdefault("retries", {"tools": _DEFAULT_TOOL_RETRIES})
        from kedi.agent_adapter.adapters.pydantic.history_processing import (
            PydanticHistoryMessageCodec,
            PydanticHistoryProcessingCapability,
            reject_conflicting_history_capabilities,
        )

        self._default_history_processor = history_processor
        self._default_history_processor_condition = history_processor_condition
        if history_processor is not None:
            reject_conflicting_history_capabilities(kwargs.get("capabilities"))
        self._history_processor_runner = HistoryProcessorRunner(
            history_processor,
            PydanticHistoryMessageCodec(),
            history_processor_condition,
        )
        if history_processor is not None:
            warn_history_processor_cache()
        self._history_archive = history_archive
        if history_archive is not None:
            from kedi.agent_adapter.compaction.pydantic_archive import (
                PydanticArtifactHistoryCapability,
            )

            kwargs["capabilities"] = _with_capability(
                kwargs.get("capabilities"),
                PydanticArtifactHistoryCapability,
                lambda: PydanticArtifactHistoryCapability(
                    history_archive, tools=self._active_tool_specs
                ),
            )
        kwargs["capabilities"] = _with_capability(
            kwargs.get("capabilities"),
            PydanticHistoryProcessingCapability,
            lambda: PydanticHistoryProcessingCapability(self._history_processor_runner),
        )
        # A media-typed output field or tool argument the model writes names one of its
        # request's media.
        kwargs["validation_context"] = _with_media_names(kwargs.get("validation_context"))
        self._agent_init_kwargs = dict(kwargs)
        super().__init__(model, **kwargs)
        # Pydantic AI may build the default model now, from the ID Kedi gave it.
        built = getattr(self, "_model", None)
        if isinstance(model, str) and isinstance(built, Model):
            without_sdk_retries(built)

    @staticmethod
    def _validate_required_tool_calls(output: Any) -> Any:
        return _tools._validate_required_tool_calls(output)

    @contextmanager
    def tool_scope(self, tools: Sequence[Any] = ()) -> Generator[None, None, None]:
        """Register Pydantic tools and their Kedi metadata in one lexical scope."""
        with (
            self._tool_scope.tool_scope(),
            self._tool_spec_scope_for_current_adapter().tool_scope(),
        ):
            for tool in tools:
                self.register_tool(cast(ToolSpec, tool))
            yield

    def register_tool(self, tool: ToolSpec) -> None:
        tool = with_required_before_output(tool)
        native_tool = pydantic_tool_from_spec(tool)
        self._tool_scope.register_tool(native_tool)
        self._tool_spec_scope_for_current_adapter().register_tool(tool)

    @property
    def scoped_tools(self) -> tuple[PydanticTool[Any], ...]:
        return cast("tuple[PydanticTool[Any], ...]", self._tool_scope.scoped_tools)

    @property
    def scoped_tool_specs(self) -> tuple[ToolSpec, ...]:
        return cast(
            "tuple[ToolSpec, ...]", self._tool_spec_scope_for_current_adapter().scoped_tools
        )

    def _tool_spec(self, name: str) -> ToolSpec | None:
        """The scoped tool named ``name``."""
        return next((spec for spec in self.scoped_tool_specs if spec.name == name), None)

    @contextmanager
    def isolated_run(self) -> Generator[None, None, None]:
        """Run a nested agent with only the tools registered in the current scope."""
        depth = self._isolated_run_depth
        token = depth.set(depth.get() + 1)
        try:
            yield
        finally:
            depth.reset(token)

    @contextmanager
    def subagent_scope(self, request: SubagentExecutionRequest) -> Generator[None, None, None]:
        token = self._subagent_conversation_var.set(request.conversation)
        output_token = self._subagent_output_state_var.set(request.output_state)
        approval_token = self._approval_resolution_var.set(
            self.subagent_approval_resolution or self.approval_resolution
        )
        try:
            with (
                self.tool_scope(request.tools),
                self.profile_override(request.profile),
                self.approval_ceiling(request.approval_ceiling),
                self.isolated_run(),
            ):
                yield
        finally:
            self._subagent_output_state_var.reset(output_token)
            self._approval_resolution_var.reset(approval_token)
            self._subagent_conversation_var.reset(token)

    @property
    def active_approval_resolution(self) -> PydanticApprovalResolution:
        """Return the task-local approval owner for the active agent run."""

        resolution_var = getattr(self, "_approval_resolution_var", None)
        active = resolution_var.get() if resolution_var is not None else None
        return active or getattr(self, "approval_resolution", "kedi")

    @contextmanager
    def conversation_scope(
        self,
        conversation: AdapterConversationContext | None,
    ) -> Generator[None, None, None]:
        token = self._subagent_conversation_var.set(conversation)
        try:
            yield
        finally:
            self._subagent_conversation_var.reset(token)

    @staticmethod
    def estimate_history_tokens(state: Mapping[str, Any]) -> int:
        from .budget import estimate_history_tokens

        return estimate_history_tokens(state)

    @asynccontextmanager
    async def responses_session(self) -> AsyncGenerator[None]:
        """Own one Responses connection across sequential runs in the current task."""
        model = _responses_session_model(self, None)
        if model is None:
            raise TypeError("The active model does not support Responses sessions.")
        async with _model_responses_session(model):
            yield

    @staticmethod
    def subagent_run_kwargs(limits: SubagentUsageLimits) -> dict[str, Any]:
        return {"usage_limits": limits.to_pydantic()}

    @hooked_agent_run("template")
    async def produce_subagent(
        self,
        *,
        template: str,
        output_schema: dict[str, Any],
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        from pydantic_ai.output import StructuredDict

        output_state = self._subagent_output_state_var.get()
        kwargs["capabilities"] = _with_capability(
            kwargs.get("capabilities"),
            _SubagentOutputValidation,
            lambda: _SubagentOutputValidation(output_schema, output_state),
        )
        transport_schema = deepcopy(output_schema)
        if (
            transport_schema.get("title") == "KediSubagentResult"
            and isinstance(transport_schema.get("properties"), dict)
            and isinstance(transport_schema["properties"].get("task_summary"), dict)
            and transport_schema["properties"]["task_summary"].get("maxLength") == 1000
        ):
            summary = transport_schema["properties"]["task_summary"]
            summary.pop("maxLength")
            summary["description"] = summary.get("description", "") + " Maximum 1000 characters."
        result = await self.produce(
            template=template,
            output_type=cast(Any, StructuredDict(transport_schema)),
            **kwargs,
        )
        if not isinstance(result, Mapping):
            raise TypeError("Pydantic subagent structured output must be an object")
        return cast(Mapping[str, Any], result)

    @contextmanager
    def approval_ceiling(
        self,
        policies: Sequence[ApprovalPolicy | None],
    ) -> Generator[None, None, None]:
        stack_var = self._approval_ceiling_for_current_adapter()
        token = stack_var.set(tuple(policies))
        try:
            yield
        finally:
            stack_var.reset(token)

    @property
    def active_profile(self) -> AgentProfile:
        stack_var = getattr(self, "_profile_stack_var", None)
        stack = stack_var.get() if stack_var is not None else ()
        return stack[-1] if stack else AgentProfile.empty()

    @property
    def active_history_processor(self) -> HistoryProcessorCallback[ModelMessage] | None:
        policy = self.active_profile.history_processing
        return (
            policy.resolve(self._default_history_processor)[0]
            if policy is not None
            else self._default_history_processor
        )

    @property
    def active_history_processor_condition(self) -> HistoryProcessorCondition | None:
        policy = self.active_profile.history_processing
        return (
            policy.resolve(self._default_history_processor)[1]
            if policy is not None
            else self._default_history_processor_condition
        )

    @property
    def active_tool_reason(self) -> bool:
        return tool_reason_enabled(
            self.active_profile.settings, default=getattr(self, "tool_reason", False)
        )

    @property
    def active_media_limit(self) -> int | None:
        return media_limit_bytes(
            self.active_profile.settings, default=getattr(self, "media_limit", None)
        )

    @staticmethod
    def type_builder(output_schema: dict[str, ResolvedKediType]) -> type[OutputDataT]:
        """
        Type builder to create a Pydantic model from a given output schema.
        Args:
            output_schema (dict): A dictionary defining the output schema.
        Returns:
            type: A Pydantic model class based on the provided schema.
        """
        return cast(
            type[OutputDataT],
            build_output_model(output_schema),
        )

    @hooked_agent_run("template")
    async def produce(
        self,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        output_type: type[Any] | None = None,
        **kwargs,
    ) -> OutputDataT:
        """
        Invoke the Pydantic AI agent with the provided template and output schema.
        """
        if not output_schema and output_type is None:
            raise ValueError("Output spec must be provided.")
        if output_schema:
            output_type = self.type_builder(output_schema)
        from kedi.agent_adapter.request.media import output_media_kind

        output_media = output_media_kind(output_type)
        agent = self._agent_for_produce()
        if output_media == "audio":
            return cast(OutputDataT, await self._speak(agent, template, kwargs))
        run_kwargs: dict[str, object] = {"output_type": output_type, **kwargs}
        self._apply_default_usage_limits(run_kwargs)
        tool_specs = self._tool_specs_for_run(run_kwargs)
        if agent is not self:
            run_kwargs = self._run_kwargs(run_kwargs, tool_specs=tool_specs)
            run_kwargs.update(self._profile_override_kwargs(self.active_profile))
            self._add_nested_native_toolsets(run_kwargs)
        draws = False
        if output_media == "image":
            model = effective_model(agent, cast("Model | str | None", run_kwargs.get("model")))
            draws = self._image_output(model, run_kwargs, tool_specs)
        result = await self._run_agent(
            agent,
            template,
            run_kwargs,
            tool_specs=tool_specs,
            emit_final=False,
        )
        _messages._capture_typesafe_decision_evidence(result)
        if draws:
            from kedi.media import as_media

            return cast(OutputDataT, as_media(result.output))
        return result.output

    def _image_output(
        self, model: Model, run_kwargs: dict[str, object], tool_specs: Sequence[ToolSpec]
    ) -> bool:
        """Set up ``[img: Image] << ...`` for ``model``; return whether the model may draw.

        An image model draws the image. A model that also takes tools (OpenAI Responses) may
        instead name an image of its request, such as one a tool returned, when there is one
        to name. Any other model names one; it fails before the request when there is nothing
        it could name.
        """

        from kedi.media import Image, MediaError

        label = f"{model.system}:{model.model_name}"
        returning = [spec.name for spec in tool_specs if tools_may_return_media((spec,))]
        may_name = bool(returning) or self._may_return_media() or request_attaches("image")
        if not model.profile.get("supports_image_output", False):
            if not may_name:
                raise no_image_to_name(
                    label, example="google:gemini-2.5-flash-image or an OpenAI Responses model"
                )
            return False
        if not model.profile.get("supports_tools", True):
            if returning:
                raise MediaError(
                    f"Model {label} draws images and takes no tools, so it cannot call "
                    f"{', '.join(returning)}; to return an image a tool gives, use a model that "
                    "takes tools"
                )
            may_name = False
        run_kwargs["output_type"] = (
            [BinaryImage, Image, TextOutput(_named_image)] if may_name else BinaryImage
        )
        return True

    def _may_return_media(self) -> bool:
        """Whether a tool outside Kedi's registrations may return media to name: a constructor
        toolset, an MCP server, or ``read_artifact`` over archived history."""

        return (
            self._has_native_approval_tools()
            or bool(self.active_profile.mcp_servers or self.active_profile.native_capabilities)
            or self._history_archive is not None
        )

    def open_realtime_session(self, *, voice: str | None) -> AbstractAsyncContextManager[Any]:
        """``> session`` with a realtime model (#248): a Pydantic AI realtime session with the
        active profile's tools and instructions, and the usage it accumulates."""

        from .realtime import open_realtime_session

        return open_realtime_session(self, voice=voice)

    async def _speak(self, agent: Agent[Any, Any], prompt: str, kwargs: Mapping[str, Any]) -> Any:
        """``[speech: Audio] << Read this aloud.``: one realtime session speaks the reply."""

        from .speech import speak

        selected = kwargs.get("model") or self._profile_override_kwargs(self.active_profile).get(
            "model"
        )
        settings = self.active_profile.settings
        timeout = settings.get("timeout")
        model = effective_model(agent, cast("Model | str | None", selected))
        return await speak(
            prompt,
            model=model,
            instructions=self.active_profile.call_instructions(kwargs.get("instructions")),
            voice=speech_voice(settings),
            timeout=float(timeout) if isinstance(timeout, (int, float)) else None,
            model_settings=pydantic_model_settings(settings, model),
        )

    @hooked_agent_run("prompt")
    async def invoke(self, *, prompt: str, **kwargs: Any) -> str:
        run_kwargs: dict[str, object] = dict(kwargs)
        self._apply_default_usage_limits(run_kwargs)
        agent = self._agent_for_produce()
        tool_specs = self._tool_specs_for_run(run_kwargs)
        if agent is not self:
            run_kwargs = self._run_kwargs(run_kwargs, tool_specs=tool_specs)
            run_kwargs.update(self._profile_override_kwargs(self.active_profile))
            self._add_nested_native_toolsets(run_kwargs)
        result = await self._run_agent(
            agent,
            prompt,
            run_kwargs,
            tool_specs=tool_specs,
            emit_final=True,
        )
        return _final_text(result.output)

    @overload
    def iter(
        self,
        user_prompt: str | Sequence[UserContent] | None = None,
        *,
        output_type: None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: Model | KnownModelName | str | None = None,
        instructions: AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT | None = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        usage: RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal["new"] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
        **native_options: Any,
    ) -> AbstractAsyncContextManager[AgentRun[AgentDepsT, OutputDataT]]: ...

    @overload
    def iter(
        self,
        user_prompt: str | Sequence[UserContent] | None = None,
        *,
        output_type: OutputSpec[RunOutputDataT],
        conversation: Conversation | None = None,
        message_history: Sequence[ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: Model | KnownModelName | str | None = None,
        instructions: AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT | None = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        usage: RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal["new"] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
        **native_options: Any,
    ) -> AbstractAsyncContextManager[AgentRun[AgentDepsT, RunOutputDataT]]: ...

    def iter(
        self,
        user_prompt: str | Sequence[UserContent] | None = None,
        *,
        output_type: OutputSpec[Any] | None = None,
        conversation: Conversation | None = None,
        message_history: Sequence[ModelMessage] | None = None,
        deferred_tool_results: DeferredToolResults | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        model: Model | KnownModelName | str | None = None,
        instructions: AgentInstructions[AgentDepsT] = None,
        deps: AgentDepsT | None = None,
        model_settings: AgentModelSettings[AgentDepsT] | None = None,
        usage_limits: UsageLimits | None = None,
        cancellation_token: CancellationToken | None = None,
        usage: RunUsage | None = None,
        metadata: AgentMetadata[AgentDepsT] | None = None,
        retries: int | AgentRetries | None = None,
        infer_name: bool = True,
        toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] | None = None,
        workspace: WorkspaceBackend | WorkspaceRef | Literal["new"] | None = None,
        spec: dict[str, Any] | AgentSpec | None = None,
        **native_options: Any,
    ) -> AbstractAsyncContextManager[AgentRun[AgentDepsT, Any]]:
        """Apply active Kedi state to every native Pydantic AI run surface."""

        if infer_name and self.name is None:
            infer_agent_name(self, inspect.currentframe())
        return self._iter_with_kedi_state(
            user_prompt,
            {
                "output_type": output_type,
                "conversation": conversation,
                "message_history": message_history,
                "deferred_tool_results": deferred_tool_results,
                "conversation_id": conversation_id,
                "run_id": run_id,
                "model": model,
                "instructions": instructions,
                "deps": deps,
                "model_settings": model_settings,
                "usage_limits": usage_limits,
                "cancellation_token": cancellation_token,
                "usage": usage,
                "metadata": metadata,
                "retries": retries,
                "infer_name": False,
                "toolsets": toolsets,
                "capabilities": capabilities,
                "workspace": workspace,
                "spec": spec,
                # Newer Pydantic AI releases add run options (for example ``timeout``). They are
                # forwarded untouched, so an upstream addition cannot break this override.
                **native_options,
            },
        )

    @asynccontextmanager
    async def _iter_with_kedi_state(
        self,
        user_prompt: str | Sequence[UserContent] | None,
        kwargs: Mapping[str, Any],
    ) -> AsyncGenerator[AgentRun[AgentDepsT, Any]]:
        async with native_agent_hook_run(self, user_prompt) as hooked_prompt:
            tool_specs = self._tool_specs_for_run(kwargs)
            run_kwargs = self._run_kwargs(kwargs, tool_specs=tool_specs)
            conversation = self._subagent_conversation_var.get()
            event_scope = (
                nullcontext(None)
                if current_agent_run_identity() is not None
                else agent_event_run(self.shortname)
            )
            with (
                ExitStack() as model_overrides,
                self._history_processor_runner.run_scope(
                    conversation if isinstance(conversation, AdapterConversationContext) else None,
                    reuse_existing=True,
                    processor=self.active_history_processor,
                    condition=self.active_history_processor_condition,
                ),
                self._run_tool_spec_scope(tool_specs),
                delegation_scope(self._subagent_failure_policy),
                event_scope as event_resolver,
                tool_media_scope(),
            ):
                if event_resolver is not None:
                    capabilities = run_kwargs.get("capabilities")
                    capability_list = list(cast("Sequence[Any]", capabilities or ()))
                    capability_list.extend(agent_event_capabilities(event_resolver))
                    run_kwargs["capabilities"] = capability_list
                selected_model = _responses_session_model(
                    self,
                    cast("Model | str | None", run_kwargs.get("model")),
                )
                from .compat import transport_model_scope

                model_overrides.enter_context(transport_model_scope(self, selected_model))
                if current_run_budget() is not None:
                    run_kwargs["model"] = budget_model(
                        effective_model(self, cast("Model | str | None", run_kwargs.get("model")))
                    )
                async with (
                    _model_responses_turn(selected_model),
                    super().iter(hooked_prompt, **cast(Any, run_kwargs)) as agent_run,
                ):
                    yield agent_run
                    if agent_run.result is not None:
                        self._capture_conversation_messages(
                            conversation, agent_run, response_complete=True
                        )
                        if event_resolver is not None:
                            event_resolver.complete_run(
                                final_text=_final_text(agent_run.result.output)
                            )

    async def _run_agent(
        self,
        agent: Agent[Any, Any],
        prompt: str,
        run_kwargs: dict[str, object],
        *,
        tool_specs: Sequence[ToolSpec] | None = None,
        emit_final: bool = False,
    ) -> Any:
        conversation = self._subagent_conversation_var.get()
        self._apply_conversation_history(run_kwargs, conversation)
        user_prompt = await self._user_prompt(agent, prompt, run_kwargs, conversation)
        if tool_specs is None:
            tool_specs = self._tool_specs_for_run(run_kwargs)
        with (
            ExitStack() as model_overrides,
            self._history_processor_runner.run_scope(
                conversation if isinstance(conversation, AdapterConversationContext) else None,
                processor=self.active_history_processor,
                condition=self.active_history_processor_condition,
            ),
            self._run_tool_spec_scope(tool_specs),
            delegation_scope(self._subagent_failure_policy),
            agent_event_run(self.shortname) as event_resolver,
        ):
            if event_resolver is not None:
                capabilities = run_kwargs.get("capabilities")
                if capabilities is None:
                    capability_list: list[Any] = []
                elif isinstance(capabilities, (list, tuple)):
                    capability_list = list(capabilities)
                else:
                    raise TypeError("Pydantic AI capabilities must be a list or tuple.")
                capability_list.extend(agent_event_capabilities(event_resolver))
                run_kwargs["capabilities"] = capability_list

            observer = invocation_observer()
            usage_value = run_kwargs.get("usage")
            usage = usage_value if isinstance(usage_value, RunUsage) else None
            if observer is not None and usage is None:
                usage = RunUsage()
                run_kwargs["usage"] = usage
            try:
                selected_model = _responses_session_model(
                    agent,
                    cast("Model | str | None", run_kwargs.get("model")),
                )
                from .compat import transport_model_scope

                model_overrides.enter_context(transport_model_scope(agent, selected_model))
                if current_run_budget() is not None:
                    run_kwargs["model"] = budget_model(
                        effective_model(agent, cast("Model | str | None", run_kwargs.get("model")))
                    )
                # This adapter's native iter() owns the turn when agent is self.
                model_scope = _model_responses_session if agent is self else _model_responses_turn
                async with model_scope(selected_model):
                    from kedi.agent_adapter.subagents.control import current_live_input

                    control = current_live_input()
                    if control is None or not self.capabilities.supports("live_subagent_input"):
                        result = await agent.run(user_prompt, **cast(Any, run_kwargs))
                    else:
                        from .live import InputDeliveryCapability, run_with_input

                        delivery = InputDeliveryCapability(control=control)
                        existing_capabilities = run_kwargs.get("capabilities")
                        if existing_capabilities is None:
                            live_capabilities = [delivery]
                        elif isinstance(existing_capabilities, (list, tuple)):
                            live_capabilities = [*existing_capabilities, delivery]
                        else:
                            raise TypeError("Pydantic AI capabilities must be a list or tuple.")
                        live_kwargs = {
                            **run_kwargs,
                            "capabilities": live_capabilities,
                        }
                        result = await run_with_input(
                            agent.iter(user_prompt, **cast(Any, live_kwargs)),
                            control=control,
                            capability=delivery,
                            capture=lambda active: self._capture_conversation_messages(
                                conversation, active
                            ),
                            usage=usage,
                        )
                self._capture_conversation_messages(conversation, result, response_complete=True)
            finally:
                if usage is not None:
                    report_invocation(
                        InvocationUsage(
                            requests=usage.requests,
                            tool_calls=usage.tool_calls,
                            input_tokens=usage.input_tokens,
                            cache_read_tokens=usage.cache_read_tokens,
                            cache_write_tokens=usage.cache_write_tokens,
                            output_tokens=usage.output_tokens,
                            total_tokens=usage.total_tokens,
                            cost_usd=usage.cost,
                        )
                    )
            if event_resolver is not None:
                event_resolver.complete_run(
                    final_text=_final_text(result.output) if emit_final else None
                )
            return result

    async def _user_prompt(
        self,
        agent: Agent[Any, Any],
        prompt: str,
        run_kwargs: Mapping[str, object],
        conversation: AdapterConversationContext | SubagentConversationContext | None,
    ) -> str | list[Any]:
        """Attach the request's media, unless the replayed history already holds it."""
        from kedi.agent_adapter.request import take_prompt_media

        media = take_prompt_media()
        if not media:
            return prompt
        from kedi.agent_adapter.request.media import check_media_limit, history_keeps_media

        from .media import user_prompt

        check_media_limit(media, self.active_media_limit)

        history = run_kwargs.get("message_history")
        reusable = history_keeps_media(
            conversation,
            processor=self.active_history_processor,
            archive=self._history_archive,
            compaction=self.active_profile.compaction,
        )
        return await user_prompt(
            prompt,
            media,
            history=cast("Sequence[Any]", history) if reusable and history else None,
            model=effective_model(agent, cast("Model | str | None", run_kwargs.get("model"))),
        )

    @contextmanager
    def _required_tool_call_scope(self) -> Generator[None, None, None]:
        with required_tool_call_scope(self._active_tool_specs(), inherit=True):
            yield

    @contextmanager
    def _run_tool_spec_scope(self, tool_specs: Sequence[ToolSpec]) -> Generator[None, None, None]:
        yield from _hooks._run_tool_spec_scope(self, tool_specs)

    def _capture_conversation_messages(
        self,
        conversation: AdapterConversationContext | SubagentConversationContext | None,
        result: Any,
        *,
        response_complete: bool = False,
    ) -> None:
        _messages._capture_conversation_messages(
            conversation, result, response_complete=response_complete
        )
        if isinstance(conversation, AdapterConversationContext):
            self._history_processor_runner.capture(
                result.all_messages(), conversation.result_state["pydantic_messages"]
            )

    @staticmethod
    def _apply_conversation_history(
        run_kwargs: dict[str, object],
        conversation: AdapterConversationContext | SubagentConversationContext | None,
    ) -> None:
        return _messages._apply_conversation_history(run_kwargs, conversation)

    def invoke_sync(self, *, prompt: str, **kwargs: Any) -> str:
        from kedi.agent_adapter.execution import run_sync

        model = self._model_for_sync_cleanup()

        async def invoke_and_close() -> str:
            try:
                return await self.invoke(prompt=prompt, **kwargs)
            finally:
                await close_typesafe_model_current(model)

        return run_sync(invoke_and_close())

    def _run_kwargs(
        self,
        kwargs: Mapping[str, Any],
        *,
        tool_specs: Sequence[ToolSpec],
    ) -> dict[str, object]:
        return _run_config._run_kwargs(self, kwargs, tool_specs=tool_specs)

    def _apply_default_usage_limits(self, run_kwargs: dict[str, object]) -> None:
        return _run_config._apply_default_usage_limits(self, run_kwargs)

    def _with_telemetry_capability(self, existing: object | None) -> list[Any]:
        return _run_config._with_telemetry_capability(self, existing)

    def _agent_for_produce(self) -> Agent[Any, Any]:
        return _run_config._agent_for_produce(self)

    def _add_nested_native_toolsets(self, run_kwargs: dict[str, object]) -> None:
        return _tools._add_nested_native_toolsets(self, run_kwargs)

    def _build_toolset_list(
        self, cap_toolsets: Sequence[Any] | None = None, *, ignore_overrides: bool = False
    ) -> list[Any]:
        """Require native approval for every toolset of the application and its capabilities."""
        return _tools._build_toolset_list(self, cap_toolsets, ignore_overrides=ignore_overrides)

    def _application_toolset_count(self) -> int:
        """Count function, user, and dynamic toolsets without capability toolsets."""

        return application_toolset_count(self)

    def _has_native_approval_tools(self) -> bool:
        """Whether constructor or inherited Pydantic toolsets and capabilities can issue a call."""

        return has_application_tools(self) or bring_tools((self.effective_root_capability,))

    def _toolsets_for_run(self) -> list[Any] | None:
        return _tools._toolsets_for_run(self)

    def _tool_specs_for_run(self, run_kwargs: Mapping[str, Any]) -> tuple[ToolSpec, ...]:
        return _tools._tool_specs_for_run(self, run_kwargs)

    def _active_tool_specs(self) -> tuple[ToolSpec, ...]:
        """The Kedi tools in scope, and in a run also those that only this run was given."""
        specs = self._run_tool_specs_var.get()
        return self.scoped_tool_specs if specs is None else specs

    def _with_deferred_approval_capability(self, existing: object | None) -> list[Any]:
        return _with_capability(
            existing,
            _KediDeferredApprovalCapability,
            lambda: _KediDeferredApprovalCapability(self),
        )

    def _with_external_approval_capability(self, existing: object | None) -> list[Any]:
        return _with_capability(
            existing,
            _KediExternalApprovalCapability,
            lambda: _KediExternalApprovalCapability(self),
        )

    def _tool_spec_for_call(self, tool_name: str) -> ToolSpec:
        known_tools = {tool.name: tool for tool in self._active_tool_specs()}
        return known_tools.get(tool_name, _external_tool_spec(tool_name))

    def _hook_tool_for_call(
        self,
        tool_name: str,
        tool_def: ToolDefinition,
    ) -> tuple[ToolSpec, ToolOrigin]:
        return _hooks._hook_tool_for_call(self, tool_name, tool_def)

    def _remember_hook_tool(
        self,
        tool_call_id: str,
        tool: ToolSpec,
        origin: ToolOrigin,
    ) -> None:
        return _hooks._remember_hook_tool(self, tool_call_id, tool, origin)

    def _hook_tool_for_call_id(
        self,
        tool_call_id: str,
        fallback: tuple[ToolSpec, ToolOrigin],
        *,
        consume: bool = False,
    ) -> tuple[ToolSpec, ToolOrigin]:
        return _hooks._hook_tool_for_call_id(self, tool_call_id, fallback, consume=consume)

    def _hook_tools_for_current_adapter(
        self,
    ) -> ContextVar[dict[str, tuple[ToolSpec, ToolOrigin]]]:
        return _hooks._hook_tools_for_current_adapter(self)

    def _remember_hook_arguments(
        self,
        tool_call_id: str,
        arguments: Mapping[str, Any],
    ) -> None:
        return _hooks._remember_hook_arguments(self, tool_call_id, arguments)

    def _hook_arguments_for_call(
        self,
        tool_call_id: str,
        fallback: Mapping[str, Any],
        *,
        consume: bool = False,
    ) -> dict[str, Any]:
        return _hooks._hook_arguments_for_call(self, tool_call_id, fallback, consume=consume)

    def _hook_arguments_for_current_adapter(
        self,
    ) -> ContextVar[dict[str, dict[str, Any]]]:
        return _hooks._hook_arguments_for_current_adapter(self)

    def _remember_hook_started(self, tool_call_id: str) -> None:
        return _hooks._remember_hook_started(self, tool_call_id)

    def _consume_hook_started(self, tool_call_id: str) -> float | None:
        return _hooks._consume_hook_started(self, tool_call_id)

    def _hook_started_for_current_adapter(self) -> ContextVar[dict[str, float]]:
        return _hooks._hook_started_for_current_adapter(self)

    async def _handle_deferred_tool_calls(self, _context: Any, requests: Any) -> Any:
        return await _tools._handle_deferred_tool_calls(self, _context, requests)

    def _tool_spec_scope_for_current_adapter(self) -> ToolScope:
        try:
            return self._tool_spec_scope
        except AttributeError:
            scope = ToolScope()
            self._tool_spec_scope = scope
            return scope

    def _approval_ceiling_for_current_adapter(
        self,
    ) -> ContextVar[tuple[ApprovalPolicy | None, ...]]:
        try:
            return self._approval_ceiling_var
        except AttributeError:
            ceiling: ContextVar[tuple[ApprovalPolicy | None, ...]] = ContextVar(
                f"kedi_pydantic_approval_ceiling_{id(self)}",
                default=(),
            )
            self._approval_ceiling_var = ceiling
            return ceiling

    def _mcp_toolsets_for_profile(self, profile: AgentProfile) -> list[Any]:
        return _tools._mcp_toolsets_for_profile(self, profile)

    def produce_sync(
        self,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        output_type: type[Any] | None = None,
        **kwargs,
    ) -> OutputDataT:
        """
        Synchronous version of produce method.
        """
        from kedi.agent_adapter.execution import run_sync

        model = self._model_for_sync_cleanup()

        async def produce_and_close() -> OutputDataT:
            try:
                return await self.produce(
                    template,
                    output_schema=output_schema,
                    output_type=output_type,
                    **kwargs,
                )
            finally:
                await close_typesafe_model_current(model)

        return run_sync(produce_and_close())

    def direct_sync(
        self,
        *,
        prompt: str,
        output: DirectOutput,
        instructions: str | None = None,
        retries: int = 0,
    ) -> Any:
        """One direct-mode request (#172), plus ``retries`` corrections: no agent run."""
        from kedi.agent_adapter.execution import run_sync

        from .direct import direct_request

        model = self._model_for_sync_cleanup()

        async def request_and_close() -> Any:
            try:
                return await direct_request(
                    self,
                    prompt=prompt,
                    output=output,
                    instructions=instructions,
                    retries=retries,
                )
            finally:
                await close_typesafe_model_current(model)

        return run_sync(request_and_close())

    def direct_prompts(self) -> tuple[list[str], list[str]]:
        """The instructions and system prompts the adapter was built with, which an agent run
        sends with every request; a direct request sends them too."""

        instructions = [item.instruction for item in self._instructions]
        return [text for text in instructions if isinstance(text, str)], list(self._system_prompts)

    def agent_only_features(self) -> list[str]:
        """What the adapter was built with that only an agent run can use: tools, which one
        request does not run, and instructions computed from a run's context."""

        from kedi.agent_adapter.direct import adapter_agent_only_features

        found = adapter_agent_only_features(self)
        if self._function_toolset.tools or self._user_toolsets:
            found.append("the adapter's own tools")
        computed = [item for item in self._instructions if not isinstance(item.instruction, str)]
        if computed or self._system_prompt_functions or self._system_prompt_dynamic_functions:
            found.append("instructions or system prompts computed by functions")
        return found

    def _model_for_sync_cleanup(self) -> object:
        profile = self.active_profile
        if profile.model is not None:
            return self._resolve_model(profile.model, profile.package_model)
        return self._agent_model_arg

    def default_model(self) -> str | None:
        default_model = getattr(self, "_default_model", None)
        if isinstance(default_model, str):
            return default_model
        model = getattr(self, "_model", None)
        return model if isinstance(model, str) else None

    def context_window(self) -> int | None:
        """The context window of the model the next request uses, when it is known: by its
        Kedi ID when it has one (``codex/...`` is not OpenAI's API model)."""
        from kedi.agent_adapter.request.budget import model_context_window

        named = self.active_profile.model or self.default_model()
        return model_context_window(named if named is not None else self._agent_model_arg)

    def telemetry_model_name(self) -> str | None:
        if isinstance(self._agent_model_arg, str):
            return self._agent_model_arg
        if isinstance(self._agent_model_arg, Model):
            return self._agent_model_arg.model_name
        return None

    @contextmanager
    def profile_override(self, profile: AgentProfile) -> Generator[None, None, None]:
        from .compat import native_model_override

        override_kwargs = self._profile_override_kwargs(profile)
        stack_var = self._profile_stack_var
        token = stack_var.set((*stack_var.get(), profile))
        before_var = self._model_before_profiles_var
        before_token = (
            before_var.set((native_model_override(self),))
            if "model" in override_kwargs and before_var.get() is None
            else None
        )
        try:
            if not override_kwargs:
                yield
                return
            with self.override(**override_kwargs):
                if isinstance(override_kwargs.get("model"), str):
                    # Pydantic AI built the profile's model from the ID Kedi gave it.
                    without_sdk_retries(native_model_override(self))
                yield
        finally:
            if before_token is not None:
                before_var.reset(before_token)
            stack_var.reset(token)

    def _profile_override_kwargs(self, profile: AgentProfile) -> dict[str, Any]:
        override_kwargs: dict[str, Any] = {}
        if profile.needs_model_override(self.default_model()):
            if profile.model is None:
                raise RuntimeError("Profile requires a model override but no model is set.")
            override_kwargs["model"] = self._resolve_model(profile.model, profile.package_model)
        elif profile.model is not None and (before := self._model_before_profiles_var.get()):
            # The profile names the adapter's default model inside a run an enclosing profile
            # moved to another model: it goes back to the model in force before that move.
            [native] = before
            override_kwargs["model"] = native if native is not None else self._agent_model_arg
        return override_kwargs

    def _resolve_model(self, model: str, package_model: PackageModel | None = None) -> str | Model:
        factory = model_factory(model, "pydantic", package_model)
        if factory is None:
            return resolve_pydantic_model(pydantic_model_id(model))
        key = (package_model, model)
        resolved = self._model_overrides.get(key)
        if resolved is None:
            resolved = cast(Model, factory())
            self._model_overrides[key] = resolved
        return resolved


def _final_text(output: Any) -> str:
    """A text turn's reply. A submit-mode turn may end with an empty message (``None``): its
    result is the fields code submitted."""

    return "" if output is None else str(output)
