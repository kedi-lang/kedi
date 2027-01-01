from __future__ import annotations

import json
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Any, AsyncGenerator, Callable, Generator, Mapping, Sequence, cast

from jsonschema.validators import validator_for
from pydantic import BaseModel, ValidationError, create_model
from pydantic_ai import UsageLimits
from pydantic_ai.output import OutputDataT
from typing_extensions import Self

from kedi.agent_adapter.adapters.langchain.chat_model import chat_model_from_id, stores_answers
from kedi.agent_adapter.adapters.langchain.mcp import mcp_tools
from kedi.agent_adapter.adapters.langchain.messages import (
    _apply_langchain_effort_settings,
    _capture_langchain_typesafe_decision_evidence,
    _langchain_event_handler,
    _langchain_invocation_usage,
    _langchain_structured_response,
    _langchain_text_delta_handler,
    _langchain_text_response,
    _langchain_uses_explicit_cache_blocks,
    _langchain_with_cache_control,
    _langchain_without_cache_control,
    instruction_digest,
)
from kedi.agent_adapter.adapters.langchain.middleware import (
    _langchain_approval_middleware,
    _langchain_cache_middleware,
)
from kedi.agent_adapter.adapters.langchain.structured import (
    agent_response_format,
    answer_tool_digest,
    as_output_tool,
)
from kedi.agent_adapter.adapters.langchain.tools import (
    _langchain_projection_tools,
    _langchain_tool_from_spec,
    _langchain_tool_parameters_schema,
    _langchain_tool_spec_from_native,
)
from kedi.agent_adapter.approvals.policy import ApprovalPolicy
from kedi.agent_adapter.codemode import CONTROL_TOOL_NAMES, CodeModeLimits
from kedi.agent_adapter.codemode.submissions import SubmittedFields, request_submissions
from kedi.agent_adapter.codemode.tool_specs import (
    CodeModeProjection,
    append_codemode_instructions,
    approval_policies,
    codemode_projection,
)
from kedi.agent_adapter.compaction.archive import HistoryArchiveSettings
from kedi.agent_adapter.compaction.native_settings import langchain_settings_with_native_compaction
from kedi.agent_adapter.conversation import AdapterConversationContext
from kedi.agent_adapter.direct import DirectOutput
from kedi.agent_adapter.events import agent_event_run
from kedi.agent_adapter.history.processing import (
    HistoryProcessorCallback,
    HistoryProcessorCondition,
    HistoryProcessorRunner,
    warn_history_processor_cache,
)
from kedi.agent_adapter.hooks import (
    HookHandler,
    HookRegistrationMixin,
    current_hook_dispatcher,
    hooked_agent_run,
)
from kedi.agent_adapter.invocation import invocation_observer, report_invocation
from kedi.agent_adapter.meta import (
    AdapterCapabilities,
    AgentAdapterKind,
    HookCapabilities,
    TemplatePromptMode,
)
from kedi.agent_adapter.models import (
    close_typesafe_model_current,
    is_decision_model_id,
    model_factory,
    model_template_prompt_mode,
    release_model_connections,
)
from kedi.agent_adapter.output_schema import OutputCorrection, build_output_model
from kedi.agent_adapter.prefix_cache import langchain_cache_settings
from kedi.agent_adapter.request.agent_limits import agent_call_limits
from kedi.agent_adapter.request.context import run_sandbox_snapshots
from kedi.agent_adapter.request.media import (
    media_validation_context,
    no_image_to_name,
    request_attaches,
    tools_may_return_media,
)
from kedi.agent_adapter.responses_session import model_responses_session, model_responses_turn
from kedi.agent_adapter.subagents import (
    SubagentConversationContext,
    SubagentExecutionRequest,
    SubagentOutputState,
    accept_subagent_output,
)
from kedi.agent_adapter.subagents.attempts import DelegationFailurePolicy, delegation_scope
from kedi.agent_adapter.subagents.limits import SubagentUsageLimits
from kedi.agent_adapter.tools.scope import ToolScope, current_artifact_admission
from kedi.agent_adapter.tools.specs import ToolSpec, tool_approval_policy
from kedi.agent_profile import (
    AgentProfile,
    CodeModeSettings,
    adapter_codemode_settings,
    normalize_codemode_settings,
)
from kedi.agent_profile.compaction import CompactionSettingsError
from kedi.agent_profile.settings import (
    KEDI_RUNTIME_SETTING_KEYS,
    LANGCHAIN_MODEL_SETTING_KEYS,
    langchain_model_settings,
    media_limit_bytes,
    speech_voice,
    tool_reason_enabled,
)
from kedi.artifacts.policy import warn_unmatched_tool_exclusions
from kedi.media import Audio, Image, MediaError
from kedi.model_normalization import normalize_for_langchain, provider_of
from kedi.resolved_types import ResolvedKediType
from kedi.run_budget import assert_run_budget_supported, current_run_budget

if TYPE_CHECKING:
    from langchain_core.messages import HumanMessage

    from kedi.packages.adapters import PackageModel

    from .runtime import LangChainRunState


def _chat_model_instance(model: Any) -> Any:
    """The chat model a run uses; a model id string is built as ``create_agent`` builds it."""

    return chat_model_from_id(model, {}) if isinstance(model, str) else model


def _takes_tools(model: Any) -> bool:
    """Whether a configured model accepts tools, from its LangChain profile."""

    if model is None:
        return True
    try:
        instance = _chat_model_instance(model)
    except Exception:  # noqa: BLE001 - the run reports a model it cannot build
        return True
    return (getattr(instance, "profile", None) or {}).get("tool_calling") is not False


def _model_label(model: Any) -> str:
    return str(getattr(model, "model", None) or getattr(model, "model_name", None) or model)


def _langchain_image_response(result: Any, model: Any) -> Image:
    """The last image in the final message, as a media value."""

    import base64

    messages = result.get("messages") if isinstance(result, Mapping) else None
    message = messages[-1] if isinstance(messages, (list, tuple)) and messages else result
    for block in reversed(getattr(message, "content_blocks", None) or []):
        if block.get("type") != "image":
            continue
        if block.get("base64"):
            data = base64.b64decode(block["base64"])
            return Image.from_bytes(data, block.get("mime_type") or "image/png")
        if block.get("url"):
            return Image.from_url(block["url"])
    raise MediaError(f"Model {_model_label(model)} returned no image")


_ANSWER_TOOL = "kedi_answer_tool"
_UNLIMITED = 1_000_000
"""Requests of one run whose budget is kept elsewhere: LangGraph wants a number."""


class LangChainAdapter(HookRegistrationMixin):
    """Adapter to use LangChain agents through Kedi's uniform adapter contract."""

    kind: AgentAdapterKind = "agent-framework"
    shortname = "langchain"
    native_framework = "langchain"
    capabilities = AdapterCapabilities(
        supports_capabilities=True,
        supports_deferred_tools=False,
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
        supports_live_subagent_input=True,
        supports_subagent_interrupt=True,
        supports_artifacts=True,
        supports_native_artifacts=True,
        supports_stateful_history=True,
        supports_history_replay=True,
        supports_history_processing=True,
        supports_native_compaction=True,
        supports_stream_events=True,
        supports_text_deltas=True,
        supports_audio_deltas=True,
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
        settings=LANGCHAIN_MODEL_SETTING_KEYS | KEDI_RUNTIME_SETTING_KEYS,
    )

    def supports_artifact_contract(self, profile: AgentProfile) -> bool:
        """Return whether the active model can receive artifact management tools.

        Decision models and models that take no tools (image models, for example) cannot.
        """

        if profile.model is not None:
            if is_decision_model_id(profile.model):
                return False
            return _takes_tools(self._resolve_model(profile.model, profile.package_model))
        return model_template_prompt_mode(self._model) != "decision" and _takes_tools(self._model)

    def template_prompt_mode(self, profile: AgentProfile) -> TemplatePromptMode:
        return model_template_prompt_mode(
            profile.model if profile.model is not None else self._model
        )

    @classmethod
    def for_conformance(cls, base_url: str) -> Self:
        """An adapter on the conformance kit's OpenAI-compatible endpoint (``kedi adapter check``)."""

        from langchain_openai import ChatOpenAI
        from pydantic import SecretStr

        model = ChatOpenAI(
            model="conformance",
            base_url=f"{base_url}/v1",
            api_key=SecretStr("conformance"),
            max_retries=0,  # a request budget counts every request, so no hidden retries
        )
        return cls(model, request_retries=0)

    def __init__(
        self,
        model: Any = None,
        *,
        model_settings: dict[str, Any] | None = None,
        subagent_failure_policy: DelegationFailurePolicy = "fail_closed",
        codemode: bool | CodeModeSettings = False,
        query_artifact: bool = False,
        tool_reason: bool = False,
        request_retries: int = 2,
        fallback_models: Sequence[Any] | None = None,
        media_limit: int | None = None,
        hook_handler: HookHandler | None = None,
        default_usage_limits: UsageLimits | None = None,
        history_archive: HistoryArchiveSettings | None = None,
        history_processor: HistoryProcessorCallback[Any] | None = None,
        history_processor_condition: HistoryProcessorCondition | None = None,
        tool_retries: int = 3,
        output_retries: int = 1,
        **kwargs: Any,
    ) -> None:
        self._init_hook_registration(hook_handler)
        if not isinstance(query_artifact, bool):
            raise TypeError("query_artifact must be a boolean")
        self.query_artifact = query_artifact
        if not isinstance(tool_reason, bool):
            raise TypeError("tool_reason must be a boolean")
        self.tool_reason = tool_reason
        from kedi.agent_adapter.request.retry import request_retry_limit

        self.request_retries = request_retry_limit({}, request_retries)
        if fallback_models is not None and (
            isinstance(fallback_models, (str, bytes)) or not isinstance(fallback_models, Sequence)
        ):
            raise TypeError("fallback_models must be a sequence of model IDs or chat models")
        alternatives = []
        for alternative in fallback_models or ():
            if isinstance(alternative, str):
                alternative = alternative.strip()
                valid = bool(alternative)
            else:
                from langchain_core.language_models import BaseChatModel

                valid = isinstance(alternative, BaseChatModel)
            if not valid:
                raise TypeError("fallback_models must contain non-empty model IDs or chat models")
            alternatives.append(alternative)
        self.fallback_models = tuple(alternatives)
        self.media_limit = media_limit_bytes({}, default=media_limit)
        for name, retries in (("tool_retries", tool_retries), ("output_retries", output_retries)):
            if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        self._default_usage_limits = default_usage_limits
        self._history_archive = history_archive
        from kedi.agent_adapter.adapters.langchain.history_processing import (
            LangChainHistoryMessageCodec,
        )

        self._default_history_processor = history_processor
        self._default_history_processor_condition = history_processor_condition
        self._history_processor_runner = HistoryProcessorRunner(
            history_processor,
            LangChainHistoryMessageCodec(),
            history_processor_condition,
        )
        if history_processor is not None:
            warn_history_processor_cache()
        self._tool_retries = tool_retries
        self._output_retries = output_retries
        if subagent_failure_policy not in {"recover", "fail_closed"}:
            raise ValueError(f"Unknown subagent failure policy: {subagent_failure_policy!r}")
        self._model_overrides: dict[tuple[PackageModel | None, str], Any] = {}
        self._default_model = model if isinstance(model, str) else None
        self._model = self._resolve_model(model) if isinstance(model, str) else model
        self._model_settings = dict(model_settings or {})
        self._model_extra_kwargs = dict(kwargs)
        self._subagent_failure_policy: DelegationFailurePolicy = subagent_failure_policy
        self.codemode = adapter_codemode_settings(codemode)
        self._tool_scope = ToolScope()
        self._tool_spec_scope = ToolScope()
        self._profile_stack_var: ContextVar[tuple[AgentProfile, ...]] = ContextVar(
            f"kedi_langchain_profile_stack_{id(self)}",
            default=(),
        )
        self._approval_ceiling_var: ContextVar[tuple[ApprovalPolicy | None, ...]] = ContextVar(
            f"kedi_langchain_approval_ceiling_{id(self)}",
            default=(),
        )
        self._conversation_var: ContextVar[
            AdapterConversationContext | SubagentConversationContext | None
        ] = ContextVar(
            f"kedi_langchain_conversation_{id(self)}",
            default=None,
        )
        self._subagent_output_state_var: ContextVar[SubagentOutputState | None] = ContextVar(
            f"kedi_langchain_subagent_output_state_{id(self)}",
            default=None,
        )

    def tool_scope(self, tools: Sequence[Any] = ()) -> AbstractContextManager[None]:
        @contextmanager
        def scoped() -> Generator[None, None, None]:
            with self._tool_scope.tool_scope(), self._tool_spec_scope.tool_scope():
                for tool in tools:
                    if isinstance(tool, ToolSpec):
                        self.register_tool(tool)
                    else:
                        self._tool_scope.register_tool(tool)
                yield

        return scoped()

    def register_tool(self, tool: ToolSpec) -> None:
        self._tool_scope.register_tool(_langchain_tool_from_spec(tool))
        self._tool_spec_scope.register_tool(tool)

    @property
    def scoped_tools(self) -> tuple[Any, ...]:
        return self._tool_scope.scoped_tools

    @property
    def scoped_tool_specs(self) -> tuple[ToolSpec, ...]:
        return cast(tuple[ToolSpec, ...], self._tool_spec_scope.scoped_tools)

    @property
    def active_profile(self) -> AgentProfile:
        stack = self._profile_stack_var.get()
        return stack[-1] if stack else AgentProfile.empty()

    @property
    def active_history_processor(self) -> HistoryProcessorCallback[Any] | None:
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
        return tool_reason_enabled(self.active_profile.settings, default=self.tool_reason)

    @property
    def active_media_limit(self) -> int | None:
        return media_limit_bytes(self.active_profile.settings, default=self.media_limit)

    @staticmethod
    def type_builder(output_schema: dict[str, ResolvedKediType]) -> type[BaseModel]:
        return build_output_model(output_schema)

    @hooked_agent_run("template")
    async def produce(
        self,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        output_type: type[OutputDataT] | None = None,
        **kwargs: Any,
    ) -> OutputDataT:
        resolved_output_type = output_type
        if output_schema:
            resolved_output_type = cast(type[OutputDataT], self.type_builder(output_schema))
        if resolved_output_type is None:
            raise ValueError("Output spec must be provided.")
        from kedi.agent_adapter.request.media import output_media_kind

        output_media = output_media_kind(resolved_output_type)
        if output_media == "audio":
            return cast(OutputDataT, await self._speak(template, kwargs))
        if output_media == "image":
            model = _chat_model_instance(self._chat_model_for_run())
            if (getattr(model, "profile", None) or {}).get("image_outputs") is True:
                # ``[img: Image] << Draw a cat.`` asks the model itself for an image.
                result = await self._run_plain_agent(
                    template, kwargs, model=model, emit_final=False
                )
                return cast(OutputDataT, _langchain_image_response(result, model))
            # Any other model names an image of its request, such as one a tool returned.
            if (
                not tools_may_return_media(self.scoped_tool_specs)
                and not self.active_profile.mcp_servers
                and not self.active_profile.native_capabilities
                and self._history_archive is None
                and not request_attaches("image")
            ):
                raise no_image_to_name(
                    _model_label(model), example="google_genai:gemini-2.5-flash-image"
                )

        output_model, unwrap_response = _langchain_typed_output(resolved_output_type)
        response_schema = as_output_tool(output_model.model_json_schema())
        instructions = self.active_profile.call_instructions(kwargs.pop("instructions", None))
        model = self._chat_model_for_run()
        async with self._projected_tools_for_run() as projection:
            system_prompt = self._cache_aware_system_prompt(
                append_codemode_instructions(
                    instructions,
                    enabled=projection.enabled,
                    preloaded_tools=projection.preloaded_tools,
                    snapshots=projection.snapshots,
                ),
                model=model,
            )
            tools = _langchain_projection_tools(projection)
            agent = self._create_agent(
                model=model,
                tools=tools,
                # LangChain validates a Pydantic response format with validate_python, which
                # rejects JSON text for strict fields such as dates. Give it the JSON Schema and
                # validate the model's JSON ourselves, inside the correction loop.
                response_format=agent_response_format(model, response_schema),
                system_prompt=system_prompt,
                middleware=self._middleware_for_run(
                    model,
                    tools,
                    codemode_enabled=projection.enabled,
                    structured=True,
                    output_schema=response_schema,
                    output_model=output_model,
                    accept_output=lambda output: _accept_typed_output(output_model, output),
                ),
            )
            content = await self._user_content(template, model)
            payload = {
                "messages": self._messages_for_prompt(
                    content, model=model, system=system_prompt, schema=response_schema, tools=tools
                ),
                **kwargs,
            }
            async with model_responses_turn(model):
                result = await self._invoke_agent(agent, payload, emit_final=False)
            _capture_langchain_typesafe_decision_evidence(
                result,
                input_messages=payload.get("messages"),
            )
            from .native import refuse_early_end

            refuse_early_end(result, self.active_profile, structured=True)
            structured = _langchain_structured_response(result)
            if structured is not None and not isinstance(structured, output_model):
                structured = output_model.model_validate_json(
                    json.dumps(structured), context=media_validation_context()
                )
            return cast(OutputDataT, unwrap_response(structured))

    @hooked_agent_run("template")
    async def produce_subagent(
        self,
        *,
        template: str,
        output_schema: dict[str, Any],
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        output_schema = as_output_tool(output_schema)
        instructions = self.active_profile.call_instructions(kwargs.pop("instructions", None))
        validator = validator_for(output_schema)(output_schema)
        output_state = self._subagent_output_state_var.get()
        model = self._chat_model_for_run()
        async with self._projected_tools_for_run() as projection:
            system_prompt = self._cache_aware_system_prompt(
                append_codemode_instructions(
                    instructions,
                    enabled=projection.enabled,
                    preloaded_tools=projection.preloaded_tools,
                    snapshots=projection.snapshots,
                ),
                model=model,
            )
            tools = _langchain_projection_tools(projection)
            agent = self._create_agent(
                model=model,
                tools=tools,
                # Match ordinary typed calls: use native structured output when
                # the model supports it, with LangChain's tool fallback otherwise.
                response_format=agent_response_format(model, output_schema),
                system_prompt=system_prompt,
                middleware=self._middleware_for_run(
                    model,
                    tools,
                    codemode_enabled=projection.enabled,
                    structured=True,
                    output_schema=output_schema,
                    output_state=output_state,
                    # LangChain returns raw JSON Schema output unvalidated.
                    accept_output=lambda output: accept_subagent_output(
                        output, validator, output_state
                    ),
                ),
            )
            content = await self._user_content(template, model)
            payload = {
                "messages": self._messages_for_prompt(
                    content, model=model, system=system_prompt, schema=output_schema, tools=tools
                ),
                **kwargs,
            }
            async with model_responses_turn(model):
                state = await self._invoke_agent(agent, payload, emit_final=False)
            from .native import refuse_early_end

            refuse_early_end(state, self.active_profile, structured=True)
            result = _langchain_structured_response(state)
            if not isinstance(result, Mapping):
                raise TypeError("LangChain subagent structured output must be an object")
            return result

    @hooked_agent_run("prompt")
    async def invoke(self, *, prompt: str, **kwargs: Any) -> str:
        submissions = request_submissions()
        result = await self._run_plain_agent(
            prompt,
            kwargs,
            model=self._chat_model_for_run(),
            emit_final=True,
            submissions=submissions,
        )
        return _final_text(result, submissions)

    def speech_runs_natively(self, *, streamed: bool) -> bool:
        """Speech runs in a LangChain agent, where callbacks see it; streamed speech runs through
        the model's own method instead, outside LangChain."""

        return not streamed

    async def _speak(self, prompt: str, kwargs: dict[str, Any]) -> Audio:
        """``[speech: Audio] << Read this aloud.``: an audio model speaks, without tools."""

        from kedi.agent_adapter.speech_stream import speak_streamed, speech_streams

        from .speech import reads_aloud, speech_model, speech_response

        selected = _chat_model_instance(self._chat_model_for_run())
        label = _model_label(selected)
        voice = speech_voice(self.active_profile.settings)
        instructions = self.active_profile.call_instructions(kwargs.pop("instructions", None))
        if speech_streams():
            return await speak_streamed(
                selected,
                prompt,
                instructions=instructions,
                settings={"voice": voice} if voice else {},
                label=label,
                adapter=self.shortname,
            )
        model = speech_model(selected, voice=voice, label=label)
        agent = self._create_agent(
            model=model,
            tools=[],
            response_format=None,
            system_prompt=None if reads_aloud(label) else instructions,
            middleware=self._middleware_for_run(model, [], fallbacks=False),
        )
        content = await self._user_content(prompt, model)
        payload = {
            "messages": self._messages_for_prompt(
                content, model=model, system=None if reads_aloud(label) else instructions
            ),
            **kwargs,
        }
        async with model_responses_turn(model):
            result = await self._invoke_agent(agent, payload, emit_final=False)
        return speech_response(result, label)

    async def _run_plain_agent(
        self,
        prompt: str,
        kwargs: dict[str, Any],
        *,
        model: Any,
        emit_final: bool,
        submissions: SubmittedFields | None = None,
    ) -> Any:
        """Run the agent without a response format and return its raw result.

        With ``submissions``, code fills the request's output fields (``submit_outputs``).
        """

        instructions = self.active_profile.call_instructions(kwargs.pop("instructions", None))
        async with self._projected_tools_for_run(submissions) as projection:
            system_prompt = self._cache_aware_system_prompt(
                append_codemode_instructions(
                    instructions,
                    enabled=projection.enabled,
                    preloaded_tools=projection.preloaded_tools,
                    snapshots=projection.snapshots,
                    submit_outputs=submissions is not None,
                ),
                model=model,
            )
            tools = _langchain_projection_tools(projection)
            agent = self._create_agent(
                model=model,
                tools=tools,
                response_format=None,
                system_prompt=system_prompt,
                middleware=self._middleware_for_run(
                    model,
                    tools,
                    codemode_enabled=projection.enabled,
                    submissions=submissions,
                ),
            )
            content = await self._user_content(prompt, model)
            payload = {
                "messages": self._messages_for_prompt(
                    content, model=model, system=system_prompt, tools=tools
                ),
                **kwargs,
            }
            async with model_responses_turn(model):
                return await self._invoke_agent(
                    agent, payload, emit_final=emit_final, submissions=submissions
                )

    @asynccontextmanager
    async def responses_session(self) -> AsyncGenerator[None, None]:
        """Share a supported model transport across sequential adapter calls."""
        model = self._model_for_run()
        if not callable(getattr(model, "responses_session", None)):
            raise TypeError("The selected model does not support Responses sessions")
        async with model_responses_session(model):
            yield

    def invoke_sync(self, *, prompt: str, **kwargs: Any) -> str:
        from kedi.agent_adapter.execution import run_sync

        model = self._model_for_run()

        async def invoke_and_close() -> str:
            try:
                return await self.invoke(prompt=prompt, **kwargs)
            finally:
                await close_typesafe_model_current(model)
                await self._release_connections()

        return run_sync(invoke_and_close())

    def direct_sync(
        self,
        *,
        prompt: str,
        output: DirectOutput,
        instructions: str | None = None,
        retries: int = 0,
    ) -> Any:
        """One direct-mode chat model call (#172), plus ``retries`` corrections: no agent."""
        from kedi.agent_adapter.execution import run_sync

        from .direct import direct_request

        model = self._model_for_run()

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
                await self._release_connections()

        return run_sync(request_and_close())

    def agent_only_features(self) -> list[str]:
        """What the adapter was built with that only an agent run can use."""
        from kedi.agent_adapter.direct import adapter_agent_only_features

        return adapter_agent_only_features(self)

    def produce_sync(
        self,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        output_type: type[OutputDataT] | None = None,
        **kwargs: Any,
    ) -> OutputDataT:
        from kedi.agent_adapter.execution import run_sync

        model = self._model_for_run()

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
                await self._release_connections()

        return run_sync(produce_and_close())

    def default_model(self) -> str | None:
        return self._default_model

    def telemetry_model_name(self) -> str | None:
        return self.default_model()

    @contextmanager
    def profile_override(self, profile: AgentProfile) -> Generator[None, None, None]:
        stack_var = self._profile_stack_var
        token = stack_var.set((*stack_var.get(), profile))
        try:
            yield
        finally:
            stack_var.reset(token)

    @contextmanager
    def conversation_scope(
        self,
        conversation: AdapterConversationContext | None,
    ) -> Generator[None, None, None]:
        token = self._conversation_var.set(conversation)
        try:
            yield
        finally:
            self._conversation_var.reset(token)

    @staticmethod
    def estimate_history_tokens(state: Mapping[str, Any]) -> int:
        from .budget import estimate_history_tokens

        return estimate_history_tokens(state)

    @contextmanager
    def approval_ceiling(
        self,
        policies: Sequence[ApprovalPolicy | None],
    ) -> Generator[None, None, None]:
        token = self._approval_ceiling_var.set(tuple(policies))
        try:
            yield
        finally:
            self._approval_ceiling_var.reset(token)

    @contextmanager
    def subagent_scope(self, request: SubagentExecutionRequest) -> Generator[None, None, None]:
        token = self._conversation_var.set(request.conversation)
        output_token = self._subagent_output_state_var.set(request.output_state)
        try:
            with (
                self.tool_scope(request.tools),
                self.profile_override(request.profile),
                self.approval_ceiling(request.approval_ceiling),
            ):
                yield
        finally:
            self._subagent_output_state_var.reset(output_token)
            self._conversation_var.reset(token)

    @staticmethod
    def subagent_run_kwargs(limits: SubagentUsageLimits) -> dict[str, Any]:
        return {
            "usage_limits": UsageLimits(
                request_limit=limits.request_limit,
                tool_calls_limit=limits.tool_calls_limit,
                input_tokens_limit=limits.input_tokens_limit,
                output_tokens_limit=limits.output_tokens_limit,
                total_tokens_limit=limits.total_tokens_limit,
            )
        }

    async def _invoke_agent(
        self,
        agent: Any,
        payload: Mapping[str, Any],
        *,
        emit_final: bool,
        submissions: SubmittedFields | None = None,
    ) -> Any:
        from kedi.agent_adapter.adapters.langchain.native import final_error_scope, refuse_early_end
        from kedi.agent_adapter.adapters.langchain.runtime import langchain_run_scope
        from kedi.agent_adapter.request.context import tool_media_scope

        payload = dict(payload)
        limits = payload.pop("usage_limits", self._default_usage_limits) or agent_call_limits()
        config = dict(payload.pop("config", None) or {})
        recursion_limit = payload.pop("recursion_limit", None)
        if recursion_limit is not None:
            config["recursion_limit"] = recursion_limit
        elif "recursion_limit" not in config:
            # Each cycle runs before_model, model, after_model, and tools, and a wrapped middleware
            # can add its own before and after steps. Native request admission, not graph
            # bookkeeping, owns the budget.
            requests = _UNLIMITED if limits.request_limit is None else limits.request_limit
            added = 2 * len(self.active_profile.native_capabilities)
            config["recursion_limit"] = requests * (4 + added) + 5 + added
        conversation = self._conversation_var.get()
        with (
            self._history_processor_runner.run_scope(
                conversation if isinstance(conversation, AdapterConversationContext) else None,
                processor=self.active_history_processor,
                condition=self.active_history_processor_condition,
            ),
            langchain_run_scope(limits) as run_state,
            delegation_scope(self._subagent_failure_policy),
            agent_event_run(self.shortname) as resolver,
            tool_media_scope(),
        ):
            if resolver is not None:
                from kedi.realtime.streams import text_delta_sink

                callbacks = config.get("callbacks")
                added = [_langchain_event_handler(resolver)]
                sink = text_delta_sink(resolver.run_id)
                if sink is not None:
                    added.append(_langchain_text_delta_handler(resolver, sink))
                if callbacks is None or isinstance(callbacks, list):
                    config["callbacks"] = [*(callbacks or []), *added]
                else:
                    callbacks = callbacks.copy()
                    for callback in added:
                        callbacks.add_handler(callback)
                    config["callbacks"] = callbacks
            try:
                from kedi.agent_adapter.subagents.control import current_live_input

                control = current_live_input()
                with final_error_scope():
                    if control is None:
                        result = await agent.ainvoke(payload, config=config)
                    else:
                        from langchain.agents.middleware.types import InputAgentState
                        from langchain_core.runnables import RunnableConfig

                        from .live import run_with_input

                        result = await run_with_input(
                            agent,
                            cast(InputAgentState, payload),
                            cast(RunnableConfig, config),
                            control,
                            lambda messages: self._capture_conversation_messages(
                                {"messages": messages}, run_state=run_state
                            ),
                        )
            finally:
                if invocation_observer() is not None and run_state.native_usage.requests:
                    report_invocation(
                        replace(
                            run_state.usage,
                            requests=run_state.native_usage.requests,
                            tool_calls=run_state.native_usage.tool_calls,
                        )
                    )
            refuse_early_end(result, self.active_profile, structured=False)
            self._capture_conversation_messages(result, run_state=run_state, response_complete=True)
            if invocation_observer() is not None and not run_state.usage.requests:
                report_invocation(
                    replace(
                        _langchain_invocation_usage(result, input_messages=payload.get("messages")),
                        tool_calls=run_state.native_usage.tool_calls,
                    )
                )
            if resolver is not None:
                resolver.complete_run(
                    final_text=_final_text(result, submissions) if emit_final else None
                )
            return result

    async def _release_connections(self) -> None:
        """Release the HTTP connections of every chat model this adapter keeps across runs:
        its own and those it built for profiles and fallbacks (#361)."""
        for model in (self._model, *self._model_overrides.values()):
            await release_model_connections(model)

    def _model_for_run(self) -> str | Any:
        profile = self.active_profile
        if profile.model is not None:
            return self._resolve_model(profile.model, profile.package_model)
        if self._model is None:
            raise RuntimeError("LangChain adapter requires a model.")
        return self._model

    def context_window(self) -> int | None:
        """The context window of the model the next request uses, when it is known: by its
        Kedi ID when it has one (``codex/...`` is not OpenAI's API model)."""
        from kedi.agent_adapter.request.budget import model_context_window

        named = self.active_profile.model or self.default_model()
        return model_context_window(named if named is not None else self._model_for_run())

    def _resolve_model(self, model: str, package_model: PackageModel | None = None) -> str | Any:
        factory = model_factory(model, "langchain", package_model)
        if factory is None:
            return normalize_for_langchain(model)
        key = (package_model, model)
        resolved = self._model_overrides.get(key)
        if resolved is None:
            resolved = factory()
            self._model_overrides[key] = resolved
        return resolved

    def _settings_for_run(self, model: str | Any) -> dict[str, Any]:
        settings: dict[str, Any] = {}
        native_kwargs = getattr(model, "model_kwargs", None)
        if isinstance(native_kwargs, Mapping):
            settings["model_kwargs"] = dict(native_kwargs)
        for layer in (
            self._model_extra_kwargs,
            self._model_settings,
            langchain_model_settings(self.active_profile.settings, model),
        ):
            for key, value in layer.items():
                if key == "model_kwargs" and isinstance(value, Mapping):
                    settings[key] = {**settings.get(key, {}), **value}
                else:
                    settings[key] = value
        if not isinstance(model, str) and not stores_answers(model):
            settings.pop("store", None)
        _apply_langchain_effort_settings(settings, model, self.active_profile.effort)
        compaction = self.active_profile.compaction
        if self.active_profile.history is True and compaction is not None:
            settings = langchain_settings_with_native_compaction(
                settings,
                model=model,
                settings=compaction,
            )
        conversation = self._conversation_var.get()
        if conversation is not None and isinstance(model, str) and provider_of(model) == "openai":
            # The client knows which server it calls, and a server other than OpenAI's may have
            # neither the Responses API nor a cache key.
            model = chat_model_from_id(model, settings)
        return langchain_cache_settings(settings, model=model, conversation=conversation)

    def _hook_model(self) -> tuple[str, dict[str, Any]]:
        """For a durability hook (#119): the model the next request is written for (its Kedi ID
        when it has one, else its class), and the settings and effort the active profile gives
        it, which a LangChain request does not hold. Settings Kedi keeps to itself
        (``request_retries``) are not among them. A fallback model changes none of them."""
        profile = self.active_profile
        model = self._model_for_run()
        name = profile.model or self.default_model() or type(model).__name__
        settings = langchain_model_settings(profile.settings, model)
        return name, {"settings": settings, "effort": profile.effort}

    def _chat_model_for_run(self, model: Any = None) -> Any:
        model = self._model_for_run() if model is None else model
        settings = self._settings_for_run(model)
        if not isinstance(model, str):
            if not settings:
                return model
            copy_model = getattr(model, "model_copy", None)
            if not callable(copy_model):
                raise CompactionSettingsError(
                    "LangChain model settings require a model that supports model_copy"
                )
            fields = getattr(type(model), "model_fields", {})
            aliases = {field.alias: name for name, field in fields.items() if field.alias}
            updates: dict[str, Any] = {}
            for key, value in settings.items():
                target = aliases.get(key, key)
                if (
                    getattr(model, "root_async_client", None) is not None
                    and target
                    in {
                        "openai_api_key",
                        "openai_api_base",
                        "openai_organization",
                        "openai_proxy",
                        "http_client",
                        "http_async_client",
                        "request_timeout",
                        "max_retries",
                        "default_headers",
                        "default_query",
                    }
                    and value != getattr(model, target, None)
                ):
                    raise ValueError(
                        f"Configure transport setting {key!r} on the native model constructor; "
                        "copying an initialized model does not rebuild its clients."
                    )
                if fields and target not in fields:
                    if "model_kwargs" not in fields:
                        raise ValueError(f"Unsupported LangChain model setting: {key!r}")
                    updates.setdefault("model_kwargs", dict(settings.get("model_kwargs", {})))[
                        key
                    ] = value
                elif target == "model_kwargs":
                    updates[target] = {**value, **updates.get(target, {})}
                else:
                    updates[target] = value
            return copy_model(update=updates)
        return chat_model_from_id(model, settings)

    async def _user_content(self, prompt: str, model: Any) -> str | HumanMessage:
        """Attach the request's media, unless the replayed history already holds it."""
        from kedi.agent_adapter.request import take_prompt_media

        media = take_prompt_media()
        if not media:
            return prompt
        from langchain_core.messages import messages_from_dict

        from kedi.agent_adapter.request.media import check_media_limit, history_keeps_media

        check_media_limit(media, self.active_media_limit)

        from .media import user_message

        conversation = self._conversation_var.get()
        reusable = history_keeps_media(
            conversation,
            processor=self.active_history_processor,
            archive=self._history_archive,
            compaction=self.active_profile.compaction,
        )
        serialized = (
            conversation.resume_state.get("langchain_messages")
            if reusable and conversation is not None
            else None
        )
        history = list(messages_from_dict(serialized)) if isinstance(serialized, list) else None
        return await user_message(prompt, media, history=history, model=model)

    def _messages_for_prompt(
        self,
        prompt: str | list[Any] | HumanMessage,
        *,
        model: Any | None = None,
        system: Any | None,
        schema: dict[str, Any] | None = None,
        tools: Sequence[Any] = (),
    ) -> list[Any]:
        """The conversation's messages and this prompt, for a request under ``system`` that offers
        the program's ``tools`` and asks for an answer of ``schema``."""
        from langchain_core.messages import HumanMessage, messages_from_dict

        from kedi.agent_adapter.compaction.codecs import drop_bound_reasoning
        from kedi.agent_adapter.compaction.langchain_codec import LangChainHistoryCodec

        conversation = self._conversation_var.get()
        if conversation is None:
            return (
                [prompt]
                if isinstance(prompt, HumanMessage)
                else [{"role": "user", "content": prompt}]
            )

        history: list[Any] = []
        serialized = conversation.resume_state.get("langchain_messages")
        if isinstance(serialized, list):
            history = list(messages_from_dict(serialized))
        # Anthropic binds a thinking block to the system prompt it was made under, and Claude
        # Sonnet 5.6 and Opus 5.6 refuse one replayed under another (#463): a typed turn after
        # a text turn, a procedure with its own instructions. The conversation keeps the
        # digest of the system message of its last request. A block is bound to the tools too: the
        # program's, and the one that takes the typed answer, whose digest a prompt keeps (#514).
        answer_tool = answer_tool_digest(model, history, schema=schema, tools=tools)
        earlier = next(
            (
                message.additional_kwargs[_ANSWER_TOOL]
                for message in reversed(history)
                if _ANSWER_TOOL in message.additional_kwargs
            ),
            None,
        )
        if (
            (isinstance(conversation, AdapterConversationContext) and conversation.tools_changed)
            or earlier != answer_tool
            or conversation.resume_state.get("langchain_instruction_digest")
            != instruction_digest(system)
        ):
            history, _ = drop_bound_reasoning(
                LangChainHistoryCodec().without_bound_reasoning, history, 0
            )
        history = [_langchain_without_cache_control(message) for message in history]
        current = prompt if isinstance(prompt, HumanMessage) else HumanMessage(content=prompt)
        if _langchain_uses_explicit_cache_blocks(model):
            current = cast(HumanMessage, _langchain_with_cache_control(current))
        if answer_tool is not None:
            marked = {**current.additional_kwargs, _ANSWER_TOOL: answer_tool}
            current = current.model_copy(update={"additional_kwargs": marked})
        return [*history, current]

    def _cache_aware_system_prompt(self, prompt: str | None, *, model: Any) -> Any | None:
        if self.active_tool_reason:
            from kedi.agent_adapter.approvals.reason import TOOL_REASON_INSTRUCTIONS

            prompt = (
                f"{prompt.rstrip()}\n\n{TOOL_REASON_INSTRUCTIONS}"
                if prompt
                else TOOL_REASON_INSTRUCTIONS
            )
        if prompt is None or self._conversation_var.get() is None:
            return prompt
        if not _langchain_uses_explicit_cache_blocks(model):
            return prompt
        from langchain_core.messages import SystemMessage

        return _langchain_with_cache_control(SystemMessage(content=prompt))

    def _capture_conversation_messages(
        self,
        result: Any,
        *,
        run_state: LangChainRunState | None = None,
        response_complete: bool = False,
    ) -> None:
        conversation = self._conversation_var.get()
        if conversation is None or not isinstance(result, Mapping):
            return
        messages = result.get("messages")
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            return
        from langchain_core.messages import AIMessage, BaseMessage, ToolMessage, message_to_dict

        from kedi.agent_adapter.compaction.models import RESPONSE_COMPLETE_METADATA_KEY
        from kedi.agent_adapter.request.budget import capture_history_usage

        if all(isinstance(message, BaseMessage) for message in messages):
            messages = list(messages)
            if response_complete and messages and isinstance(last := messages[-1], ToolMessage):
                messages[-1] = last.model_copy(
                    update={
                        "additional_kwargs": {
                            **last.additional_kwargs,
                            RESPONSE_COMPLETE_METADATA_KEY: True,
                        }
                    }
                )
            if run_state is not None and run_state.instruction_digest is not None:
                conversation.result_state["langchain_instruction_digest"] = (
                    run_state.instruction_digest
                )
                if isinstance(conversation, AdapterConversationContext):
                    conversation.cache_prefix_changed |= run_state.instructions_changed
            conversation.result_state["langchain_messages"] = [
                message_to_dict(_langchain_without_cache_control(message)) for message in messages
            ]
            for index in range(len(messages) - 1, -1, -1):
                message = messages[index]
                if isinstance(message, AIMessage):
                    usage = message.usage_metadata or {}
                    capture_history_usage(
                        conversation.result_state,
                        "langchain_messages",
                        input_tokens=usage.get("input_tokens", 0),
                        output_tokens=usage.get("output_tokens", 0),
                        trailing_messages=conversation.result_state["langchain_messages"][
                            index + 1 :
                        ],
                    )
                    break
            if isinstance(conversation, AdapterConversationContext):
                self._history_processor_runner.capture(
                    messages, conversation.result_state["langchain_messages"]
                )
                if response_complete:
                    conversation.mark_completed()

    def _create_agent(
        self,
        *,
        model: Any,
        tools: Sequence[Any],
        response_format: Any | None,
        system_prompt: Any | None,
        middleware: Sequence[Any] = (),
    ) -> Any:
        try:
            from langchain.agents import create_agent
        except ImportError as exc:
            raise ModuleNotFoundError(
                "LangChainAdapter requires langchain optional dependencies. "
                "Install with: uv add 'kedi[langchain]'"
            ) from exc
        kwargs: dict[str, Any] = {
            "model": model,
            "tools": list(tools),
            "system_prompt": system_prompt,
            "middleware": list(middleware),
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        from kedi.agent_adapter.subagents.control import current_live_input

        if current_live_input() is not None:
            from langgraph.checkpoint.memory import InMemorySaver

            from kedi.agent_adapter.adapters.langchain.checkpoint import KediCheckpointSerializer

            kwargs["checkpointer"] = InMemorySaver(serde=KediCheckpointSerializer())
        agent = create_agent(**kwargs)
        from .native import show_tools

        show_tools(middleware)
        return agent

    def _tools_for_run(self, mcp: Sequence[Any]) -> list[Any]:
        from .native import native_tools

        tools = [*self.scoped_tools, *mcp, *native_tools(self.active_profile)]
        names: set[str] = set()
        for tool in tools:
            name = tool.name
            if name in names:
                raise ValueError(
                    f"Duplicate LangChain tool name {name!r}; use distinct exposed names"
                )
            names.add(name)
        return tools

    def _approval_middleware_for_run(
        self,
        tools: Sequence[Any],
        *,
        codemode_enabled: bool = False,
    ) -> list[Any]:
        natives = self.active_profile.native_capabilities
        if not tools and not natives:
            return []
        known_specs = {tool.name: tool for tool in self.scoped_tool_specs}
        # Kedi asks about the calls a CodeMode program makes, not about the program.
        control_tools = CONTROL_TOOL_NAMES if codemode_enabled else frozenset()
        dispatcher = current_hook_dispatcher()
        has_tool_hooks = dispatcher is not None and any(
            dispatcher.handlers_for(event)
            for event in (
                "pre_tool_use",
                "post_tool_use",
                "post_tool_use_failure",
                "post_tool_result_failure",
            )
        )
        if (
            all(tool.name in control_tools for tool in tools)
            # A wrapped middleware can add a tool while the agent runs.
            and not natives
            and not has_tool_hooks
            and current_artifact_admission() is None
            and current_run_budget() is None
        ):
            return []
        tool_specs = list(known_specs.values())
        for tool in tools:
            name = getattr(tool, "name", None)
            if isinstance(name, str) and name not in known_specs:
                tool_specs.append(_langchain_tool_spec_from_native(tool, self.active_profile))
        return [
            _langchain_approval_middleware(
                profile=self.active_profile,
                tools=tool_specs,
                approval_ceiling=self._approval_ceiling_var.get(),
                tool_reason=self.active_tool_reason,
                control_tools=control_tools,
            )
        ]

    def _middleware_for_run(
        self,
        model: Any,
        tools: Sequence[Any],
        *,
        codemode_enabled: bool = False,
        structured: bool = False,
        accept_output: Callable[[Any], Any] | None = None,
        output_schema: dict[str, Any] | None = None,
        output_model: type[BaseModel] | None = None,
        output_state: SubagentOutputState | None = None,
        fallbacks: bool = True,
        submissions: SubmittedFields | None = None,
    ) -> list[Any]:
        from kedi import _durability
        from kedi.agent_adapter.adapters.langchain.duplicate_output import (
            LangChainDuplicateOutputMiddleware,
        )
        from kedi.agent_adapter.adapters.langchain.durability import KediDurabilityMiddleware
        from kedi.agent_adapter.adapters.langchain.fallback import LangChainModelFallbackMiddleware
        from kedi.agent_adapter.adapters.langchain.native import native_middleware
        from kedi.agent_adapter.adapters.langchain.request_retry import (
            LangChainTextStreamMiddleware,
            RequestRetryMiddleware,
        )
        from kedi.agent_adapter.adapters.langchain.runtime import (
            LangChainOutputCorrectionMiddleware,
            LangChainRunMiddleware,
            LangChainSubmittedOutputMiddleware,
        )
        from kedi.agent_adapter.adapters.langchain.tool_media import (
            LangChainToolMediaMiddleware,
        )
        from kedi.agent_adapter.request.retry import request_retry_limit

        # `> retries:` replaces the adapter's output corrections for this call.
        output_retries = (
            self._output_retries
            if self.active_profile.retries is None
            else self.active_profile.retries
        )
        # The correction middleware is outermost, so the run middleware admits each correction.
        from kedi.agent_adapter.codemode.submissions import turn_corrections
        from kedi.agent_adapter.tools.scope import required_tool_calls_for

        # Missing submitted fields, then tools the call requires (`@` captures).
        registered = self.scoped_tool_specs
        guards = self.active_profile.guards
        text_corrections = turn_corrections(submissions, retries=output_retries, tools=registered)
        required = required_tool_calls_for(registered)
        correction = (
            [
                LangChainOutputCorrectionMiddleware(
                    retries=output_retries,
                    accept=accept_output,
                    required=required,
                    judges=() if guards is None else guards.output,
                )
            ]
            if structured
            else [LangChainSubmittedOutputMiddleware(corrections=text_corrections)]
            if text_corrections is not None
            else []
        )
        selected = self.active_profile.fallback_models
        alternatives = (self.fallback_models if selected is None else selected) if fallbacks else ()
        backups = [
            self._chat_model_for_run(self._resolve_model(item) if isinstance(item, str) else item)
            for item in alternatives
        ]
        caching = _langchain_cache_middleware(
            model, enabled=self._conversation_var.get() is not None
        )
        hook = _durability._active()
        wrapped, provider_check = native_middleware(self)
        return [
            *correction,
            *wrapped,
            *(
                [
                    LangChainDuplicateOutputMiddleware(
                        schema=output_schema,
                        output_model=output_model,
                        output_state=output_state,
                    )
                ]
                if output_schema is not None
                else []
            ),
            *(caching if backups else []),
            *([LangChainModelFallbackMiddleware(*backups)] if backups else []),
            RequestRetryMiddleware(
                request_retry_limit(self.active_profile.settings, self.request_retries)
            ),
            LangChainTextStreamMiddleware(),
            LangChainRunMiddleware(
                archive=self._history_archive,
                scoped_tools=lambda: self.scoped_tool_specs,
                history_processor=self._history_processor_runner,
                model_id=_history_processor_model_id(model),
                tool_retries=self._tool_retries,
                conversation=self._conversation_var.get(),
                corrected=bool(correction),
            ),
            *(caching if not backups else []),
            *self._approval_middleware_for_run(tools, codemode_enabled=codemode_enabled),
            LangChainToolMediaMiddleware(model, media_limit=self.active_media_limit),
            *provider_check,
            # Innermost: a durability hook (#119) records the call itself, retries outside it.
            *(
                [KediDurabilityMiddleware(hook, self._tool_spec, *self._hook_model())]
                if hook is not None
                else []
            ),
        ]

    def _tool_spec(self, name: str) -> ToolSpec | None:
        """The scoped tool named ``name``."""
        return next((spec for spec in self.scoped_tool_specs if spec.name == name), None)

    @asynccontextmanager
    async def _projected_tools_for_run(
        self, submissions: SubmittedFields | None = None
    ) -> AsyncGenerator[CodeModeProjection, None]:
        async with mcp_tools(self.active_profile, adapter_shortname=self.shortname) as mcp:
            projection = self._tool_projection(self._tools_for_run(mcp), submissions)
            try:
                yield projection
            finally:
                await projection.close()

    def _tool_projection(
        self, native_tools: list[Any], submissions: SubmittedFields | None
    ) -> CodeModeProjection:
        admission = current_artifact_admission()
        if admission is not None:
            _manager, policy = admission
            warn_unmatched_tool_exclusions(policy, (tool.name for tool in native_tools))
        known_specs = {tool.name: tool for tool in self.scoped_tool_specs}
        # Validate application tools before replacing them with CodeMode controls.
        assert_run_budget_supported(
            self,
            opaque_tools=bool(self.active_profile.mcp_servers)
            or any(
                not isinstance(name := getattr(tool, "name", None), str)
                or name not in known_specs
                or (known_specs[name].metadata or {}).get("source") == "external"
                for tool in native_tools
            ),
        )
        settings = normalize_codemode_settings(
            self.active_profile.codemode or getattr(self, "codemode", None)
        )
        if settings is None or not settings.enabled:
            if submissions is not None:
                raise ValueError("submit_outputs requires CodeMode to be enabled")
            if self.active_tool_reason:
                from .reason import tools_with_reason

                native_tools = tools_with_reason(native_tools, self.scoped_tool_specs)
            return CodeModeProjection(tools=tuple(native_tools))

        limits = CodeModeLimits(**settings.limit_values())
        known_specs = {tool.name: tool for tool in self.scoped_tool_specs}
        specs: list[ToolSpec] = []
        direct: list[Any] = []
        for tool in native_tools:
            spec = known_specs.get(tool.name)
            if spec is None:
                if getattr(tool, "_injected_args_keys", None):
                    # It reads the agent's state, which only a call from the agent gives it.
                    if tool.name in CONTROL_TOOL_NAMES:
                        raise ValueError(f"CodeMode reserves tool name {tool.name!r}")
                    direct.append(tool)
                    continue
                spec = _langchain_tool_spec_from_native(tool, self.active_profile)
            elif spec.json_schema is None:
                spec = replace(spec, json_schema=_langchain_tool_parameters_schema(tool))
            specs.append(spec)
        projection = codemode_projection(
            specs,
            limits=limits,
            policies=(),
            policy_resolver=lambda tool: approval_policies(
                tool_approval_policy(tool, self.active_profile.approval),
                self._approval_ceiling_var.get(),
            ),
            adapter_shortname=self.shortname,
            tool_reason=self.active_tool_reason,
            preload_tools=settings.preload_tools,
            submissions=submissions,
            snapshots=run_sandbox_snapshots(settings),
        )
        return replace(projection, tools=(*projection.tools, *direct))


def _final_text(result: Any, submissions: SubmittedFields | None) -> str:
    """The run's final text; ``""`` when ``finalize()`` ended it after a cell, whose result is
    then its last message."""

    if submissions is not None and submissions.finalized:
        return ""
    return _langchain_text_response(result)


def _accept_typed_output(output_model: type[BaseModel], output: Any) -> BaseModel:
    """Validate structured output as JSON, the form the model produced, or ask for a correction."""
    from kedi.agent_adapter.adapters.langchain.runtime import structured_output_feedback

    try:
        return output_model.model_validate_json(
            json.dumps(output), context=media_validation_context()
        )
    except ValidationError as exc:
        raise OutputCorrection(structured_output_feedback(exc)) from exc


def _langchain_typed_output(
    output_type: type[Any],
) -> tuple[type[BaseModel], Callable[[Any], Any]]:
    if isinstance(output_type, type) and issubclass(output_type, BaseModel):
        return output_type, lambda value: value
    wrapper = create_model("KediTypedOutput", response=(output_type, ...))
    return wrapper, lambda value: value.response


def _history_processor_model_id(model: Any) -> str | None:
    from kedi.agent_adapter.adapters.langchain.history_processing import langchain_model_id

    return langchain_model_id(model)
