from __future__ import annotations

from contextlib import AbstractContextManager, AsyncExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Generator, Mapping, Sequence, cast

from kedi import _durability
from kedi.agent_adapter.adapters.claude.fatal_errors import fatal_hook_errors, record_fatal_error
from kedi.agent_adapter.adapters.claude.hooks import (
    _with_kedi_approval_hook,
    _with_submitted_output_hook,
)
from kedi.agent_adapter.adapters.claude.media import claude_prompt
from kedi.agent_adapter.adapters.claude.messages import (
    _claude_final_text,
    _claude_instructions,
    _claude_invocation_usage,
    _claude_session_cost_before,
    _claude_session_place,
    _claude_session_state,
    _claude_terminal_error,
    _is_result_message,
    _observe_claude_message,
    _output_json_schema,
    _set_claude_system_prompt,
    _structured_output_value,
    _turn_attempt,
    _turn_subject,
)
from kedi.agent_adapter.adapters.claude.tools import (
    _claude_external_mcp_servers,
    _claude_sdk,
    _claude_sdk_mcp_server,
)
from kedi.agent_adapter.approvals.policy import ApprovalPolicy
from kedi.agent_adapter.codemode import CodeModeLimits, materialize_mcp_tool_specs
from kedi.agent_adapter.codemode.submissions import (
    SUBMIT_INSTRUCTIONS,
    SubmittedFields,
    request_submissions,
    turn_corrections,
)
from kedi.agent_adapter.codemode.tool_specs import (
    CONTROL_TOOL_NAMES,
    CodeModeProjection,
    append_codemode_instructions,
    approval_policies,
    codemode_projection,
)
from kedi.agent_adapter.compaction.native_settings import validate_claude_native_compaction
from kedi.agent_adapter.conversation import (
    AdapterConversationContext,
    prompt_in_session,
    warn_session_starts_anew,
)
from kedi.agent_adapter.events import agent_event_run
from kedi.agent_adapter.hooks import HookHandler, HookRegistrationMixin, hooked_agent_run
from kedi.agent_adapter.invocation import invocation_observer, report_invocation
from kedi.agent_adapter.meta import AdapterCapabilities, AgentAdapterKind, HookCapabilities
from kedi.agent_adapter.output_schema import build_output_model
from kedi.agent_adapter.request import take_prompt_media
from kedi.agent_adapter.request.context import run_sandbox_snapshots
from kedi.agent_adapter.subagents import SubagentConversationContext, SubagentExecutionRequest
from kedi.agent_adapter.subagents.attempts import DelegationFailurePolicy, delegation_scope
from kedi.agent_adapter.subagents.limits import SubagentUsageLimits
from kedi.agent_adapter.tools.scope import ToolScope
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import (
    AgentProfile,
    CodeModeSettings,
    adapter_codemode_settings,
    normalize_codemode_settings,
)
from kedi.agent_profile.settings import (
    CLAUDE_AGENT_SETTING_KEYS,
    claude_agent_settings,
    media_limit_bytes,
)
from kedi.effort import pydantic_effort_value
from kedi.resolved_types import ResolvedKediType

from .tools import _CLAUDE_KEDI_MCP_TOOL_PREFIX

if TYPE_CHECKING:
    from claude_agent_sdk import Message, ResultMessage

OutputDataT = Any


CLAUDE_CODE_TOOLS_PRESET: Mapping[str, str] = {
    "type": "preset",
    "preset": "claude_code",
}


CLAUDE_CODE_PERMISSION_MODE = "acceptEdits"

# What Claude Code adds to a run by itself and no setting source covers: the memory it keeps of
# the directory, and the connectors of the claude.ai account it is logged in with.
CLAUDE_CODE_OWN_CONTEXT_OFF: Mapping[str, str] = {
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
}

# The tool Claude Code answers a structured request with: Kedi asked for it, so no approval
# policy stands between the model and its answer.
CLAUDE_CODE_STRUCTURED_OUTPUT_TOOL = "StructuredOutput"


def claude_code_model_name(model: str | None) -> str | None:
    """Claude Code's name for a Kedi model ID: ``anthropic/claude-x`` runs as ``claude-x``."""

    if model is None:
        return None
    provider, slash, name = model.partition("/")
    return name if slash and provider == "anthropic" and name else model


class ClaudeAdapter(HookRegistrationMixin):
    """Adapter for Anthropic's Claude Agent SDK harness."""

    kind: AgentAdapterKind = "agent-harness"
    shortname = "claude"
    supports_native_subagent_resume = True
    # A Claude session has one system prompt, and a turn under another starts a new session:
    # in a conversation, what a call adds to the instructions goes in its prompt (#462).
    session_system_prompt = True
    capabilities = AdapterCapabilities(
        supports_structured_output=True,
        supports_tool_registration=True,
        supports_mcp=True,
        supports_profile_override=True,
        supports_model_override=True,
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
        supports_native_artifacts=False,
        supports_stateful_history=True,
        supports_token_usage=True,
        supports_history_processing=False,
        supports_history_replay=False,
        supports_native_compaction=True,
        supports_stream_events=True,
        supports_text_deltas=True,
        supports_media_input=True,
        supports_image_output=False,
        supports_audio_output=False,
        hooks=HookCapabilities.full(
            tool_bridge="native",
            tool_origins=frozenset({"kedi", "mcp", "provider_builtin"}),
            withholds_results=False,
        ),
        settings=CLAUDE_AGENT_SETTING_KEYS,
    )

    def __init__(
        self,
        model: str | None = None,
        *,
        model_settings: dict[str, Any] | None = None,
        subagent_failure_policy: DelegationFailurePolicy = "fail_closed",
        codemode: bool | CodeModeSettings = False,
        query_artifact: bool = False,
        output_retries: int = 1,
        hook_handler: HookHandler | None = None,
        **kwargs: Any,
    ) -> None:
        self._init_hook_registration(hook_handler)
        if not isinstance(query_artifact, bool):
            raise TypeError("query_artifact must be a boolean")
        if (
            isinstance(output_retries, bool)
            or not isinstance(output_retries, int)
            or output_retries < 0
        ):
            raise ValueError("output_retries must be a non-negative integer")
        # Corrections Kedi sends per call when a submit_outputs turn ends with fields missing.
        self._output_retries = output_retries
        self.query_artifact = query_artifact
        if subagent_failure_policy not in {"recover", "fail_closed"}:
            raise ValueError(f"Unknown subagent failure policy: {subagent_failure_policy!r}")
        self._model = model
        self._settings = claude_agent_settings(model_settings or {})
        self._extra_kwargs = dict(kwargs)
        self._subagent_failure_policy: DelegationFailurePolicy = subagent_failure_policy
        self.codemode = adapter_codemode_settings(codemode)
        self._tool_scope = ToolScope()
        self._profile_stack_var: ContextVar[tuple[AgentProfile, ...]] = ContextVar(
            f"kedi_claude_profile_stack_{id(self)}",
            default=(),
        )
        self._approval_ceiling_var: ContextVar[tuple[ApprovalPolicy | None, ...]] = ContextVar(
            f"kedi_claude_approval_ceiling_{id(self)}",
            default=(),
        )
        self._conversation_var: ContextVar[
            AdapterConversationContext | SubagentConversationContext | None
        ] = ContextVar(
            f"kedi_claude_conversation_{id(self)}",
            default=None,
        )

    def tool_scope(self, tools: Sequence[Any] = ()) -> AbstractContextManager[None]:
        return self._tool_scope.tool_scope(tools)

    def register_tool(self, tool: ToolSpec) -> None:
        self._tool_scope.register_tool(tool)

    @property
    def scoped_tools(self) -> tuple[ToolSpec, ...]:
        return cast(tuple[ToolSpec, ...], self._tool_scope.scoped_tools)

    @property
    def active_profile(self) -> AgentProfile:
        stack = self._profile_stack_var.get()
        return stack[-1] if stack else AgentProfile.empty()

    @staticmethod
    def type_builder(output_schema: dict[str, ResolvedKediType]) -> type:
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

        result = await self._query_result(
            prompt=template,
            output_type=resolved_output_type,
            output_schema=None,
            kwargs=kwargs,
            emit_final=False,
        )
        structured_output = getattr(result, "structured_output", None)
        if structured_output is None:
            raise ValueError("Claude Agent SDK did not return structured_output.")
        return _structured_output_value(structured_output, resolved_output_type)

    @hooked_agent_run("template")
    async def produce_subagent(
        self,
        *,
        template: str,
        output_schema: dict[str, Any],
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        result = await self._query_result(
            prompt=template,
            output_type=None,
            output_schema=output_schema,
            kwargs=kwargs,
            emit_final=False,
        )
        structured_output = getattr(result, "structured_output", None)
        if not isinstance(structured_output, Mapping):
            raise TypeError("Claude subagent structured output must be an object")
        return structured_output

    @hooked_agent_run("prompt")
    async def invoke(self, *, prompt: str, **kwargs: Any) -> str:
        submissions = request_submissions()
        result = await self._query_result(
            prompt=prompt,
            output_type=None,
            output_schema=None,
            kwargs=kwargs,
            emit_final=True,
            submissions=submissions,
        )
        return _claude_final_text(result, may_be_empty=submissions is not None)

    async def _query_result(
        self,
        *,
        prompt: str,
        output_type: type[Any] | None,
        output_schema: dict[str, Any] | None,
        kwargs: Mapping[str, Any],
        emit_final: bool,
        submissions: SubmittedFields | None = None,
    ) -> ResultMessage:
        sdk = _claude_sdk()
        run_kwargs = dict(kwargs)
        instructions = cast(str | None, run_kwargs.pop("instructions", None))
        if submissions is not None and self._conversation_var.get() is not None:
            # The session keeps one system prompt: how to submit comes with the request.
            prompt = f"{SUBMIT_INSTRUCTIONS}\n\n{prompt}"
        # The first native run in the request takes its attachments; nested runs get none.
        attachments = take_prompt_media()
        async with AsyncExitStack() as stack:
            projection, codemode_settings = await self._projected_tools_for_run(stack, submissions)
            options = self._options_for_run(
                sdk,
                output_type=output_type,
                output_schema=output_schema,
                instructions=instructions,
                run_kwargs=run_kwargs,
                tools=cast(Sequence[ToolSpec], projection.tools),
                codemode_settings=codemode_settings,
                codemode_preloaded_tools=projection.preloaded_tools,
                submissions=submissions,
            )
            conversation = self._conversation_var.get()
            if conversation is not None and options.resume is not None:
                prompt = prompt_in_session(
                    conversation.resume_state, prompt, _claude_instructions(options.system_prompt)
                )
            sdk_prompt = claude_prompt(
                prompt,
                attachments,
                model=self._model_for_run(),
                media_limit=media_limit_bytes(self.active_profile.settings),
            )
            result: ResultMessage | None = None
            compacted = False
            message_index = 0
            with (
                delegation_scope(self._subagent_failure_policy),
                agent_event_run(self.shortname) as resolver,
                fatal_hook_errors() as check_hooks,
            ):
                if resolver is not None and resolver.streams_text:
                    # A Stream[str] call reads the raw text deltas; other calls keep whole messages.
                    options = replace(options, include_partial_messages=True)

                def observe_message(message: Message) -> None:
                    nonlocal result, compacted, message_index
                    check_hooks()
                    terminal_error = _claude_terminal_error(
                        sdk, message, options.setting_sources or ()
                    )
                    if terminal_error is not None:
                        raise RuntimeError(terminal_error)
                    if resolver is not None:
                        message_index = _observe_claude_message(
                            sdk,
                            message,
                            resolver,
                            message_index,
                        )
                    if getattr(message, "subtype", None) == "compact_boundary":
                        compacted = True
                    if _is_result_message(sdk, message):
                        result = cast("ResultMessage", message)
                        cost_before = _claude_session_cost_before(conversation, result)
                        if conversation is not None:
                            conversation.result_state.update(
                                _claude_session_state(result, options, compacted=compacted)
                            )
                        if invocation_observer() is not None:
                            report_invocation(
                                _claude_invocation_usage(message, session_cost_before=cost_before)
                            )

                from kedi.agent_adapter.subagents.control import current_live_input

                control = current_live_input()
                # A query made inside a turn (a judge asking Claude from a tool's approval) is
                # part of that turn: the turn's name is for the turn's own sessions, not its.
                nested = _durability._in_turn()
                notes = _durability._turn_notes_in()
                # How a durable run makes a recorded call of the turn again (#119).
                turn_tools = {
                    tool.name: _durability._turn_tool(tool).fn
                    for tool in cast(Sequence[ToolSpec], projection.tools)
                }

                async def send() -> tuple[ResultMessage, bool]:
                    nonlocal result
                    turn_options, turn_prompt = _turn_attempt(
                        sdk, options, sdk_prompt, None if nested else notes
                    )
                    if control is None:
                        async for message in sdk.query(prompt=turn_prompt, options=turn_options):
                            observe_message(message)
                    else:
                        from .live import run_query

                        result = await run_query(
                            turn_options, turn_prompt, control, observe_message, text=prompt
                        )
                    check_hooks()
                    answered = result
                    if answered is None:
                        raise RuntimeError("Claude Agent SDK did not return a result message.")
                    if bool(getattr(answered, "is_error", False)):
                        raise RuntimeError(
                            str(getattr(answered, "result", "Claude Agent SDK run failed."))
                        )
                    # What an attempt that was cut did to the session is not known.
                    return answered, compacted or (notes is not None and notes.kept)

                kept_outside = (
                    "code mode"
                    if codemode_settings is not None and codemode_settings.enabled
                    else "output fields its tools submit"
                    if submissions is not None
                    else "live input"
                    if control is not None
                    else None
                )
                finished, compacted = await _durability._harness_turn(
                    self.shortname,
                    _turn_subject(
                        prompt, attachments, options, cast(Sequence[ToolSpec], projection.tools)
                    )
                    if notes is not None
                    else {},
                    notes,
                    send,
                    unrecorded=kept_outside,
                    call=lambda name, arguments, _: turn_tools[name](**arguments),
                    keeps=True,
                )
                if conversation is not None:
                    conversation.result_state.update(
                        _claude_session_state(finished, options, compacted=compacted)
                    )
                    if isinstance(conversation, AdapterConversationContext):
                        conversation.mark_completed()
                if resolver is not None:
                    resolver.complete_run(
                        final_text=(
                            _claude_final_text(finished, may_be_empty=submissions is not None)
                            if emit_final
                            else None
                        )
                    )
                return finished

    def invoke_sync(self, *, prompt: str, **kwargs: Any) -> str:
        from kedi.agent_adapter.execution import run_sync

        return run_sync(self.invoke(prompt=prompt, **kwargs))

    def produce_sync(
        self,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        output_type: type[OutputDataT] | None = None,
        **kwargs: Any,
    ) -> OutputDataT:
        from kedi.agent_adapter.execution import run_sync

        return run_sync(
            self.produce(template, output_schema=output_schema, output_type=output_type, **kwargs)
        )

    def default_model(self) -> str | None:
        return self._model

    def telemetry_model_name(self) -> str | None:
        return self._model

    @contextmanager
    def profile_override(self, profile: AgentProfile) -> Generator[None, None, None]:
        stack_var = self._profile_stack_var
        token = stack_var.set((*stack_var.get(), profile))
        try:
            yield
        finally:
            stack_var.reset(token)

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
        try:
            with (
                self.tool_scope(request.tools),
                self.profile_override(request.profile),
                self.approval_ceiling(request.approval_ceiling),
            ):
                yield
        finally:
            self._conversation_var.reset(token)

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
    def subagent_run_kwargs(limits: SubagentUsageLimits) -> dict[str, Any]:
        return {"max_turns": limits.request_limit}

    def _model_for_run(self) -> str | None:
        return claude_code_model_name(self.active_profile.model or self._model)

    def _settings_for_run(self) -> dict[str, Any]:
        settings = {
            **dict(self._extra_kwargs),
            **dict(self._settings),
            **claude_agent_settings(self.active_profile.settings),
        }
        if self.active_profile.effort is not None:
            settings["effort"] = pydantic_effort_value(self.active_profile.effort)
        return settings

    def _options_for_run(
        self,
        sdk: Any,
        *,
        output_type: type[Any] | None,
        output_schema: dict[str, Any] | None,
        instructions: str | None,
        run_kwargs: Mapping[str, Any],
        tools: Sequence[ToolSpec] | None = None,
        codemode_settings: CodeModeSettings | None = None,
        codemode_preloaded_tools: Sequence[Mapping[str, Any]] = (),
        submissions: SubmittedFields | None = None,
    ) -> Any:
        run_tools = tuple(self.scoped_tools if tools is None else tools)
        codemode_enabled = codemode_settings is not None and codemode_settings.enabled
        options_kwargs = {
            **self._settings_for_run(),
            **dict(run_kwargs),
        }
        compaction = self.active_profile.compaction
        if self.active_profile.history is True and compaction is not None:
            validate_claude_native_compaction(compaction)
        options_kwargs.setdefault("tools", dict(CLAUDE_CODE_TOOLS_PRESET))
        options_kwargs.setdefault("permission_mode", CLAUDE_CODE_PERMISSION_MODE)
        # A run holds what its program says. Claude Code's settings files bring instructions, hooks,
        # plugins and servers of their own, so a program names the sources it wants.
        options_kwargs.setdefault("setting_sources", [])
        options_kwargs["env"] = {
            **CLAUDE_CODE_OWN_CONTEXT_OFF,
            **dict(options_kwargs.get("env") or {}),
        }
        model = self._model_for_run()
        if model is not None:
            options_kwargs["model"] = model
        system_prompt = append_codemode_instructions(
            self.active_profile.call_instructions(instructions),
            enabled=codemode_enabled,
            preloaded_tools=codemode_preloaded_tools,
            submit_outputs=submissions is not None and self._conversation_var.get() is None,
            snapshots=codemode_settings is not None and codemode_settings.snapshots,
        )
        _set_claude_system_prompt(
            options_kwargs,
            system_prompt,
            codemode_enabled=codemode_enabled,
            codemode_preloaded_tools=codemode_preloaded_tools,
        )

        mcp_servers, allowed_tools = self._mcp_servers_for_run(
            sdk,
            tools=run_tools,
            include_external=not codemode_enabled,
        )
        if mcp_servers:
            existing_servers = options_kwargs.get("mcp_servers")
            if isinstance(existing_servers, Mapping):
                options_kwargs["mcp_servers"] = {
                    **dict(existing_servers),
                    **mcp_servers,
                }
            else:
                options_kwargs["mcp_servers"] = mcp_servers
        if allowed_tools:
            existing_allowed = options_kwargs.get("allowed_tools")
            if isinstance(existing_allowed, (list, tuple)):
                options_kwargs["allowed_tools"] = [*existing_allowed, *allowed_tools]
            else:
                options_kwargs["allowed_tools"] = allowed_tools
        conversation = self._conversation_var.get()
        if conversation is not None and "claude_session_id" in conversation.resume_state:
            state = conversation.resume_state
            # Tools, settings, effort and hooks are given to each run, also of a resumed session.
            if state.get("claude_session_place") in {None, _claude_session_place(options_kwargs)}:
                options_kwargs.setdefault("resume", state["claude_session_id"])
            else:
                warn_session_starts_anew(
                    "Claude Code keeps a session in the directory it runs in, which changed."
                )
                if isinstance(conversation, AdapterConversationContext):
                    conversation.cache_prefix_changed = True
        if output_schema is not None:
            options_kwargs["output_format"] = {
                "type": "json_schema",
                "schema": output_schema,
            }
        elif output_type is not None:
            options_kwargs["output_format"] = {
                "type": "json_schema",
                "schema": _output_json_schema(output_type),
            }
        options_kwargs["hooks"] = _with_kedi_approval_hook(
            sdk,
            options_kwargs.get("hooks"),
            profile=self.active_profile,
            tools=run_tools,
            approval_ceiling=self._approval_ceiling_var.get(),
            passthrough_tool_names=frozenset({CLAUDE_CODE_STRUCTURED_OUTPUT_TOOL})
            | (
                frozenset(f"{_CLAUDE_KEDI_MCP_TOOL_PREFIX}{name}" for name in CONTROL_TOOL_NAMES)
                if codemode_enabled
                else frozenset()
            ),
        )
        # Missing submitted fields, then tools the call requires (`@` captures).
        corrections = turn_corrections(
            submissions, retries=self._output_retries, tools=self.scoped_tools
        )
        if corrections is not None:
            options_kwargs["hooks"] = _with_submitted_output_hook(
                sdk,
                options_kwargs["hooks"],
                corrections,
                cell_tool=f"{_CLAUDE_KEDI_MCP_TOOL_PREFIX}execute_code",
            )
        options_cls = getattr(sdk, "ClaudeAgentOptions")
        return options_cls(**options_kwargs)

    def _mcp_servers_for_run(
        self,
        sdk: Any,
        *,
        tools: Sequence[ToolSpec] | None = None,
        include_external: bool = True,
    ) -> tuple[dict[str, Any], list[str]]:
        run_tools = tuple(self.scoped_tools if tools is None else tools)
        mcp_servers = _claude_external_mcp_servers(self.active_profile) if include_external else {}
        allowed_tools: list[str] = []
        if run_tools:
            # In a durable run each call a turn makes goes to the hook (#119).
            mcp_servers["kedi"] = _claude_sdk_mcp_server(
                sdk, [_durability._turn_tool(tool) for tool in run_tools]
            )
            allowed_tools.extend(f"mcp__kedi__{tool.name}" for tool in run_tools)
        return mcp_servers, allowed_tools

    async def _projected_tools_for_run(
        self,
        stack: AsyncExitStack,
        submissions: SubmittedFields | None = None,
    ) -> tuple[CodeModeProjection, CodeModeSettings | None]:
        settings = normalize_codemode_settings(
            self.active_profile.codemode or getattr(self, "codemode", None)
        )
        if settings is None or not settings.enabled:
            if submissions is not None:
                raise ValueError("submit_outputs requires CodeMode to be enabled")
            return CodeModeProjection(tools=tuple(self.scoped_tools)), None

        mcp_tools = await materialize_mcp_tool_specs(
            stack,
            self.active_profile.mcp_servers,
            adapter_shortname=self.shortname,
        )
        projection = codemode_projection(
            (*self.scoped_tools, *mcp_tools),
            limits=CodeModeLimits(**settings.limit_values()),
            policies=approval_policies(
                self.active_profile.approval,
                self._approval_ceiling_var.get(),
            ),
            adapter_shortname=self.shortname,
            preload_tools=settings.preload_tools,
            submissions=submissions,
            snapshots=run_sandbox_snapshots(settings),
            on_fatal_error=record_fatal_error,
        )
        stack.push_async_callback(projection.close)
        return projection, settings
