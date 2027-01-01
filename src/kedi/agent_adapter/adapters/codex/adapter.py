from __future__ import annotations

import asyncio
import inspect
import json
import os
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar, copy_context
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import sha256
from typing import Any, Awaitable, Callable, Generator, Mapping, Sequence, cast

from jsonschema.validators import validator_for
from pydantic import TypeAdapter, ValidationError

from kedi import _durability
from kedi.agent_adapter.adapters.codex.app_server import (
    CodexAppServerClient,
    CodexAppServerProtocolError,
    CodexTurnResult,
    ServerApprovalHandler,
)
from kedi.agent_adapter.adapters.codex.media import codex_turn_input
from kedi.agent_adapter.approvals.policy import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    ToolRisk,
    resolve_tool_approval_async,
)
from kedi.agent_adapter.codemode import CodeModeLimits
from kedi.agent_adapter.codemode.submissions import (
    SUBMIT_INSTRUCTIONS,
    SubmittedFields,
    request_submissions,
    turn_corrections,
)
from kedi.agent_adapter.codemode.tool_specs import (
    CodeModeToolSpecBridge,
    append_codemode_instructions,
    approval_policies,
)
from kedi.agent_adapter.compaction.native_settings import codex_thread_params_with_native_compaction
from kedi.agent_adapter.conversation import (
    SESSION_INSTRUCTIONS,
    AdapterConversationContext,
    prompt_in_session,
    session_instructions,
    warn_session_starts_anew,
)
from kedi.agent_adapter.events import agent_event_run
from kedi.agent_adapter.execution import run_stop
from kedi.agent_adapter.hooks import (
    HookHandler,
    HookRegistrationMixin,
    current_hook_dispatcher,
    hooked_agent_run,
    with_hook_lifecycle,
)
from kedi.agent_adapter.invocation import InvocationUsage, invocation_observer, report_invocation
from kedi.agent_adapter.meta import AdapterCapabilities, AgentAdapterKind, HookCapabilities
from kedi.agent_adapter.output_schema import (
    OutputCorrection,
    build_output_model,
    validate_answer,
)
from kedi.agent_adapter.request import take_prompt_media
from kedi.agent_adapter.request.context import run_sandbox_snapshots
from kedi.agent_adapter.request.prompts import output_correction
from kedi.agent_adapter.run_ending import RUN_ENDING_ERRORS, ends_run
from kedi.agent_adapter.subagents import (
    SubagentConversationContext,
    SubagentExecutionRequest,
    SubagentOutputState,
    accept_subagent_output,
)
from kedi.agent_adapter.subagents.attempts import DelegationFailurePolicy, delegation_scope
from kedi.agent_adapter.subagents.limits import SubagentUsageLimits
from kedi.agent_adapter.tools.execution import (
    arguments_target_secret_file,
    with_approval_policies,
)
from kedi.agent_adapter.tools.scope import ToolScope
from kedi.agent_adapter.tools.specs import ToolSpec, tool_parameters_schema
from kedi.agent_profile import (
    AgentProfile,
    CodeModeSettings,
    adapter_codemode_settings,
    normalize_codemode_settings,
)
from kedi.agent_profile.settings import (
    CODEX_AGENT_SETTING_KEYS,
    codex_agent_settings,
    media_limit_bytes,
)
from kedi.effort import pydantic_effort_value
from kedi.resolved_types import ResolvedKediType

OutputDataT = Any


CODEX_DEFAULT_SANDBOX = "workspace-write"


CODEX_SUPPORTED_STRING_FORMATS = frozenset(
    {
        "date",
        "date-time",
        "duration",
        "email",
        "time",
    }
)


@dataclass(frozen=True)
class _CodexThread:
    """The thread a run's turn goes to, with digests of its tools and its settings."""

    tools: str
    settings: str
    id: str | None
    """The conversation's thread, or ``None`` for a new one."""
    fork: bool
    """The turn goes to a fork of the thread: that one takes the run's settings."""


@dataclass(frozen=True)
class _CodexRun:
    thread_params: dict[str, Any]
    turn_params: dict[str, Any]
    tools: dict[str, Any]
    native_approval_handler: ServerApprovalHandler
    timeout: float
    thread: _CodexThread
    # The value of the turn's final message, or an error: for a run with an output schema.
    read: Callable[[str], Any] | None = None
    codemode_bridge: CodeModeToolSpecBridge | None = None
    submissions: SubmittedFields | None = None
    # Errors that end the run, out of a tool, an approval or a CodeMode cell: the App Server
    # answers the model with them, so the turn is ended and the first one raised.
    fatal_errors: list[Exception] = field(default_factory=list)

    def finishes(self) -> bool:
        """Whether the turn ends after a tool call: after an error that ends the run, and after a
        cell whose finalize() returned True."""
        return bool(self.fatal_errors) or (
            self.submissions is not None and self.submissions.finalized
        )

    def value(self, result: CodexTurnResult) -> Any:
        assert self.read is not None
        return self.read(result.text)

    def invalid(self, answer: str) -> str | None:
        """What is wrong with the answer, for the model to correct it."""

        assert self.read is not None
        try:
            self.read(answer)
        except OutputCorrection as error:
            return str(error)
        except (ValidationError, CodexAppServerProtocolError) as error:
            return output_correction(error.__cause__ or error)
        return None

    def raise_fatal(self) -> None:
        if self.fatal_errors:
            raise self.fatal_errors[0]


class CodexAdapter(HookRegistrationMixin):
    """Kedi adapter backed directly by Codex App Server JSON-RPC."""

    kind: AgentAdapterKind = "agent-harness"
    shortname = "codex"
    # A thread keeps its developer instructions, and a turn under others starts a new thread:
    # in a conversation, what a call adds to the instructions goes in its prompt (#462).
    session_system_prompt = True
    capabilities = AdapterCapabilities(
        supports_structured_output=True,
        supports_tool_registration=True,
        supports_mcp=False,
        supports_profile_override=True,
        supports_model_override=True,
        supports_effort=True,
        supports_settings=True,
        supports_codemode=True,
        supports_codemode_submit_outputs=True,
        supports_native_approvals=True,
        supports_native_approval_handler=False,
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
            tool_bridge="kedi",
            tool_origins=frozenset({"kedi"}),
        ),
        supported_json_schema_formats=CODEX_SUPPORTED_STRING_FORMATS,
        settings=CODEX_AGENT_SETTING_KEYS,
    )

    def __init__(
        self,
        model: str | None = None,
        *,
        model_settings: Mapping[str, Any] | None = None,
        command: Sequence[str] = ("codex", "app-server", "--stdio"),
        env: Mapping[str, str] | None = None,
        request_timeout: float = 30,
        turn_timeout: float = 300,
        client: CodexAppServerClient | None = None,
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
        self._settings = {
            **codex_agent_settings(model_settings or {}),
            **self._validated_settings(kwargs),
        }
        self._turn_timeout = turn_timeout
        self._subagent_failure_policy: DelegationFailurePolicy = subagent_failure_policy
        self.codemode = adapter_codemode_settings(codemode)
        self._client = client or CodexAppServerClient(
            command,
            env=env,
            request_timeout=request_timeout,
        )
        self._tool_scope = ToolScope()
        self._profile_stack_var: ContextVar[tuple[AgentProfile, ...]] = ContextVar(
            f"kedi_codex_profile_stack_{id(self)}",
            default=(),
        )
        self._approval_ceiling_var: ContextVar[tuple[ApprovalPolicy | None, ...]] = ContextVar(
            f"kedi_codex_approval_ceiling_{id(self)}",
            default=(),
        )
        self._conversation_var: ContextVar[
            AdapterConversationContext | SubagentConversationContext | None
        ] = ContextVar(
            f"kedi_codex_conversation_{id(self)}",
            default=None,
        )
        self._subagent_output_state_var: ContextVar[SubagentOutputState | None] = ContextVar(
            f"kedi_codex_subagent_output_state_{id(self)}",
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
    def type_builder(output_schema: dict[str, ResolvedKediType]) -> type[Any]:
        return build_output_model(output_schema)

    @hooked_agent_run("template")
    async def produce(
        self,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        output_type: type[OutputDataT] | None = None,
        **kwargs: Any,
    ) -> OutputDataT:
        run = self._prepare_run(template, output_schema, output_type, kwargs)
        result = await self._run_async(run, emit_final=False)
        return cast(OutputDataT, run.value(result))

    @hooked_agent_run("prompt")
    async def invoke(self, *, prompt: str, **kwargs: Any) -> str:
        run = self._prepare_invoke(prompt, kwargs, request_submissions())
        result = await self._run_async(run, emit_final=True)
        return result.text

    @hooked_agent_run("template")
    async def produce_subagent(
        self,
        *,
        template: str,
        output_schema: dict[str, Any],
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        validator = validator_for(output_schema)(output_schema)
        output_state = self._subagent_output_state_var.get()
        run = self._prepare_turn(
            template,
            kwargs,
            output_schema=_codex_json_schema(output_schema),
            read=lambda answer: accept_subagent_output(
                _json_object(answer), validator, output_state
            ),
        )
        result = await self._run_async(run, emit_final=False)
        return cast(Mapping[str, Any], run.value(result))

    @hooked_agent_run("template")
    def produce_sync(
        self,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        output_type: type[OutputDataT] | None = None,
        **kwargs: Any,
    ) -> OutputDataT:
        if self._codemode_settings() is not None:
            from kedi.agent_adapter.execution import run_sync

            return run_sync(
                self.produce(
                    template,
                    output_schema=output_schema,
                    output_type=output_type,
                    **kwargs,
                )
            )
        run = self._prepare_run(template, output_schema, output_type, kwargs)
        result = self._run_sync(run, emit_final=False)
        return cast(OutputDataT, run.value(result))

    @hooked_agent_run("prompt")
    def invoke_sync(self, *, prompt: str, **kwargs: Any) -> str:
        if self._codemode_settings() is not None:
            from kedi.agent_adapter.execution import run_sync

            return run_sync(self.invoke(prompt=prompt, **kwargs))
        run = self._prepare_invoke(prompt, kwargs)
        result = self._run_sync(run, emit_final=True)
        return result.text

    def close(self) -> None:
        self._client.close()

    async def aclose(self) -> None:
        await self._client.aclose()

    def default_model(self) -> str | None:
        return self._model

    def telemetry_model_name(self) -> str | None:
        return self._model

    @contextmanager
    def profile_override(self, profile: AgentProfile) -> Generator[None, None, None]:
        token = self._profile_stack_var.set((*self._profile_stack_var.get(), profile))
        try:
            yield
        finally:
            self._profile_stack_var.reset(token)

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
    def conversation_scope(
        self,
        conversation: AdapterConversationContext | None,
    ) -> Generator[None, None, None]:
        token = self._conversation_var.set(conversation)
        try:
            yield
        finally:
            self._conversation_var.reset(token)

    @contextmanager
    def subagent_scope(self, request: SubagentExecutionRequest) -> Generator[None, None, None]:
        token = self._conversation_var.set(request.conversation)
        output_token = self._subagent_output_state_var.set(request.output_state)
        with (
            self.tool_scope(request.tools),
            self.profile_override(request.profile),
            self.approval_ceiling(request.approval_ceiling),
        ):
            try:
                yield
            finally:
                self._subagent_output_state_var.reset(output_token)
                self._conversation_var.reset(token)

    @staticmethod
    def subagent_run_kwargs(limits: SubagentUsageLimits) -> dict[str, Any]:
        return {}

    async def _run_async(
        self,
        run: _CodexRun,
        *,
        emit_final: bool,
    ) -> CodexTurnResult:
        try:
            with (
                self._turn_with_media(run) as run,
                delegation_scope(self._subagent_failure_policy),
                agent_event_run(self.shortname) as resolver,
            ):
                conversation = self._conversation_var.get()
                tool_context = copy_context()
                approval_context = copy_context()
                notes = _durability._turn_notes_in(tool_context, approval_context)
                follow_up = self._follow_up(run)
                if conversation is None:
                    result = await self._turn(
                        run,
                        notes,
                        self._client.run_stateless_turn,
                        thread_params=run.thread_params,
                        turn_params=run.turn_params,
                        tools=run.tools,
                        tool_context=tool_context,
                        turn_timeout=run.timeout,
                        approval_handler=run.native_approval_handler,
                        approval_context=approval_context,
                        event_resolver=resolver,
                        follow_up=follow_up,
                        final_message_optional=run.submissions is not None,
                        finish_when=run.finishes,
                        raise_fatal=run.raise_fatal,
                    )
                else:
                    result = await self._turn(
                        run,
                        notes,
                        self._client.run_conversation_turn,
                        thread_id=run.thread.id,
                        fork=run.thread.fork,
                        thread_params=run.thread_params,
                        turn_params=run.turn_params,
                        tools=run.tools,
                        tool_context=tool_context,
                        turn_timeout=run.timeout,
                        approval_handler=run.native_approval_handler,
                        approval_context=approval_context,
                        event_resolver=resolver,
                        follow_up=follow_up,
                        final_message_optional=run.submissions is not None,
                        finish_when=run.finishes,
                        raise_fatal=run.raise_fatal,
                        keep_unfinished=notes is not None,
                    )
                    self._commit_conversation_turn(conversation, run, result)
                if invocation_observer() is not None:
                    report_invocation(_codex_invocation_usage(result))
                from kedi.agent_adapter.subagents.control import (
                    RunInterrupted,
                    current_live_input,
                    current_live_revision,
                )

                control = current_live_input()
                if control is not None:
                    await control.wait_quiescent()
                    if (
                        result.turn.get("status") == "interrupted" and not result.finished
                    ) or control.revision != current_live_revision(control):
                        raise RunInterrupted
                if resolver is not None:
                    resolver.complete_run(final_text=result.text if emit_final else None)
                return result
        finally:
            if run.codemode_bridge is not None:
                await run.codemode_bridge.close()

    async def _turn(
        self,
        run: _CodexRun,
        notes: Any,
        send: Callable[..., Awaitable[CodexTurnResult]],
        **request: Any,
    ) -> CodexTurnResult:
        """One Codex turn; in a durable run, a unit (#119): its result is recorded, and on resume
        replayed, the thread it ran on included."""

        request["stop_event"] = getattr(notes, "stopped", None)

        async def resume() -> CodexTurnResult:
            continued, notes.kept = await asyncio.to_thread(
                self._continued_request, run, request, notes.earlier
            )
            # The thread may hold the turn's result already; otherwise the turn is sent.
            if not isinstance(continued, CodexTurnResult):
                continued = await send(**continued)
            return _after_a_cut_attempt(continued, notes)

        return await _durability._harness_turn(
            self.shortname,
            self._turn_subject(run, request),
            notes,
            lambda: send(**request),
            unrecorded="code mode" if run.codemode_bridge is not None else None,
            resume=resume,
            call=lambda name, arguments, _: request["tools"][name](**arguments),
            keeps=True,
        )

    def _turn_sync(
        self,
        run: _CodexRun,
        notes: Any,
        send: Callable[..., CodexTurnResult],
        **request: Any,
    ) -> CodexTurnResult:
        """The synchronous counterpart of :meth:`_turn`."""

        def resume() -> CodexTurnResult:
            continued, notes.kept = self._continued_request(run, request, notes.earlier)
            if not isinstance(continued, CodexTurnResult):
                continued = send(**continued)
            return _after_a_cut_attempt(continued, notes)

        def call(name: str, arguments: dict[str, Any], _: str | None) -> Any:
            from kedi.agent_adapter.execution import run_sync

            value = request["tools"][name](**arguments)
            return run_sync(value) if inspect.isawaitable(value) else value

        with run_stop(getattr(notes, "stopped", None)) as request["stop_event"]:
            return _durability._harness_turn_sync(
                self.shortname,
                self._turn_subject(run, request),
                notes,
                lambda: send(**request),
                unrecorded="code mode" if run.codemode_bridge is not None else None,
                resume=resume,
                call=call,
                keeps=True,
            )

    def _continued_request(
        self,
        run: _CodexRun,
        request: Mapping[str, Any],
        earlier: Sequence[_durability._EarlierCall],
    ) -> tuple[CodexTurnResult | dict[str, Any], bool]:
        """A durable run resumes a turn an earlier attempt started and never finished (#119).
        On a conversation's thread, what that attempt left there decides how: nothing, so the
        turn is sent as written; an unfinished turn, so Codex is asked to continue it, keeping the
        steps it finished; a finished turn whose result was never recorded, so that is the
        result, or is sent back when it does not validate. A turn on a new thread or a fork is
        sent as written: the attempt's thread is unknown. With the request or result, whether the
        thread keeps what the attempt did."""
        thread_id = request.get("thread_id")
        conversation = self._conversation_var.get()
        after = None if conversation is None else conversation.resume_state.get("codex_turn_id")
        if thread_id is None or after is None:
            return dict(request), False
        turns = self._client.thread_turns(thread_id)
        ids = [turn.get("id") for turn in turns]
        if after not in ids:
            raise CodexAppServerProtocolError(
                f"Codex thread {thread_id} no longer holds the last turn this run recorded "
                f"({after}); the run cannot tell how its interrupted turn ended."
            )
        newer = turns[: ids.index(after)]
        if not newer:
            return dict(request), False
        latest = newer[0]
        if latest.get("status") == "completed":
            finished = _finished_turn(latest, thread_id)
            asks_again = self._output_retries > 0 and run.read is not None
            message = run.invalid(finished.text) if asks_again else None
            if message is None:
                return finished, True
        else:
            message = _continue_message(earlier)
        turn_params = {**request["turn_params"], "input": [{"type": "text", "text": message}]}
        return {**request, "turn_params": turn_params}, True

    def _turn_subject(self, run: _CodexRun, request: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "thread": request.get("thread_id") is not None,
            "thread_params": run.thread_params,
            "turn_params": run.turn_params,
            "tools": sorted(tool.name for tool in self.scoped_tools),
        }

    def _follow_up(self, run: _CodexRun) -> Callable[[str], str | None] | None:
        """What a turn that ended is followed by: missing submitted fields, then tools the call
        requires (`@` captures), then an answer that does not validate."""

        corrections = turn_corrections(
            run.submissions,
            retries=self._output_retries,
            tools=self.scoped_tools,
            invalid=None if run.read is None else run.invalid,
        )
        return None if corrections is None else corrections.next

    @contextmanager
    def _turn_with_media(self, run: _CodexRun) -> Generator[_CodexRun, None, None]:
        """The run with its prompt's attachments as turn input.

        The first native run in the request takes them; nested runs get none. Image files
        live in a directory that lasts for the turn.
        """

        (prompt_input,) = run.turn_params["input"]
        with codex_turn_input(
            prompt_input["text"],
            take_prompt_media(),
            model=run.thread_params.get("model"),
            media_limit=media_limit_bytes(self.active_profile.settings),
        ) as turn_input:
            yield replace(run, turn_params={**run.turn_params, "input": turn_input})

    def _run_sync(
        self,
        run: _CodexRun,
        *,
        emit_final: bool,
    ) -> CodexTurnResult:
        with (
            self._turn_with_media(run) as run,
            delegation_scope(self._subagent_failure_policy),
            agent_event_run(self.shortname) as resolver,
        ):
            conversation = self._conversation_var.get()
            tool_context = copy_context()
            approval_context = copy_context()
            notes = _durability._turn_notes_in(tool_context, approval_context)
            follow_up = self._follow_up(run)
            if conversation is None:
                result = self._turn_sync(
                    run,
                    notes,
                    self._client.run_stateless_turn_sync,
                    thread_params=run.thread_params,
                    turn_params=run.turn_params,
                    tools=run.tools,
                    tool_context=tool_context,
                    turn_timeout=run.timeout,
                    approval_handler=run.native_approval_handler,
                    approval_context=approval_context,
                    event_resolver=resolver,
                    follow_up=follow_up,
                    finish_when=run.finishes,
                    raise_fatal=run.raise_fatal,
                )
            else:
                result = self._turn_sync(
                    run,
                    notes,
                    self._client.run_conversation_turn_sync,
                    thread_id=run.thread.id,
                    fork=run.thread.fork,
                    thread_params=run.thread_params,
                    turn_params=run.turn_params,
                    tools=run.tools,
                    tool_context=tool_context,
                    turn_timeout=run.timeout,
                    approval_handler=run.native_approval_handler,
                    approval_context=approval_context,
                    event_resolver=resolver,
                    follow_up=follow_up,
                    finish_when=run.finishes,
                    raise_fatal=run.raise_fatal,
                    keep_unfinished=notes is not None,
                )
                self._commit_conversation_turn(conversation, run, result)
            if invocation_observer() is not None:
                report_invocation(_codex_invocation_usage(result))
            if resolver is not None:
                resolver.complete_run(final_text=result.text if emit_final else None)
            return result

    def _prepare_run(
        self,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None,
        output_type: type[OutputDataT] | None,
        kwargs: Mapping[str, Any],
    ) -> _CodexRun:
        resolved_output_type: type[Any] | None = output_type
        if output_schema:
            resolved_output_type = self.type_builder(output_schema)
        if resolved_output_type is None:
            raise ValueError("Output spec must be provided.")
        return self._prepare_turn(
            template,
            kwargs,
            output_schema=_output_json_schema(resolved_output_type),
            read=partial(_structured_answer, resolved_output_type),
        )

    def _prepare_invoke(
        self,
        prompt: str,
        kwargs: Mapping[str, Any],
        submissions: SubmittedFields | None = None,
    ) -> _CodexRun:
        return self._prepare_turn(prompt, kwargs, output_schema=None, submissions=submissions)

    def _prepare_turn(
        self,
        prompt: str,
        kwargs: Mapping[str, Any],
        *,
        output_schema: dict[str, Any] | None,
        read: Callable[[str], Any] | None = None,
        submissions: SubmittedFields | None = None,
    ) -> _CodexRun:
        profile = self.active_profile
        if profile.mcp_servers:
            raise NotImplementedError(
                "CodexAdapter does not yet support Kedi MCP server declarations."
            )

        run_kwargs = dict(kwargs)
        instructions = run_kwargs.pop("instructions", None)
        if instructions is not None and not isinstance(instructions, str):
            raise TypeError("Codex instructions must be a string.")
        settings = {
            **self._settings,
            **codex_agent_settings(profile.settings),
            **self._validated_settings(run_kwargs),
        }
        model = profile.model or self._model
        codemode_settings = self._codemode_settings()
        policies = self._approval_policies(profile.approval)
        codemode_bridge = None
        fatal_errors: list[Exception] = []
        if submissions is not None and codemode_settings is None:
            raise ValueError("submit_outputs requires CodeMode to be enabled")
        if codemode_settings is not None:
            codemode_bridge = CodeModeToolSpecBridge(
                self.scoped_tools,
                limits=CodeModeLimits(**codemode_settings.limit_values()),
                policies=approval_policies(
                    profile.approval,
                    self._approval_ceiling_var.get(),
                ),
                adapter_shortname=self.shortname,
                preload_tools=codemode_settings.preload_tools,
                submissions=submissions,
                snapshots=run_sandbox_snapshots(codemode_settings),
                on_fatal_error=fatal_errors.append,
            )
            projected_tools = codemode_bridge.control_tools
        else:
            projected_tools = tuple(
                with_approval_policies(tool, policies, adapter_shortname=self.shortname)
                for tool in self.scoped_tools
            )
        # A thread keeps its developer instructions: in a conversation, how to submit comes
        # with the request (#462).
        submits_in_prompt = submissions is not None and self._conversation_var.get() is not None
        if submits_in_prompt:
            prompt = f"{SUBMIT_INSTRUCTIONS}\n\n{prompt}"
        system = append_codemode_instructions(
            profile.call_instructions(instructions),
            enabled=codemode_settings is not None,
            preloaded_tools=(
                codemode_bridge.preloaded_tools if codemode_bridge is not None else ()
            ),
            submit_outputs=submissions is not None and not submits_in_prompt,
            snapshots=codemode_settings is not None and codemode_settings.snapshots,
        )
        dispatcher = current_hook_dispatcher()
        if dispatcher is not None and any(
            dispatcher.handlers_for(event)
            for event in ("pre_tool_use", "post_tool_use", "post_tool_use_failure")
        ):
            projected_tools = tuple(
                with_hook_lifecycle(tool, adapter_shortname=self.shortname)
                for tool in projected_tools
            )
        # In a durable run each call a turn makes is the hook's (#119).
        tools = {
            tool.name: _keeping_fatal(_durability._turn_tool(tool).fn, fatal_errors, tool=tool)
            for tool in projected_tools
        }
        dynamic_tools = [_dynamic_tool_spec(tool) for tool in projected_tools]

        thread_params: dict[str, Any] = {
            "ephemeral": self._conversation_var.get() is None,
            "approvalPolicy": (
                "untrusted"
                if profile.approval is not None or self._approval_ceiling_var.get()
                # Leave the App Server in approval-requesting mode by default so
                # the Kedi bridge can enforce the same default-safe policy for
                # Codex builtin and MCP tools as it does for Kedi ToolSpecs.
                # An explicit Codex setting remains an intentional opt-out.
                else settings.get("approval_policy", "untrusted")
            ),
            "sandbox": _codex_sandbox_value(settings.get("sandbox", CODEX_DEFAULT_SANDBOX)),
            "cwd": str(settings.get("cwd", os.getcwd())),
            "serviceName": "kedi",
        }
        if model is not None:
            thread_params["model"] = model
        if system is not None:
            thread_params["developerInstructions"] = system
        if dynamic_tools:
            thread_params["dynamicTools"] = dynamic_tools
        _copy_setting(settings, "model_provider", thread_params, "modelProvider")
        _copy_setting(settings, "personality", thread_params, "personality")
        _copy_setting(settings, "service_tier", thread_params, "serviceTier")
        _copy_setting(settings, "config", thread_params, "config")
        if profile.history is True and profile.compaction is not None:
            thread_params = codex_thread_params_with_native_compaction(
                thread_params,
                settings=profile.compaction,
            )

        turn_params: dict[str, Any] = {}
        if output_schema is not None:
            turn_params["outputSchema"] = output_schema
        if profile.effort is not None:
            turn_params["effort"] = pydantic_effort_value(profile.effort)
        _copy_setting(settings, "summary", turn_params, "summary")
        thread = self._thread_for_run(thread_params, turn_params)
        if thread.fork:
            # A fork takes every setting of a thread but this one.
            _copy_setting(settings, "personality", turn_params, "personality")
        conversation = self._conversation_var.get()
        if conversation is not None and thread.id is not None:
            prompt = prompt_in_session(conversation.resume_state, prompt, system)
        turn_params["input"] = [{"type": "text", "text": prompt}]
        timeout = settings.get("timeout", self._turn_timeout)
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("Codex timeout must be a positive number.")
        return _CodexRun(
            thread_params=thread_params,
            turn_params=turn_params,
            tools=tools,
            native_approval_handler=_keeping_fatal(
                _codex_native_approval_handler(policies), fatal_errors
            ),
            timeout=float(timeout),
            thread=thread,
            read=read,
            codemode_bridge=codemode_bridge,
            submissions=submissions,
            fatal_errors=fatal_errors,
        )

    def _thread_for_run(
        self, thread_params: Mapping[str, Any], turn_params: Mapping[str, Any]
    ) -> _CodexThread:
        tools = _codex_digest(thread_params.get("dynamicTools"))
        not_settings = {"ephemeral", "dynamicTools", "developerInstructions"}
        settings = _codex_digest(
            (
                {name: value for name, value in thread_params.items() if name not in not_settings},
                # A turn's own settings stay for the turns after it. One that no longer gives them
                # goes to a fork, which has them as they were.
                sorted(turn_params.keys() & {"effort", "summary"}),
            )
        )
        conversation = self._conversation_var.get()
        state = {} if conversation is None else conversation.resume_state
        thread_id = state.get("codex_thread_id")
        if thread_id is not None and state.get("codex_thread_tools") != tools:
            warn_session_starts_anew(
                "Codex fixes the tools of a thread when it starts, and the program's tools changed."
            )
            thread_id = None
        return _CodexThread(
            tools=tools,
            settings=settings,
            id=thread_id,
            fork=thread_id is not None and state.get("codex_thread_settings") != settings,
        )

    def _commit_conversation_turn(
        self,
        conversation: AdapterConversationContext | SubagentConversationContext,
        run: _CodexRun,
        result: CodexTurnResult,
    ) -> None:
        if not result.thread_id:
            raise CodexAppServerProtocolError(
                "Codex conversation turn completed without a thread ID."
            )
        conversation.result_state.update(
            {
                "codex_thread_id": result.thread_id,
                "codex_turn_id": result.turn.get("id"),
                "codex_thread_tools": run.thread.tools,
                "codex_thread_settings": run.thread.settings,
                SESSION_INSTRUCTIONS: session_instructions(
                    run.thread_params.get("developerInstructions"), compacted=result.compacted
                ),
            }
        )
        if not isinstance(conversation, AdapterConversationContext):
            return
        if run.thread.fork and isinstance(conversation.cleanup, _CodexThreadCleanup):
            conversation.cleanup.threads.append(result.thread_id)
        elif run.thread.id != result.thread_id:
            conversation.cache_prefix_changed = bool(conversation.resume_state)
            conversation.cleanup = _CodexThreadCleanup(self._client, [result.thread_id])
        if result.compacted:
            conversation.cache_prefix_changed = True
        conversation.mark_completed()

    def _approval_policies(
        self,
        local_policy: ApprovalPolicy | None,
    ) -> tuple[ApprovalPolicy | None, ...]:
        policies = self._approval_ceiling_var.get()
        if local_policy is not None or not policies:
            return (*policies, local_policy)
        return policies

    def _codemode_settings(self) -> CodeModeSettings | None:
        settings = normalize_codemode_settings(
            self.active_profile.codemode or getattr(self, "codemode", None)
        )
        if settings is None or not settings.enabled:
            return None
        return settings

    @staticmethod
    def _validated_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
        unknown = set(settings).difference(CODEX_AGENT_SETTING_KEYS)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise TypeError(f"Unsupported Codex setting(s): {names}")
        return dict(settings)


def _dynamic_tool_spec(tool: ToolSpec) -> dict[str, Any]:
    input_schema = tool_parameters_schema(tool)
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description or tool.name,
        "inputSchema": _codex_json_schema(input_schema),
    }


def _output_json_schema(output_type: Any) -> dict[str, Any]:
    schema = TypeAdapter(output_type).json_schema()
    if schema.get("type") != "object":
        schema = {
            "type": "object",
            "properties": {"response": schema},
            "required": ["response"],
            "additionalProperties": False,
        }
    return _codex_json_schema(schema)


def _json_answer(answer: str) -> Any:
    try:
        return json.loads(answer)
    except json.JSONDecodeError as exc:
        raise CodexAppServerProtocolError(
            f"Codex returned invalid structured output: {answer}"
        ) from exc


def _structured_answer(output_type: Any, answer: str) -> Any:
    value = _json_answer(answer)
    adapter = TypeAdapter(output_type)
    if adapter.json_schema().get("type") != "object":
        if not isinstance(value, Mapping) or "response" not in value:
            raise CodexAppServerProtocolError(
                "Codex scalar structured output must contain a 'response' field."
            )
        value = value["response"]
    from kedi.agent_adapter.request.media import media_validation_context

    # A media field names one of the request's attachments.
    return validate_answer(adapter, value, context=media_validation_context())


def _json_object(answer: str) -> Mapping[str, Any]:
    value = _json_answer(answer)
    if not isinstance(value, Mapping):
        raise CodexAppServerProtocolError("Codex subagent structured output must be an object.")
    return value


def _keeping_fatal(
    fn: Callable[..., Any], errors: list[Exception], *, tool: ToolSpec | None = None
) -> Callable[..., Any]:
    """``fn``, whose error is kept in ``errors`` when it ends the run."""

    @contextmanager
    def keeps() -> Generator[None, None, None]:
        try:
            yield
        except RUN_ENDING_ERRORS as error:
            if tool is None or ends_run(tool, error):
                errors.append(error)
            raise

    async def resolve(result: Awaitable[Any]) -> Any:
        with keeps():
            return await result

    def call(*args: Any, **kwargs: Any) -> Any:
        with keeps():
            result = fn(*args, **kwargs)
        return resolve(result) if inspect.isawaitable(result) else result

    return call


def _codex_native_approval_handler(
    policies: Sequence[ApprovalPolicy | None],
) -> ServerApprovalHandler:
    async def decide(method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        decision = ApprovalDecision.allow()
        for policy in policies:
            request = _codex_native_approval_request(method, params)
            decision = await resolve_tool_approval_async(policy, request)
            if decision.decision != "allow":
                break
        return _codex_native_approval_response(method, params, decision)

    return decide


def _codex_invocation_usage(result: CodexTurnResult) -> InvocationUsage:
    usage = result.turn.get("usage")
    if not isinstance(usage, Mapping):
        return InvocationUsage.unmeasured(tool_calls=_usage_int(result.turn, "toolCalls"))
    values = usage
    input_tokens = _usage_int(values, "input_tokens", "inputTokens")
    output_tokens = _usage_int(values, "output_tokens", "outputTokens")
    total_tokens = _usage_int(values, "total_tokens", "totalTokens")
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens
    return InvocationUsage(
        requests=_usage_int(values, "requests") or 1,
        tool_calls=_usage_int(result.turn, "toolCalls"),
        input_tokens=input_tokens,
        cache_read_tokens=_usage_int(values, "cachedInputTokens", "cache_read_tokens"),
        cache_write_tokens=_usage_int(values, "cacheWriteInputTokens", "cache_write_tokens"),
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def _usage_int(values: Mapping[str, Any], *names: str) -> int:
    for name in names:
        value = values.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def _codex_native_approval_request(
    method: str,
    params: Mapping[str, Any],
) -> ApprovalRequest:
    tool_name, risk, description = _codex_native_approval_details(method, params)
    return ApprovalRequest.create(
        tool_name=tool_name,
        arguments=params,
        risk=risk,
        adapter_shortname="codex",
        description=description,
        metadata={"source": "codex-app-server", "method": method},
    )


def _codex_native_approval_details(
    method: str,
    params: Mapping[str, Any],
) -> tuple[str, ToolRisk, str]:
    if method == "item/commandExecution/requestApproval":
        return (
            "codex.command_execution",
            _codex_command_risk(params),
            "Codex requested approval to execute a shell command.",
        )
    if method == "item/fileChange/requestApproval":
        risk: ToolRisk = "sensitive" if arguments_target_secret_file(params) else "mutating"
        return (
            "codex.file_change",
            risk,
            "Codex requested approval to change files.",
        )
    if method == "item/permissions/requestApproval":
        return (
            "codex.permissions",
            "sensitive",
            "Codex requested additional filesystem or network permissions.",
        )
    raise ValueError(f"Unsupported Codex native approval method: {method}")


def _codex_command_risk(params: Mapping[str, Any]) -> ToolRisk:
    if arguments_target_secret_file(params):
        return "sensitive"
    if any(
        params.get(name) is not None
        for name in (
            "additionalPermissions",
            "networkApprovalContext",
            "proposedExecpolicyAmendment",
            "proposedNetworkPolicyAmendments",
        )
    ):
        return "sensitive"
    actions = params.get("commandActions")
    if (
        isinstance(actions, list)
        and actions
        and all(_is_read_only_command_action(action) for action in actions)
    ):
        return "read_only"
    return "mutating"


def _is_read_only_command_action(action: object) -> bool:
    if not isinstance(action, Mapping):
        return False
    return cast(Mapping[str, Any], action).get("type") in {
        "read",
        "listFiles",
        "search",
    }


def _codex_native_approval_response(
    method: str,
    params: Mapping[str, Any],
    decision: ApprovalDecision,
) -> dict[str, Any]:
    if decision.decision != "allow":
        # App Server approval requests cannot carry Kedi's edited arguments. Declining is the
        # only safe behavior for an edit decision as well as an explicit denial.
        if method == "item/permissions/requestApproval":
            return {"permissions": {}, "scope": "turn"}
        return {"decision": "decline"}
    if method == "item/permissions/requestApproval":
        permissions = params.get("permissions")
        if not isinstance(permissions, Mapping):
            return {"permissions": {}, "scope": "turn"}
        return {"permissions": dict(permissions), "scope": "turn"}
    return {"decision": "accept"}


def _copy_setting(
    settings: Mapping[str, Any],
    source: str,
    target: dict[str, Any],
    destination: str,
) -> None:
    if source in settings:
        target[destination] = settings[source]


def _codex_digest(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    )
    return sha256(encoded.encode()).hexdigest()


_CONTINUE = (
    "Your previous attempt at this request was interrupted before it finished. Continue from "
    "where you left off, without repeating steps that already finished, and give your final "
    "answer."
)

_EARLIER = (
    "These tool calls of that attempt are on record, in order. You may not have seen what they "
    "returned."
)
_EARLIER_LENGTH = 100_000
"""How much of what they returned the message repeats, in characters."""


def _continue_message(earlier: Sequence[_durability._EarlierCall]) -> str:
    """What Codex is asked when it goes on with a turn. Of calls it made from one script, its
    model reads nothing when the script is cut, also not of those that finished: it then gave up,
    or made them again (seen live). So the message says what they returned."""
    room, said = _EARLIER_LENGTH, []
    for call in reversed(earlier):  # the last ones are those it most likely did not read
        if call.outcome == "cut":
            said.append(f"{call.call} was interrupted. Make it again if you still need it.")
            continue
        how = "finished. What it returned" if call.outcome == "returned" else "failed. Its error"
        if call.said is None or len(call.said) > room:
            said.append(f"{call.call} {how} cannot be repeated here.")
        else:
            room -= len(call.said)
            said.append(f"{call.call} {how}:\n{call.said}")
    listed = [f"{number}. {line}" for number, line in enumerate(reversed(said), 1)]
    return "\n\n".join([_CONTINUE, *([_EARLIER, *listed] if listed else [])])


def _finished_turn(turn: Mapping[str, Any], thread_id: str) -> CodexTurnResult:
    """A turn Codex finished but the run never recorded, as the turn's result."""
    messages = [
        item
        for item in turn.get("items") or ()
        if isinstance(item, Mapping) and item.get("type") == "agentMessage"
    ]
    if not messages or not isinstance(messages[-1].get("text"), str):
        raise CodexAppServerProtocolError(
            f"Codex finished turn {turn.get('id')} of thread {thread_id}, but the run never "
            "recorded it and the thread does not hold its answer."
        )
    return CodexTurnResult(text=messages[-1]["text"], turn=dict(turn), thread_id=thread_id)


def _after_a_cut_attempt(result: CodexTurnResult, notes: Any) -> CodexTurnResult:
    """The result of a turn that went on with an earlier attempt: whether that one compacted the
    thread is not known, so the next turn is told its instructions again."""
    return replace(result, compacted=result.compacted or notes.kept)


@dataclass(frozen=True)
class _CodexThreadCleanup:
    """Delete a conversation's threads: its first one, then each fork of the one before it."""

    client: CodexAppServerClient
    threads: list[str]

    def __call__(self) -> None:
        # Codex keeps a thread while a fork of it exists.
        for thread_id in reversed(self.threads):
            self.client.delete_thread(thread_id)


def _codex_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(schema))

    def visit(node: Any, path: tuple[str, ...] = ()) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
            schema_format = node.get("format")
            if (
                node.get("type") == "string"
                and isinstance(schema_format, str)
                and schema_format not in CODEX_SUPPORTED_STRING_FORMATS
            ):
                location = ".".join(path) or "<root>"
                raise TypeError(
                    f"Codex does not support JSON Schema format {schema_format!r} "
                    f"at {location}. Choose a different Kedi type for this output "
                    'or tool field. Use Annotated[str, "field description"] when '
                    "a string with semantic guidance is sufficient."
                )
            for key, child in node.items():
                visit(child, (*path, str(key)))
        elif isinstance(node, list):
            for index, child in enumerate(node):
                visit(child, (*path, str(index)))

    visit(value)
    return value


def _codex_sandbox_value(value: Any) -> str:
    aliases = {
        "readOnly": "read-only",
        "read_only": "read-only",
        "read-only": "read-only",
        "workspaceWrite": "workspace-write",
        "workspace_write": "workspace-write",
        "workspace-write": "workspace-write",
        "dangerFullAccess": "danger-full-access",
        "danger_full_access": "danger-full-access",
        "danger-full-access": "danger-full-access",
    }
    if isinstance(value, str) and value in aliases:
        return aliases[value]
    raise ValueError(
        "Codex sandbox must be one of read-only, workspace-write, or danger-full-access."
    )
