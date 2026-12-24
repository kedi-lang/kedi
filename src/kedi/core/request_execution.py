"""Execute a resolved request within budget, telemetry and tool scopes."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from kedi.agent_adapter.history.provenance import history_source_scope
from kedi.agent_adapter.invocation import count_invocations, observe_invocations
from kedi.agent_adapter.request import SchemaOutput, SubmittedOutput, TypedOutput
from kedi.agent_adapter.request.budget import (
    SupportsContextWindow,
    SupportsHistoryTokenEstimate,
    estimate_attachment_tokens,
)
from kedi.agent_adapter.telemetry import (
    agent_call_span,
    model_call_span,
    record_conversation_assets,
    resolved_adapter_model,
)
from kedi.agent_adapter.tools.scope import (
    artifact_admission_scope,
    required_tool_call_scope,
    validate_required_tool_calls,
)
from kedi.core.expressions import _type_display_name
from kedi.debugging import execution_observed
from kedi.groups import current_group_member
from kedi.telemetry import capture_enabled

if TYPE_CHECKING:
    from kedi.agent_adapter.conversation import AdapterConversationContext
    from kedi.agent_adapter.invocation import InvocationUsage
    from kedi.agent_adapter.request import AgentRunRequest
    from kedi.agent_adapter.request.budget import ModelRequestBudget
    from kedi.agent_adapter.subagents import SubagentConversationContext
    from kedi.agent_adapter.tools.specs import ToolSpec
    from kedi.agent_profile import AgentProfile
    from kedi.artifacts import ArtifactManager
    from kedi.errors import KediTraceFrame


def execute_request(
    request: AgentRunRequest,
    *,
    adapter: Any,
    call: Callable[[AgentRunRequest], Any],
    profile: AgentProfile,
    tools: Sequence[ToolSpec],
    budget: ModelRequestBudget,
    artifacts: ArtifactManager,
    source_frame: KediTraceFrame | None,
    checkpoint_event: Callable[..., None],
    resume_state: Mapping[str, Any] | None = None,
    conversation_scope: AbstractContextManager[Any] | None = None,
    live_conversation: AdapterConversationContext | SubagentConversationContext | None = None,
) -> Any:
    call_kind = request.metadata.call_kind
    configured_model = profile.model
    frame = source_frame
    source_span = None if frame is None else frame.span
    source_path = (
        source_span.source_path
        if source_span is not None
        and source_span.source_path is not None
        and capture_enabled("source_path")
        else None
    )
    source_line = None if source_span is None else source_span.start_line
    source_snippet = (
        frame.source_snippet if frame is not None and capture_enabled("source_snippet") else None
    )
    output_schema = (
        {key: repr(value) for key, value in request.output.schema.items()}
        if isinstance(request.output, SchemaOutput)
        else dict(request.output.schema)
        if isinstance(request.output, SubmittedOutput)
        else {"result": _type_display_name(request.output.output_type)}
        if isinstance(request.output, TypedOutput)
        else None
    )
    output_field_count = 0 if output_schema is None else len(output_schema)
    media = request.prompt.media

    from kedi.run_budget import assert_run_budget_supported

    if execution_observed():
        payload: dict[str, Any] = {
            "prompt": request.prompt.content,
            "instructions": request.instruction_text,
            "model": configured_model,
            "tools": [tool.name for tool in tools],
        }
        if media:
            from dataclasses import asdict

            payload["media"] = [asdict(item.summary) for item in media]
        checkpoint_event("request", safe=False, payload=payload)

    assert_run_budget_supported(
        adapter,
        opaque_tools=bool(profile.mcp_servers)
        or any((tool.metadata or {}).get("source") == "external" for tool in tools),
    )
    record_conversation_assets(
        prompt=request.prompt.content,
        media=media,
        instructions=request.instruction_text,
        profile=profile,
        tools=tools,
        output_schema=output_schema,
        call_kind=call_kind,
        source_path=source_path,
        source_line=source_line,
        source_snippet=source_snippet,
        group_member=current_group_member(),
    )
    with agent_call_span(
        adapter,
        profile_name=profile.name,
        call_kind=call_kind,
        prompt_chars=len(request.prompt.content),
        output_field_count=output_field_count,
        tool_count=len(request.tool_definitions),
        mcp_server_count=len(profile.mcp_servers),
        artifacts_enabled=bool(profile.artifacts and profile.artifacts.enabled),
        configured_model=configured_model,
        prompt_kind=request.prompt.kind,
        media_count=len(media),
        instruction_count=len(request.instructions),
        history_count=(0 if request.conversation is None else request.conversation.history_count),
        cache_epoch=(None if request.conversation is None else request.conversation.cache_epoch),
        turn_sequence=request.metadata.turn_sequence,
        direct=request.metadata.direct,
        native=request.metadata.native,
    ) as agent_telemetry:
        from kedi.agent_profile.settings import context_limit_tokens
        from kedi.agent_profile.telemetry import record_capability_snapshot

        record_capability_snapshot(profile)
        history_estimator = adapter
        context: list[Any] = []
        if request.instruction_text is not None:
            context.append(request.instruction_text)
        context.append(
            [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.json_schema,
                    "returns": tool.return_schema,
                }
                for tool in tools
            ]
        )
        if output_schema is not None:
            context.append(output_schema)
        reservation = budget.reserve(
            request.prompt.content,
            context=tuple(context),
            media_tokens=estimate_attachment_tokens(media),
            context_limit_tokens=(
                context_limit_tokens(profile.settings)
                or (
                    adapter.context_window() if isinstance(adapter, SupportsContextWindow) else None
                )
            ),
            resume_state=resume_state,
            history_tokens=(
                history_estimator.estimate_history_tokens(resume_state)
                if resume_state is not None
                and isinstance(history_estimator, SupportsHistoryTokenEstimate)
                else None
            ),
        )
        try:
            artifact_scope = (
                artifact_admission_scope(
                    manager=artifacts,
                    policy=profile.artifacts,
                )
                if profile.artifacts is not None
                else nullcontext()
            )
            with (
                history_source_scope(request.metadata.run_id, source_span),
                required_tool_call_scope(tools),
                artifact_scope,
                conversation_scope or _no_conversation(adapter),
                model_call_span(
                    adapter,
                    call_kind=call_kind,
                    configured_model=configured_model,
                    direct=request.metadata.direct,
                    native=request.metadata.native,
                ) as model_telemetry,
            ):

                def observe(usage: InvocationUsage) -> None:
                    agent_telemetry.observe(usage)
                    model_telemetry.observe(usage)
                    if execution_observed():
                        checkpoint_event(
                            "usage",
                            safe=False,
                            payload={
                                "requests": usage.requests,
                                "tool_calls": usage.tool_calls,
                                "input_tokens": usage.input_tokens,
                                "cache_read_tokens": usage.cache_read_tokens,
                                "output_tokens": usage.output_tokens,
                            },
                        )

                with observe_invocations(observe), count_invocations(budget, reservation.observe):
                    result = _call_with_live_input(
                        adapter,
                        request,
                        call,
                        profile=profile,
                        conversation_scope=conversation_scope,
                        live_conversation=live_conversation,
                    )
                validate_required_tool_calls()
                model = resolved_adapter_model(adapter, configured_model)
                model_telemetry.complete(result, model=model)
                agent_telemetry.complete(result, model=model)
        except BaseException:
            reservation.finish(raise_on_exceeded=False)
            raise
        reservation.finish()
        return result


def _no_conversation(adapter: Any) -> AbstractContextManager[Any]:
    """The scope of a call that keeps no history. A tool, hook or guard of another run can make the
    call, which then neither reads nor changes that run's conversation."""
    from kedi.agent_adapter.conversation import SupportsConversationState, in_turn
    from kedi.agent_adapter.meta import adapter_supports
    from kedi.agent_adapter.subagents.control import current_live_input

    inside_a_run = in_turn() or current_live_input() is not None
    if (
        inside_a_run
        and isinstance(adapter, SupportsConversationState)
        and adapter_supports(adapter, "stateful_history")
    ):
        return adapter.conversation_scope(None)
    return nullcontext()


def _call_with_live_input(
    adapter: Any,
    request: AgentRunRequest,
    call: Callable[[AgentRunRequest], Any],
    *,
    profile: AgentProfile,
    conversation_scope: AbstractContextManager[Any] | None,
    live_conversation: AdapterConversationContext | SubagentConversationContext | None,
) -> Any:
    from kedi.agent_adapter.conversation import AdapterConversationContext
    from kedi.agent_adapter.subagents.control import LiveInput, live_input_scope

    # A tool of another run can make this request, whose input is not that run's.
    control: LiveInput | None = None
    if profile.subagents and adapter.capabilities.supports("live_subagent_input"):
        control = LiveInput(request.metadata.run_id)
        control.configure(input=True)
    ephemeral: AdapterConversationContext | None = None
    if control is not None and conversation_scope is None:
        ephemeral = AdapterConversationContext(
            session_id=request.metadata.run_id,
            cache_key=request.metadata.run_id,
        )
    try:
        with (
            live_input_scope(control),
            adapter.conversation_scope(ephemeral) if ephemeral is not None else nullcontext(),
        ):
            active_request = request
            while True:
                result = call(active_request)
                if control is None or control.try_finish(0, lambda: None):
                    break
                continuation = live_conversation or ephemeral
                assert continuation is not None
                continuation.resume_state.update(continuation.result_state)
                control.begin_attempt()
                inputs = control.take_pending(revision=0)
                # The continuation replays the first attempt, attachments included.
                active_request = replace(
                    request,
                    prompt=replace(
                        request.prompt,
                        content="\n\n".join(item.render() for item in inputs),
                        media=(),
                    ),
                )
    finally:
        if control is not None:
            control.close()
        if ephemeral is not None and ephemeral.cleanup is not None:
            ephemeral.cleanup()
    return result
