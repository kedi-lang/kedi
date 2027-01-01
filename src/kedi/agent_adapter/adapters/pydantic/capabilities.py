from __future__ import annotations

from dataclasses import replace
from typing import (
    TYPE_CHECKING,
    Any,
)

from jsonschema.validators import validator_for
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    OutputContext,
    ValidatedToolArgs,
    WrapRunHandler,
    WrapToolExecuteHandler,
)
from pydantic_ai.exceptions import (
    ApprovalRequired,
    ModelRetry,
)
from pydantic_ai.messages import (
    FinalResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import (
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolDefinition,
)

from kedi.agent_adapter.adapters.pydantic.approval_gate import names_another_tool
from kedi.agent_adapter.adapters.pydantic.media import tool_result_content
from kedi.agent_adapter.adapters.pydantic.tools import (
    KEDI_APPROVAL_METADATA_KEY,
    _approval_request_payload,
)
from kedi.agent_adapter.events import AgentMessageResolver
from kedi.agent_adapter.output_schema import OutputCorrection
from kedi.agent_adapter.subagents import SubagentOutputState, accept_subagent_output
from kedi.agent_adapter.telemetry import (
    native_agent_span_scope,
    native_tool_span_scope,
    reclassify_native_agent_span,
)
from kedi.agent_adapter.tools.execution import (
    admit_current_artifact_result,
    approval_request_for_tool,
)
from kedi.agent_adapter.tools.media import codemode_media, tool_media
from kedi.agent_adapter.tools.scope import (
    current_artifact_admission,
    results_go_to_code,
    validate_required_tool_calls,
)
from kedi.agent_adapter.tools.specs import tool_has_artifact_boundary
from kedi.artifacts.policy import warn_unmatched_tool_exclusions

from .tools import _validate_required_tool_calls

if TYPE_CHECKING:
    from pydantic_ai.agent import AgentRunResult

    from kedi.agent_adapter.adapters.pydantic.adapter import PydanticAdapter
    from kedi.agent_adapter.codemode.submissions import SubmittedFields
    from kedi.realtime.streams import DeltaSink, FieldSink


class _SubagentOutputValidation(AbstractCapability[Any]):
    """Enforce the full child schema inside the native output retry loop."""

    def __init__(
        self, schema: dict[str, Any], output_state: SubagentOutputState | None = None
    ) -> None:
        self.validator = validator_for(schema)(schema)
        self.output_state = output_state

    async def after_output_validate(
        self,
        ctx: RunContext[Any],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        try:
            return accept_subagent_output(output, self.validator, self.output_state)
        except OutputCorrection as exc:
            raise ModelRetry(str(exc)) from exc


class _SubmittedOutputValidation(AbstractCapability[Any]):
    """End a submit-mode turn only when code filled every required output field.

    The model's final text is not the result, and may be empty. A turn that ends with fields
    missing gets a correction, within the run's output retry limit.
    """

    def __init__(self, submissions: SubmittedFields) -> None:
        self.submissions = submissions

    # Process hooks, unlike validate hooks, run for text and for an empty (``None``) reply.
    async def after_output_process(
        self,
        ctx: RunContext[Any],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        # Past the retry limit the turn ends, and Kedi fails the request with "missing outputs".
        if self.submissions.missing() and ctx.retry < ctx.max_retries:
            raise ModelRetry(self.submissions.missing_message())
        return output


class _OutputGuardCorrection(AbstractCapability[Any]):
    """Give the model an output guard's rejection as a correction, within the output retries.

    The request's final check rejects an output the corrections did not fix; it reuses these
    verdicts, so one output is judged once.
    """

    def __init__(self, judges: tuple[Any, ...], submissions: SubmittedFields | None) -> None:
        self.judges = judges
        self.submissions = submissions

    async def after_output_process(
        self,
        ctx: RunContext[Any],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        if ctx.partial_output:
            return output
        if self.submissions is not None and self.submissions.missing():
            # The submissions' own correction comes first.
            return output
        from kedi.agent_profile.guards import output_guard_correction_async

        subject = output if self.submissions is None else self.submissions.values()
        correction = await output_guard_correction_async(self.judges, subject)
        if correction is not None and ctx.retry < ctx.max_retries:
            raise ModelRetry(correction)
        return output


class _KediTelemetryCapability(AbstractCapability[Any]):
    """Reclassify Pydantic AI's native run span with Kedi semantics."""

    async def wrap_run(
        self,
        ctx: RunContext[Any],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        del ctx
        with native_agent_span_scope(True):
            reclassify_native_agent_span()
            return await handler()

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        del ctx
        with native_tool_span_scope(call.tool_name):
            return await handler(args)


class _KediToolResultCapability(AbstractCapability[Any]):
    """Lower tool media and admit native and MCP results before Pydantic commits tool history."""

    def __init__(
        self, adapter: PydanticAdapter[Any, Any], deferred_tool_names: frozenset[str] = frozenset()
    ) -> None:
        self.adapter = adapter
        # Pydantic AI offers a deferred capability's tools to the run's hooks only once it is
        # loaded, so the names Kedi registered for one are known from the start.
        self._deferred_tool_names = deferred_tool_names
        self._tool_names: set[str] = set(deferred_tool_names)

    async def for_run(self, ctx: RunContext[Any]) -> _KediToolResultCapability:
        return type(self)(self.adapter, self._deferred_tool_names)

    async def prepare_tools(
        self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        admission = current_artifact_admission()
        if admission is not None and admission[1].enabled and admission[1].exclude_tools:
            self._tool_names.update(tool.name for tool in tool_defs)
        return tool_defs

    async def after_run(
        self, ctx: RunContext[Any], *, result: AgentRunResult[Any]
    ) -> AgentRunResult[Any]:
        admission = current_artifact_admission()
        if admission is not None:
            _manager, policy = admission
            warn_unmatched_tool_exclusions(
                policy,
                self._tool_names,
                incomplete=bool(set(ctx.capabilities) - ctx.active_capability_ids),
            )
        return result

    async def after_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        del args
        if results_go_to_code() or names_another_tool(ctx, call):
            # A nested CodeMode call: the code receives placeholders at its boundary. A call that
            # only named another tool: that one's result was admitted.
            return result
        lowered = lower_tool_media(
            result,
            ctx=ctx,
            call=call,
            tool_def=tool_def,
            media_limit=self.adapter.active_media_limit,
        )
        if lowered is not None:
            # Media reach the model as media, never as a stored artifact reference.
            return lowered
        if (tool_def.metadata or {}).get("kedi_codemode_control") is True:
            return result
        payload = result.return_value if isinstance(result, ToolReturn) else result
        tool = self.adapter._tool_spec_for_call(call.tool_name)
        if tool.artifact_result == "never" or tool_has_artifact_boundary(tool):
            return result
        admitted = await admit_current_artifact_result(
            payload,
            tool_name=call.tool_name,
            call_id=call.tool_call_id,
        )
        if isinstance(result, ToolReturn):
            return replace(result, return_value=admitted, content=None)
        return admitted


def lower_tool_media(
    result: Any,
    *,
    ctx: RunContext[Any],
    call: ToolCallPart,
    tool_def: ToolDefinition,
    media_limit: int | None,
) -> Any | None:
    """``result`` with its media as native content, or ``None`` when it holds none.

    A CodeMode result holds placeholders only; the media they name are attached to it.
    """

    payload = result.return_value if isinstance(result, ToolReturn) else result
    if (tool_def.metadata or {}).get("kedi_codemode_control") is True:
        media = codemode_media(payload)
    else:
        media = tool_media(payload, tool_name=call.tool_name)
    if media is None:
        return None
    content = tool_result_content(media, model=ctx.model, media_limit=media_limit)
    return replace(result, return_value=content) if isinstance(result, ToolReturn) else content


class _KediEmptyToolResultCapability(AbstractCapability[Any]):
    """Send an empty list tool result as `[]`: Pydantic AI reads a list as content parts and would
    send no text at all, which reads as a failed call. Only the outgoing request changes."""

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        del ctx
        request_context.messages = [
            _with_empty_results_as_text(message) for message in request_context.messages
        ]
        return request_context


def _with_empty_results_as_text(message: ModelMessage) -> ModelMessage:
    if not isinstance(message, ModelRequest) or not any(
        _is_empty_list_result(part) for part in message.parts
    ):
        return message
    parts = [
        replace(part, content="[]") if _is_empty_list_result(part) else part
        for part in message.parts
    ]
    return replace(message, parts=parts)


def _is_empty_list_result(part: Any) -> bool:
    return isinstance(part, ToolReturnPart) and part.content == []


class _KediRequiredToolCapability(AbstractCapability[Any]):
    """Reject output until every required Kedi tool has completed: a correction within the
    run's output retries, then Kedi's error naming the missing tool."""

    async def after_output_process(
        self,
        ctx: RunContext[Any],
        *,
        output_context: Any,
        output: Any,
    ) -> Any:
        del output_context
        if ctx.retry < ctx.max_retries:
            return _validate_required_tool_calls(output)
        validate_required_tool_calls()
        return output


class _KediAgentEventCapability(AbstractCapability[Any]):
    """Observe completed Pydantic messages without consuming its event stream."""

    def __init__(self, resolver: AgentMessageResolver) -> None:
        self.resolver = resolver
        self._message_index = 0

    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: Any,
        response: ModelResponse,
    ) -> ModelResponse:
        del ctx, request_context
        text = "".join(part.content for part in response.parts if isinstance(part, TextPart))
        if text:
            self._message_index += 1
            self.resolver.complete_message(
                f"{self.resolver.run_id}:pydantic:{self._message_index}",
                text,
            )
        if any(isinstance(part, ToolCallPart) for part in response.parts):
            self.resolver.mark_tool_boundary()
        return response


class _KediTextDeltaCapability(AbstractCapability[Any]):
    """Publish a ``Stream[str]`` call's raw visible text as the model streams it.

    Overriding ``on_event`` puts the run in Pydantic AI's streaming mode, so this capability is
    added only for a run a ``Stream[str]`` call owns. Thinking and tool-argument deltas are not
    text parts and never reach the stream.
    """

    def __init__(self, resolver: AgentMessageResolver, sink: DeltaSink) -> None:
        self.resolver = resolver
        self.sink = sink

    async def on_event(self, ctx: RunContext[Any], *, event: Any) -> None:
        del ctx
        if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
            self.sink.publish(self.resolver.run_id, event.part.content)
        elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
            self.sink.publish(self.resolver.run_id, event.delta.content_delta)


class _KediOutputFieldCapability(AbstractCapability[Any]):
    """Publish a ``Stream[Report]`` call's output fields as the model writes its output call.

    Overriding ``on_event`` puts the run in Pydantic AI's streaming mode, so this capability is
    added only for a run a ``Stream[Report]`` call owns. The output call is the tool call that
    ``FinalResultEvent`` names: its arguments so far are read when it is named, then each delta.
    A model that writes its output as text (native or prompted output) publishes its fields
    when the call ends.
    """

    def __init__(self, resolver: AgentMessageResolver, sink: FieldSink) -> None:
        self.resolver = resolver
        self.sink = sink
        # Each tool call part of the response, by index: its call id and its arguments so far.
        self._calls: dict[int, tuple[str | None, str]] = {}
        self._output: int | None = None

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        del ctx
        # Each response numbers its parts from zero.
        self._calls.clear()
        self._output = None
        return request_context

    async def on_event(self, ctx: RunContext[Any], *, event: Any) -> None:
        del ctx
        if isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart):
            args = event.part.args
            self._calls[event.index] = (
                event.part.tool_call_id,
                args if isinstance(args, str) else "",
            )
        elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, ToolCallPartDelta):
            delta = event.delta.args_delta
            if not isinstance(delta, str):
                return  # Arguments that arrive as an object settle when the call ends.
            if event.index == self._output:
                self.sink.feed_output(delta)
            elif event.index in self._calls:  # Not a provider's own tool call.
                call_id, args = self._calls[event.index]
                self._calls[event.index] = (call_id, args + delta)
        elif isinstance(event, FinalResultEvent) and event.tool_call_id is not None:
            for index, (call_id, args) in self._calls.items():
                if call_id == event.tool_call_id:
                    self._output = index
                    self.sink.begin_output()
                    self.sink.feed_output(args)


def agent_event_capabilities(resolver: AgentMessageResolver) -> list[AbstractCapability[Any]]:
    """The capabilities that publish one run's agent events, its raw text when a ``Stream[str]``
    call owns the run, and its output fields when a ``Stream[Report]`` call does."""

    from kedi.realtime.streams import fields_delta_sink, text_delta_sink

    capabilities: list[AbstractCapability[Any]] = [_KediAgentEventCapability(resolver)]
    sink = text_delta_sink(resolver.run_id)
    if sink is not None:
        capabilities.append(_KediTextDeltaCapability(resolver, sink))
    fields = fields_delta_sink(resolver.run_id)
    if fields is not None:
        capabilities.append(_KediOutputFieldCapability(resolver, fields))
    return capabilities


class _KediDeferredApprovalCapability(AbstractCapability[Any]):
    """Answer every approval of the run, before a capability of the application can."""

    def __init__(self, adapter: PydanticAdapter[Any, Any]) -> None:
        self.adapter = adapter

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="outermost", wraps=[AbstractCapability])

    async def handle_deferred_tool_calls(
        self, ctx: RunContext[Any], *, requests: DeferredToolRequests
    ) -> DeferredToolResults | None:
        return await self.adapter._handle_deferred_tool_calls(ctx, requests)


class _KediExternalApprovalCapability(AbstractCapability[Any]):
    """Normalize deferred approvals without taking ownership of the decision."""

    def __init__(self, adapter: PydanticAdapter[Any, Any]) -> None:
        self.adapter = adapter

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        try:
            return await handler(args)
        except ApprovalRequired as exc:
            if names_another_tool(ctx, call):
                raise
            tool, _origin = self.adapter._hook_tool_for_call_id(
                call.tool_call_id,
                self.adapter._hook_tool_for_call(call.tool_name, tool_def),
            )
            request = approval_request_for_tool(
                tool,
                self.adapter._hook_arguments_for_call(call.tool_call_id, args),
                self.adapter.shortname,
                reason=self.adapter._tool_reasons_var.get().get(call.tool_call_id),
                tool_reason_enabled=self.adapter.active_tool_reason,
            )
            call.args = dict(request.arguments)
            metadata = dict(exc.metadata or {})
            metadata[KEDI_APPROVAL_METADATA_KEY] = _approval_request_payload(request)
            raise ApprovalRequired(metadata) from exc
