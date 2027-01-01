"""Per-run LangChain lifecycle: exact archival, usage and bounded tool and output correction."""

from __future__ import annotations

import json
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Any, Callable, Generator, Literal, Mapping, Sequence

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, ModelResponse, hook_config
from langchain.agents.structured_output import StructuredOutputValidationError, ToolStrategy
from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Overwrite
from pydantic_ai import UsageLimits
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.usage import RunUsage

from kedi.agent_adapter.adapters.langchain.chat_model import closed_tool, tool_call_settings
from kedi.agent_adapter.adapters.langchain.messages import (
    _langchain_message_text,
    without_response_id,
)
from kedi.agent_adapter.adapters.langchain.request_retry import retain_retry_continuation_reset
from kedi.agent_adapter.adapters.langchain.structured import (
    agent_output_strategy,
    native_structured_output,
)
from kedi.agent_adapter.codemode.submissions import MissingOutputCorrections
from kedi.agent_adapter.compaction.archive import HistoryArchiveSettings, cache_epoch_key
from kedi.agent_adapter.compaction.archived_calls import ToolScope
from kedi.agent_adapter.compaction.langchain_archive import LangChainArtifactHistoryProcessor
from kedi.agent_adapter.conversation import AdapterConversationContext
from kedi.agent_adapter.history.processing import (
    HistoryProcessingError,
    HistoryProcessorRunner,
    rebase_history_cache_key,
)
from kedi.agent_adapter.invocation import InvocationUsage, charge_answered
from kedi.agent_adapter.output_schema import OutputCorrection
from kedi.agent_adapter.prefix_cache import response_storage_disabled
from kedi.agent_adapter.subagents import SubagentConversationContext
from kedi.agent_adapter.tools.dispatch import SequentialDispatchGate
from kedi.agent_adapter.tools.errors import TerminalToolFailure
from kedi.agent_adapter.tools.scope import RequiredToolCalls
from kedi.errors import KediExecutionError
from kedi.run_budget import admit_run_operation, assert_no_hidden_model_retries


@dataclass
class LangChainRunState:
    limits: UsageLimits
    usage: InvocationUsage = field(default_factory=InvocationUsage)
    native_usage: RunUsage = field(default_factory=RunUsage)
    corrections: Counter[str] = field(default_factory=Counter)
    # Tools whose failure in the current model turn is already counted: the parallel calls of
    # one turn carry one mistake, which the model has not yet had a turn to correct.
    corrected_this_turn: set[str] = field(default_factory=set)
    pending_tools: int = 0
    revision: int = 0
    completed_tools: dict[str, ToolMessage] = field(default_factory=dict)
    dispatch_gate: SequentialDispatchGate = field(default_factory=SequentialDispatchGate)
    instruction_digest: str | None = None
    instructions_changed: bool = False


_RUN: ContextVar[LangChainRunState | None] = ContextVar("kedi_langchain_run", default=None)
_TOOL_CALL: ContextVar[ToolCall | None] = ContextVar("kedi_langchain_tool_call", default=None)


def record_live_tool_result(result: Any) -> None:
    from kedi.agent_adapter.subagents.control import current_live_input

    state = _RUN.get()
    call = _TOOL_CALL.get()
    if state is None or call is None or current_live_input() is None:
        return
    from langchain_core.tools.base import _format_output

    from kedi.agent_adapter.adapters.langchain import _langchain_tool_message_for_call

    # Match the SDK's result encoding before its asynchronous callback delivery.
    output = _format_output(result, None, call.get("id"), call["name"], "success")
    message = _langchain_tool_message_for_call(output, call.get("id"))
    if message is not None:
        state.completed_tools[message.tool_call_id] = message


@contextmanager
def langchain_run_scope(limits: UsageLimits | None) -> Generator[LangChainRunState, None, None]:
    limits = limits if limits is not None else UsageLimits()
    if limits.count_tokens_before_request:
        raise ValueError(
            "LangChain usage limits do not support provider-exact preflight token counting"
        )
    if limits.cost_limit is not None:
        raise ValueError(
            "LangChain usage limits require token/request limits, not a provider cost_limit"
        )
    state = LangChainRunState(limits=limits)
    from kedi.agent_adapter.subagents.control import current_live_input, current_live_revision

    control = current_live_input()
    if control is not None:
        state.revision = current_live_revision(control)
    token = _RUN.set(state)
    try:
        yield state
    finally:
        _RUN.reset(token)


class LangChainRunMiddleware(AgentMiddleware):
    def __init__(
        self,
        *,
        archive: HistoryArchiveSettings | None,
        tool_retries: int,
        scoped_tools: ToolScope = tuple,
        history_processor: HistoryProcessorRunner[Any] | None = None,
        model_id: str | None = None,
        conversation: AdapterConversationContext | SubagentConversationContext | None = None,
        corrected: bool = False,
    ) -> None:
        # The run asks again for a missing output.
        self.corrected = corrected
        self.archiver = (
            LangChainArtifactHistoryProcessor(archive, tools=scoped_tools)
            if archive is not None
            else None
        )
        self.tool_retries = tool_retries
        self.history_processor = history_processor
        self.model_id = model_id
        self.conversation = conversation

    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        del runtime
        messages = state["messages"]
        updated = self.archiver(messages) if self.archiver is not None else messages
        from langchain_core.messages import HumanMessage

        from kedi.agent_adapter.subagents.control import current_live_input

        control = current_live_input()
        if control is not None:
            run_state = _RUN.get()
            items = control.take_pending(revision=run_state.revision if run_state else 0)
            if items:
                updated = [*updated, *(HumanMessage(content=item.render()) for item in items)]
        if self.history_processor is not None:
            outcome = await self.history_processor.process(updated, model_id=self.model_id)
            updated = outcome.messages
        if updated is messages:
            return None
        # Replace the graph's durable message state, not just this request's view.
        return {"messages": Overwrite(updated)}

    @hook_config(can_jump_to=["model"])
    async def aafter_model(
        self, state: AgentState, runtime: Runtime
    ) -> dict[str, Literal["model"] | None] | None:
        del runtime
        from kedi.agent_adapter.subagents.control import current_live_input

        control = current_live_input()
        if control is not None and control.pending:
            last = state["messages"][-1]
            if (
                not getattr(last, "tool_calls", None)
                or state.get("structured_response") is not None
            ):
                return {"jump_to": "model", "structured_response": None}
        return None

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        from langchain_core.messages import HumanMessage

        from kedi.agent_adapter.adapters.langchain.fallback import prepare_model_history
        from kedi.agent_adapter.subagents.control import current_live_input

        request = prepare_model_history(request)
        state = _RUN.get()
        if state is not None:
            state.limits.check_before_request(state.native_usage)
            state.corrected_this_turn.clear()
        checkpoint_id = next(
            (
                message.additional_kwargs["kedi_compaction_checkpoint"]
                for message in reversed(request.messages)
                if isinstance(message.additional_kwargs.get("kedi_compaction_checkpoint"), str)
            ),
            None,
        )
        settings = dict(request.model_settings)
        changed = False
        if checkpoint_id is not None:
            key = settings.get("prompt_cache_key")
            if key is None:
                key = getattr(request.model, "model_kwargs", {}).get("prompt_cache_key")
            if isinstance(key, str) and key:
                settings["prompt_cache_key"] = cache_epoch_key(key, checkpoint_id)
                changed = True
        model, tool_settings = tool_call_settings(request.model)
        fingerprint = None
        instructions_changed = False
        if self.conversation is not None and state is not None:
            content = getattr(request.system_message, "content", None)
            fingerprint = sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
            previous_digest = state.instruction_digest or self.conversation.resume_state.get(
                "langchain_instruction_digest"
            )
            has_history = state.instruction_digest is not None or bool(
                self.conversation.resume_state.get("langchain_messages")
            )
            # Responses trimming must not discard a changed system message.
            instructions_changed = has_history and previous_digest != fingerprint
            if instructions_changed or state.instructions_changed:
                for key in ("conversation", "conversation_id", "previous_response_id"):
                    changed = settings.pop(key, None) is not None or changed
                model = _without_stale_continuation(
                    model,
                    reset_previous_response=instructions_changed,
                    reason="LangChain instructions changed",
                )
                changed = model is not request.model or changed
        if self.history_processor is not None:
            directive = self.history_processor.prepare_transport()
            if directive.rewritten:
                for key in ("conversation", "conversation_id", "previous_response_id"):
                    changed = settings.pop(key, None) is not None or changed
                model = _without_stale_continuation(
                    model,
                    reset_previous_response=retain_retry_continuation_reset(
                        directive.reset_continuation
                    ),
                )
                changed = model is not request.model or changed
                cache_key = settings.get("prompt_cache_key")
                if cache_key is None:
                    cache_key = getattr(model, "model_kwargs", {}).get("prompt_cache_key")
                if directive.cache_key is not None and isinstance(cache_key, str) and cache_key:
                    settings["prompt_cache_key"] = rebase_history_cache_key(
                        directive.cache_key,
                        cache_key,
                    )
                    changed = True
        response_format = agent_output_strategy(model, request.response_format)
        if tool_settings:
            changed = True
            if request.tools or isinstance(response_format, ToolStrategy):
                settings.update(tool_settings)
        tools = request.tools
        if not tools and (
            response_format is None
            or (not isinstance(response_format, ToolStrategy) and native_structured_output(model))
        ):
            model, tools = closed_tool(model, request.messages)
            changed = changed or bool(tools)
        if changed or response_format is not request.response_format:
            request = request.override(
                model=model, model_settings=settings, response_format=response_format, tools=tools
            )
        assert_no_hidden_model_retries(model)
        admit_run_operation("request")
        if state is not None:
            state.native_usage.requests += 1
        control = current_live_input()
        if control is not None:
            # A prompt with a cache mark or media is a list of blocks: their text carries the
            # delivered input.
            control.confirm_contents(
                tuple(
                    _langchain_message_text(message)
                    for message in request.messages
                    if isinstance(message, HumanMessage)
                )
            )
        try:
            response = await handler(request)
        except StructuredOutputValidationError as exc:
            # An unparsable response still used tokens, and may be truncated rather than wrong.
            _record_model_response(state, [exc.ai_message])
            raise
        if response_storage_disabled({}, model):
            # OpenAI did not keep the response, so no later request can continue from it.
            response = replace(
                response, result=[without_response_id(message) for message in response.result]
            )
        messages = getattr(response, "result", ())
        _record_model_response(
            state, messages, checked=not (self.corrected and _cut_off_without_call(messages))
        )
        if state is not None and fingerprint is not None:
            state.instruction_digest = fingerprint
            state.instructions_changed = state.instructions_changed or instructions_changed
        return response

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        from kedi.agent_adapter.adapters.langchain import _langchain_tool_message_for_call

        state = _RUN.get()
        if state is None:
            return await handler(request)
        projected = replace(state.native_usage)
        projected.tool_calls += state.pending_tools + 1
        state.limits.check_before_tool_call(projected)
        state.pending_tools += 1
        token = _TOOL_CALL.set(request.tool_call)
        terminal_failure = False
        try:
            metadata = getattr(getattr(request, "tool", None), "metadata", None) or {}
            async with state.dispatch_gate.enter(
                sequential=metadata.get("kedi_sequential") is True
            ):
                try:
                    result = await handler(request)
                except TerminalToolFailure as exc:
                    terminal_failure = True
                    result = ToolMessage(
                        content=str(exc),
                        name=request.tool_call["name"],
                        tool_call_id=request.tool_call["id"],
                        status="error",
                    )
        finally:
            _TOOL_CALL.reset(token)
            state.pending_tools -= 1
        call = request.tool_call
        message = _langchain_tool_message_for_call(result, call.get("id"))
        if message is not None and message.content == []:
            # LangChain keeps an empty list result as an empty content-parts array, which
            # gateways reject; the model gets `[]` as text. The tool's native value is unchanged.
            message.content = "[]"
        if message is not None:
            state.completed_tools[message.tool_call_id] = message
        if message is not None and message.status == "error" and not terminal_failure:
            name = call["name"]
            if name not in state.corrected_this_turn:
                if state.corrections[name] >= self.tool_retries:
                    raise UnexpectedModelBehavior(
                        f"Tool {name!r} exceeded max retries count of {self.tool_retries}"
                    )
                state.corrections[name] += 1
                state.corrected_this_turn.add(name)
        else:
            state.native_usage.tool_calls += 1
        return result


class LangChainOutputCorrectionMiddleware(AgentMiddleware):
    """Bounded structured-output corrections, like Pydantic AI's output retries.

    LangChain raises on native output that fails parsing and returns raw JSON Schema output
    unvalidated. Placed outside the run middleware, so each correction is an admitted and
    accounted request; failed responses and their feedback stay in the run's messages.
    """

    def __init__(
        self,
        *,
        retries: int,
        accept: Callable[[Any], Any] | None = None,
        required: RequiredToolCalls | None = None,
        judges: tuple[Any, ...] = (),
    ) -> None:
        self.retries = retries
        self.accept = accept
        # Tools that must return before the answer (an agent-mode `@` capture's tool).
        self.required = required
        # Output guards: a rejection is a correction; Kedi's final check rejects what is left.
        self.judges = judges

    def _accept(self, structured: Any) -> Any:
        correction = None if self.required is None else self.required.correction()
        if correction is not None:
            raise OutputCorrection(correction)
        return structured if self.accept is None else self.accept(structured)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        from langchain_core.messages import HumanMessage

        from kedi.agent_adapter.adapters.langchain.duplicate_output import RejectedDuplicateOutput

        corrections: list[Any] = []
        attempt = 0
        deferred = _deferred_correction(request.messages)
        if deferred is not None:
            # The previous response's business tools have run; now the output correction.
            attempt = 1
            correction = HumanMessage(content=deferred)
            corrections.append(correction)
            request = request.override(messages=[*request.messages, correction])
        while True:
            try:
                response = await handler(request)
            except StructuredOutputValidationError as exc:
                if attempt >= self.retries:
                    raise
                failed, feedback = [exc.ai_message], _structured_output_feedback(exc.source)
            else:
                structured = response.structured_response
                if isinstance(response, RejectedDuplicateOutput):
                    if attempt >= self.retries:
                        raise response.error
                    failed, feedback = list(response.result), str(response.error)
                elif structured is None and (error := _unparsable_call(response.result)):
                    if attempt >= self.retries:
                        raise error
                    failed = [*response.result, *_replies_to_unparsable_calls(error.ai_message)]
                    feedback = _structured_output_feedback(error)
                elif structured is None and _answered_without_output(response.result):
                    # A final text reply instead of the structured output (for example a tool
                    # call written as text) gets a correction, like Pydantic AI's output retry.
                    if attempt >= self.retries:
                        _check_model_completion(response.result)
                        return _with_corrections(response, corrections)
                    failed, feedback = list(response.result), _MISSING_OUTPUT_FEEDBACK
                elif structured is None or (
                    self.accept is None and self.required is None and not self.judges
                ):
                    return _with_corrections(response, corrections)
                else:
                    try:
                        accepted = self._accept(structured)
                    except OutputCorrection as exc:
                        if attempt >= self.retries:
                            # The caller's final validation reports it, as without corrections.
                            return _with_corrections(response, corrections)
                        failed, feedback = list(response.result), str(exc)
                    else:
                        from kedi.agent_profile.guards import output_guard_correction_async

                        rejection = (
                            await output_guard_correction_async(self.judges, accepted)
                            if self.judges and attempt < self.retries
                            else None
                        )
                        if rejection is None:
                            return _with_corrections(
                                replace(response, structured_response=accepted), corrections
                            )
                        failed, feedback = list(response.result), rejection
            if _calls_business_tools(failed, request.tools):
                # Business tool calls in the rejected response run first, as on Pydantic AI; the
                # correction follows in the next model request instead of replacing them.
                held = _holding_correction(failed, feedback)
                return ModelResponse(result=[*corrections, *held], structured_response=None)
            attempt += 1
            correction = HumanMessage(content=feedback)
            corrections += [*failed, correction]
            request = request.override(messages=[*request.messages, *failed, correction])


class LangChainSubmittedOutputMiddleware(AgentMiddleware):
    """Missing-work corrections for a text turn, like Pydantic AI's output retries: fields
    ``submit_outputs`` code has not submitted, then tools the call requires (an agent-mode `@`
    capture's tool). Also ends a ``submit_outputs`` run at ``finalize()``.

    A model that ends its turn with work still missing gets it named in the same conversation,
    at most ``retries`` times; after that the run ends and Kedi fails the call. Outermost, so
    each correction is an admitted and accounted request.
    """

    def __init__(self, *, corrections: MissingOutputCorrections) -> None:
        self.submissions = corrections.submissions
        self.corrections = corrections

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """``finalize()`` returned True: the run ends after that cell, with no further request."""

        del state, runtime
        finalized = self.submissions is not None and self.submissions.finalized
        return {"jump_to": "end"} if finalized else None

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        from langchain_core.messages import HumanMessage

        corrections: list[Any] = []
        while True:
            response = await handler(request)
            text = self.corrections.next() if _answered_without_output(response.result) else None
            if text is None:
                return _with_corrections(response, corrections)
            correction = HumanMessage(content=text)
            corrections += [*response.result, correction]
            request = request.override(messages=[*request.messages, *response.result, correction])


_DEFERRED_CORRECTION_KEY = "kedi_deferred_output_correction"


def _last_answer(messages: Sequence[Any]) -> AIMessage | None:
    return next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)


def _calls_business_tools(failed: Sequence[Any], tools: Sequence[Any]) -> bool:
    last, names = _last_answer(failed), {_tool_name(tool) for tool in tools}
    return last is not None and any(call["name"] in names for call in last.tool_calls)


def _holding_correction(failed: Sequence[Any], feedback: str) -> list[Any]:
    """The rejected response, holding its feedback for the request after its business tools.

    An output call stays, with its reply: a provider refuses a request that leaves a call
    without one, and a stored response keeps the call whatever the history says. The reply is
    an error, since LangChain ends the run after the tools when an output call succeeded.
    """
    last = _last_answer(failed)
    assert last is not None
    metadata = {**last.response_metadata, _DEFERRED_CORRECTION_KEY: feedback}
    return [
        last.model_copy(update={"response_metadata": metadata}),
        *(
            message.model_copy(update={"status": "error"})
            for message in failed
            if message is not last
        ),
    ]


def _deferred_correction(messages: Sequence[Any]) -> str | None:
    """Feedback held by the last response, unless a later message already answered it."""
    from langchain_core.messages import HumanMessage

    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return None
        if isinstance(message, AIMessage):
            feedback = message.response_metadata.get(_DEFERRED_CORRECTION_KEY)
            return feedback if isinstance(feedback, str) else None
    return None


def _tool_name(tool: Any) -> str | None:
    if isinstance(tool, Mapping):
        function = tool.get("function")
        return function.get("name") if isinstance(function, Mapping) else tool.get("name")
    return getattr(tool, "name", None)


_MISSING_OUTPUT_FEEDBACK = (
    "Your reply did not include the required structured output. Return the result in the "
    "required structured format instead of plain text."
)


def _answered_without_output(messages: Sequence[Any]) -> bool:
    """True when the model's last message is a final answer with no tool calls at all."""
    last = _last_answer(messages)
    return last is not None and not last.tool_calls


def _cut_off_without_call(messages: Sequence[Any]) -> bool:
    """OpenAI ends a response after a hundred items, and a model can go on reasoning until then.
    Such a reply is no output yet, and is corrected like one, as on Pydantic AI."""
    last = _last_answer(messages)
    return (
        last is not None
        and not last.tool_calls
        and _incomplete_reason(last.response_metadata) == "max_messages"
    )


def _unparsable_call(messages: Sequence[Any]) -> StructuredOutputValidationError | None:
    """The error of a response with a tool call whose arguments are not JSON: the one LangChain
    raises for native output that is not."""
    last = _last_answer(messages)
    if last is None or not last.invalid_tool_calls:
        return None
    call = last.invalid_tool_calls[0]
    return StructuredOutputValidationError(call["name"] or "", ValueError(call["error"]), last)


def _replies_to_unparsable_calls(message: AIMessage) -> list[ToolMessage]:
    """Providers refuse a request that leaves a call without a reply."""
    return [
        ToolMessage(
            content=call["error"] or "", tool_call_id=call["id"], name=call["name"], status="error"
        )
        for call in message.invalid_tool_calls
        if call["id"]
    ]


def _with_corrections(response: Any, corrections: list[Any]) -> Any:
    return replace(response, result=[*corrections, *response.result]) if corrections else response


def _structured_output_feedback(error: Exception) -> str:
    return structured_output_feedback(error.__cause__ or error)


def structured_output_feedback(error: BaseException) -> str:
    """Correction feedback for output that failed parsing or validation (Kedi's text)."""

    from kedi.agent_adapter.request.prompts import output_correction

    return output_correction(error)


def _record_model_response(
    state: LangChainRunState | None, messages: Sequence[Any], *, checked: bool = True
) -> None:
    from kedi.agent_adapter.adapters.langchain import _langchain_invocation_usage

    usage = _langchain_invocation_usage({"messages": messages})
    charge_answered(usage)
    if state is not None:
        state.usage += usage
        if usage.input_tokens is None:
            _require_no_token_limits(state.limits)
        else:
            state.native_usage.input_tokens += usage.input_tokens
            state.native_usage.output_tokens += usage.output_tokens or 0
            state.native_usage.cache_read_tokens += usage.cache_read_tokens or 0
            state.native_usage.cache_write_tokens += usage.cache_write_tokens or 0
            state.limits.check_tokens(state.native_usage)
            state.limits.check_per_request_input_tokens(usage.input_tokens)
    if checked:
        _check_model_completion(messages)


def _require_no_token_limits(limits: UsageLimits) -> None:
    """A response without usage metadata cannot be counted against a token limit."""

    names = ("input_tokens_limit", "output_tokens_limit", "total_tokens_limit")
    limited = [name for name in names if getattr(limits, name) is not None]
    if limited:
        raise KediExecutionError(
            f"The model reported no token usage, so {', '.join(limited)} cannot be enforced"
        )


def _check_model_completion(messages: Sequence[Any]) -> None:
    last = _last_answer(messages)
    if last is not None and (code := _incomplete_reason(last.response_metadata)) is not None:
        raise UnexpectedModelBehavior(f"LangChain model response is incomplete (reason: {code})")


def _incomplete_reason(metadata: Mapping[str, Any]) -> str | None:
    """Why the provider ended a response early; ``None`` for one that is complete."""
    status = metadata.get("status")
    reason = metadata.get("finish_reason", metadata.get("stop_reason"))
    if status in {"incomplete", "failed"}:
        details = metadata.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, Mapping) else status
    elif reason not in {"length", "max_tokens", "content_filter"}:
        return None
    # Only expose a reason code, never arbitrary provider response text.
    if isinstance(reason, str) and len(reason) <= 64 and reason.replace("_", "").isalnum():
        return reason
    return "unknown"


def _without_stale_continuation(
    model: Any,
    *,
    reset_previous_response: bool,
    reason: str = "history_processor rewrote LangChain history",
) -> Any:
    updates: dict[str, Any] = {}
    if reset_previous_response and getattr(model, "use_previous_response_id", False):
        updates["use_previous_response_id"] = False

    model_kwargs = getattr(model, "model_kwargs", None)
    if isinstance(model_kwargs, dict):
        filtered = dict(model_kwargs)
        for key in ("conversation", "conversation_id", "previous_response_id"):
            filtered.pop(key, None)
        if filtered != model_kwargs:
            updates["model_kwargs"] = filtered

    for attribute in ("conversation", "conversation_id"):
        if getattr(model, attribute, None) is not None:
            updates[attribute] = None

    if not updates:
        return model
    copy_model = getattr(model, "model_copy", None)
    if not callable(copy_model):
        raise HistoryProcessingError(
            f"{reason}, but the configured model cannot disable its stale server-side continuation"
        )
    return copy_model(update=updates)
