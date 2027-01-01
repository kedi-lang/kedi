"""Direct mode on Pydantic AI (#172): one ``Model.request``, no agent run.

The request is prepared as an agent run prepares its requests: the provider's HTTP client is
refreshed for the running loop, the adapter's own instructions and system prompts come first,
Pydantic AI's direct-request helpers place the instructions a model reads and prepare a retry
history, and Kedi's guards (Jev claims, hidden retries under a request budget) apply. It carries
the conversation's history, the profile's instructions and settings, and the prompt with its media. A typed call asks for its object in the structured output mode Pydantic AI
picks for the model. The answer is validated here; ``> retries:`` sends the validation error back
and asks again. A request the provider could not serve is retried and then moves to the
``> fallback:`` models, as in agent mode. The calls the answer asks for run after it, and `@`
captures hold their results. History keeps the prompt and the answer's text, never an output tool
exchange.
"""

from __future__ import annotations

from collections.abc import Awaitable, Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from kedi.agent_adapter.direct import (
    OUTPUT_NAME,
    DirectAnswerError,
    DirectOutput,
    DirectRetriesExhausted,
    answer_text,
    one_output_call,
    read_answer,
    retry_message,
    run_tool_calls,
    send_with_fallback,
    written_answer,
)
from kedi.agent_adapter.invocation import InvocationUsage, charge_answered, report_invocation
from kedi.agent_adapter.request.retry import request_retry_limit
from kedi.run_budget import admit_run_operation, assert_no_hidden_model_retries

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelMessage, ModelResponse
    from pydantic_ai.models import Model, ModelRequestParameters
    from pydantic_ai.models.instrumented import InstrumentationSettings

    from kedi.realtime.streams import FieldSink, StreamBuffer

    from .adapter import PydanticAdapter


async def direct_request(
    adapter: PydanticAdapter[Any, Any],
    *,
    prompt: str,
    output: DirectOutput,
    instructions: str | None,
    retries: int,
) -> Any:
    """Send one request for ``output`` (plus ``retries`` corrections) and return its value."""

    from pydantic_ai.messages import (
        ModelMessagesTypeAdapter,
        ModelRequest,
        RetryFeedbackPart,
        RetryInfo,
        SystemPromptPart,
        ToolCallPart,
        ToolReturnPart,
        UserPromptPart,
    )

    from kedi.agent_adapter.conversation import AdapterConversationContext

    from .compat import effective_model, model_from_id
    from .messages import _capture_typesafe_decision_evidence
    from .system_prompt import made_under, replayed_under, without_thinking

    profile = adapter.active_profile
    model = effective_model(
        adapter, cast("Model | str | None", adapter._profile_override_kwargs(profile).get("model"))
    )
    conversation = adapter._subagent_conversation_var.get()
    lane = conversation if isinstance(conversation, AdapterConversationContext) else None
    history: list[ModelMessage] = []
    if lane is not None and "pydantic_messages" in lane.resume_state:
        history = list(
            ModelMessagesTypeAdapter.validate_python(lane.resume_state["pydantic_messages"])
        )
        if lane.tools_changed:
            history = without_thinking(history)
    run_kwargs: dict[str, object] = {"message_history": history} if history else {}
    content = await adapter._user_prompt(adapter, prompt, run_kwargs, conversation)
    own_instructions, system_prompts = adapter.direct_prompts()
    # As in an agent run: the adapter's instructions come before the call's, and its system
    # prompts open a conversation.
    request = ModelRequest(
        parts=[
            *(SystemPromptPart(text) for text in (() if history else system_prompts)),
            UserPromptPart(content),
        ],
        instructions="\n\n".join(
            part for part in (*own_instructions, profile.call_instructions(instructions)) if part
        )
        or None,
    )
    settings = _settings(adapter, model, lane)
    # An agent turn's thinking is not replayed under this request's instructions (#463) or with
    # its answer tool (#514).
    offered = _offered(model, [*history, request], settings, output)
    history = replayed_under(history, made_under(request, model, *offered)) or history
    alternatives = profile.fallback_models
    models = [
        model,
        *(
            model_from_id(adapter._resolve_model(item) if isinstance(item, str) else item)
            for item in (adapter.fallback_models if alternatives is None else alternatives)
        ),
    ]
    messages: list[ModelMessage] = [*history, request]
    instrument = _instrumentation(adapter)
    attempts = 0
    while True:
        attempts += 1
        response = await send_with_fallback(
            [
                partial(_send, model, candidate, messages, settings, output, instrument)
                for candidate in models
            ],
            retries=request_retry_limit(profile.settings, adapter.request_retries),
            stream=output.stream,
        )
        try:
            value, calls = _read(output, response)
        except DirectAnswerError as exc:
            if attempts > retries:
                raise DirectRetriesExhausted(exc, attempts=attempts) from exc
            feedback = retry_message(exc)
            replies = [
                ToolReturnPart(
                    tool_name=call.tool_name,
                    content=feedback,
                    tool_call_id=call.tool_call_id,
                    outcome="retried",
                )
                for call in response.parts
                if isinstance(call, ToolCallPart)
            ]
            retry = ModelRequest(
                parts=replies
                or [RetryFeedbackPart(content=feedback, retry=RetryInfo(cause="validation_error"))]
            )
            messages = [*messages, response, retry]
            continue
        break
    _capture_typesafe_decision_evidence(_Answered(response))
    bound = await run_tool_calls(
        value,
        calls,
        profile=profile,
        adapter_shortname=adapter.shortname,
        ceilings=adapter._approval_ceiling_for_current_adapter().get(),
        tool_reason=output.tool_reason,
    )
    if lane is not None:
        # What the model wrote, its `@` calls included; their results never reached it.
        _record(lane, history, request, written_answer(value, calls), response)
    return bound


def _instrumentation(adapter: PydanticAdapter[Any, Any]) -> InstrumentationSettings | bool | None:
    """How Pydantic AI traces a direct request. With a Kedi telemetry backend installed, Kedi
    traces it (no agent run owns its span), so a native span would record it twice; without
    one, the adapter's own setting applies, as for an agent run (``None`` follows
    ``Agent.instrument_all``)."""

    from kedi.telemetry import NoOpTelemetryBackend, get_backend

    return adapter.instrument if isinstance(get_backend(), NoOpTelemetryBackend) else False


async def _send(
    primary: Model,
    model: Model,
    messages: list[ModelMessage],
    settings: Mapping[str, Any] | None,
    output: DirectOutput,
    instrument: InstrumentationSettings | bool | None,
) -> ModelResponse:
    """The request on ``model``: the primary, or a fallback that gets the request moved to it."""

    from .fallback import moved_request

    moved = moved_request(primary, model, settings, messages)
    if moved is not None:
        settings, messages = moved[0] or None, moved[1]
    settings, parameters = _offered(model, messages, settings, output)
    return await _request(model, messages, settings, parameters, output.stream, instrument, primary)


def _settings(
    adapter: PydanticAdapter[Any, Any], model: Model, lane: Any
) -> Mapping[str, Any] | None:
    from kedi.agent_adapter.prefix_cache import pydantic_cache_settings
    from kedi.agent_profile.settings import pydantic_model_settings
    from kedi.effort import pydantic_effort_value

    from .system_prompt import with_system_note

    profile = adapter.active_profile
    configured = adapter.model_settings
    settings: dict[str, Any] = dict(configured) if isinstance(configured, Mapping) else {}
    settings.update(pydantic_model_settings(profile.settings, model))
    if profile.effort is not None:
        settings["thinking"] = pydantic_effort_value(profile.effort)
        settings["openai_reasoning_effort"] = None
    settings = pydantic_cache_settings(settings, model=model, conversation=lane) or settings
    # A direct request goes out under the system prompt an agent request of the conversation has.
    return dict(with_system_note(model, settings) or {}) or None


def _offered(
    model: Model,
    messages: list[ModelMessage],
    settings: Mapping[str, Any] | None,
    output: DirectOutput,
) -> tuple[Mapping[str, Any] | None, ModelRequestParameters]:
    """The settings and parameters of a request for ``output``, with the tools it offers."""

    from .closed_tool import with_closed_tool

    return with_closed_tool(model, messages, settings, _parameters(model, output))


def _parameters(model: Model, output: DirectOutput) -> ModelRequestParameters:
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.output import OutputObjectDefinition
    from pydantic_ai.tools import ToolDefinition

    from .typed_output import keep_maps

    if output.text:
        return ModelRequestParameters()
    schema = cast("dict[str, Any]", dict(output.json_schema or {}))
    # Both forms: the model picks its mode when it prepares the request, as in agent mode.
    return keep_maps(
        model,
        ModelRequestParameters(
            output_mode="auto",
            output_object=OutputObjectDefinition(json_schema=schema, name=OUTPUT_NAME),
            output_tools=[
                ToolDefinition(name=OUTPUT_NAME, parameters_json_schema=schema, kind="output")
            ],
        ),
    )


async def _request(
    model: Model,
    messages: list[ModelMessage],
    settings: Mapping[str, Any] | None,
    parameters: ModelRequestParameters,
    stream: StreamBuffer | FieldSink | None,
    instrument: InstrumentationSettings | bool | None,
    asked: Model,
) -> ModelResponse:
    """One request on ``model``, written for ``asked`` (the primary model, when ``model`` is a
    fallback); ``instrument`` comes from :func:`_instrumentation`."""

    from .run_config import require_claim_threshold

    require_claim_threshold(lambda: model)
    assert_no_hidden_model_retries(model)
    admit_run_operation("request")
    # What `Agent.run` does for a model it uses without entering it: a client last used on
    # another loop is replaced, and the run scope holds what the model opens on demand
    # (docs/EVENT_LOOPS.md).
    model._refresh_http_client()  # pyright: ignore[reportPrivateUsage]
    try:
        async with model._run_scope():  # pyright: ignore[reportPrivateUsage]
            response = await _provider_request(
                model, messages, settings, parameters, stream, instrument, asked
            )
    except BaseException:
        # A failed request still counts, with nothing measured.
        report_invocation(
            InvocationUsage(requests=1, input_tokens=None, output_tokens=None, total_tokens=None)
        )
        raise
    usage = response.usage
    charge_answered(usage)
    report_invocation(
        InvocationUsage(
            requests=1,
            input_tokens=usage.input_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
            cost_usd=usage.cost,
        )
    )
    return response


async def _provider_request(
    model: Model,
    messages: list[ModelMessage],
    settings: Mapping[str, Any] | None,
    parameters: ModelRequestParameters,
    stream: StreamBuffer | FieldSink | None,
    instrument: InstrumentationSettings | bool | None,
    asked: Model,
) -> ModelResponse:
    """The provider call itself, inside admission and usage reporting. A durability hook
    (#119), when installed, receives it and decides whether it is sent."""
    from pydantic_ai.direct import model_request

    from kedi import _durability

    def send() -> Awaitable[ModelResponse]:
        if stream is None:
            return model_request(
                model,
                messages,
                model_settings=cast("Any", settings),
                model_request_parameters=parameters,
                instrument=instrument,
            )
        return _streamed_request(model, messages, settings, parameters, stream, instrument)

    hook = _durability._active()
    if hook is None:
        return await send()
    request = _durability._ModelRequest(
        "pydantic",
        "direct",
        _durability._frames(),
        {"messages": messages, "settings": settings, "parameters": parameters},
        _durability._model_name(asked),
        streamed=stream is not None,
    )
    return cast("ModelResponse", await hook.model_request(request, send))


async def _streamed_request(
    model: Model,
    messages: list[ModelMessage],
    settings: Mapping[str, Any] | None,
    parameters: ModelRequestParameters,
    stream: StreamBuffer | FieldSink,
    instrument: InstrumentationSettings | bool | None,
) -> ModelResponse:
    """A ``Stream[str]`` call's request: its text deltas go to the stream as they arrive.

    A ``Stream[Report]`` call's request feeds its output to the call's :class:`FieldSink`: the
    output tool's arguments, or the text of a native or prompted output.
    """
    from pydantic_ai.direct import model_request_stream
    from pydantic_ai.messages import (
        PartDeltaEvent,
        PartStartEvent,
        TextPart,
        TextPartDelta,
        ToolCallPart,
        ToolCallPartDelta,
    )

    from kedi.realtime.streams import FieldSink, StreamBuffer

    fields = stream if isinstance(stream, FieldSink) else None
    buffer = stream if isinstance(stream, StreamBuffer) else None
    if fields is not None:
        fields.begin_output()
    output: int | None = None  # The output tool call's part.
    async with model_request_stream(
        model,
        messages,
        model_settings=cast("Any", settings),
        model_request_parameters=parameters,
        instrument=instrument,
    ) as streamed:
        async for event in streamed:
            text = ""
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                text = event.part.content
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                text = event.delta.content_delta
            elif fields is not None:
                if isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart):
                    if event.part.tool_name == OUTPUT_NAME:
                        output = event.index
                        fields.begin_output()
                        text = event.part.args if isinstance(event.part.args, str) else ""
                elif (
                    isinstance(event, PartDeltaEvent)
                    and isinstance(event.delta, ToolCallPartDelta)
                    and event.index == output
                    and isinstance(event.delta.args_delta, str)
                ):
                    text = event.delta.args_delta
                if text:
                    fields.feed_output(text)
                continue
            if not text:
                continue
            if buffer is not None:
                buffer.publish(text)
            elif fields is not None and output is None:
                fields.feed_output(text)  # A native or prompted output writes its JSON as text.
        return streamed.get()


def _read(output: DirectOutput, response: ModelResponse) -> tuple[Any, list[Any]]:
    from pydantic_ai.messages import TextPart, ToolCallPart

    text = "".join(part.content for part in response.parts if isinstance(part, TextPart))
    if output.text:
        return text, []
    calls = [
        part
        for part in response.parts
        if isinstance(part, ToolCallPart) and part.tool_name == OUTPUT_NAME
    ]
    if calls:
        one_output_call([call.args for call in calls], answer=str([c.args for c in calls]))
        return read_answer(output, calls[0].args_as_dict(), answer=str(calls[0].args))
    return read_answer(output, text, answer=text)


def _record(
    lane: Any,
    history: list[ModelMessage],
    request: Any,
    value: Any,
    response: ModelResponse,
) -> None:
    """Keep the prompt and the answer's text in the conversation, as one plain exchange."""

    from pydantic_ai.messages import ModelMessagesTypeAdapter, TextPart

    from kedi.agent_adapter.request.budget import capture_history_usage

    answer = replace(response, parts=[TextPart(answer_text(value))])
    messages = [*history, request, answer]
    lane.result_state["pydantic_messages"] = ModelMessagesTypeAdapter.dump_python(
        messages, mode="json"
    )
    capture_history_usage(
        lane.result_state,
        "pydantic_messages",
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        trailing_messages=[],
    )
    lane.mark_completed()


class _Answered:
    """The shape decision evidence reads: a run's new messages."""

    def __init__(self, response: ModelResponse) -> None:
        self._response = response

    def new_messages(self) -> list[ModelResponse]:
        return [self._response]


__all__ = ["direct_request"]
