"""Direct mode on LangChain (#172): one chat model call, no agent graph.

A text call is one ``ainvoke``. A typed call binds the output object with
``with_structured_output``: the provider's JSON schema output where its model profile has
structured output, else one function call. ``> retries:`` sends the validation error back and asks
again; a request the provider could not serve is retried and then moves to the ``> fallback:``
models. Each request passes the guards an agent run's requests pass: hidden SDK retries under a
request budget are refused, and a response the provider cut short (length, content filter, an
incomplete status) fails instead of being parsed. The calls the answer asks for run after it,
and `@` captures hold their results. History keeps the prompt and the answer's text as one plain
exchange.
"""

from __future__ import annotations

import json
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from kedi.agent_adapter.compaction.codecs import drop_bound_reasoning
from kedi.agent_adapter.compaction.langchain_codec import LangChainHistoryCodec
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

from .chat_model import closed_tool
from .messages import _langchain_invocation_usage
from .structured import (
    asks_through_a_tool,
    native_output_keeps,
    native_structured_output,
    unknown_claude,
)

if TYPE_CHECKING:
    from .adapter import LangChainAdapter


async def direct_request(
    adapter: LangChainAdapter,
    *,
    prompt: str,
    output: DirectOutput,
    instructions: str | None,
    retries: int,
) -> Any:
    """Send one chat model call for ``output`` (plus ``retries`` corrections)."""

    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    from kedi.agent_adapter.conversation import AdapterConversationContext

    from .adapter import _chat_model_instance
    from .chat_model import tool_call_settings
    from .messages import _capture_langchain_typesafe_decision_evidence

    model = adapter._chat_model_for_run()
    chat = _chat_model_instance(model)
    system = adapter._cache_aware_system_prompt(
        adapter.active_profile.call_instructions(instructions), model=model
    )
    content = await adapter._user_content(prompt, model)
    messages: list[Any] = adapter._messages_for_prompt(
        content, model=chat, system=system, schema=None if output.text else _output_schema(output)
    )
    current = messages[-1]
    history = messages[:-1]
    if any(getattr(message, "tool_calls", None) for message in history):
        # Thinking is bound to the tools of its request, and a typed call offers its own.
        history, _ = drop_bound_reasoning(
            LangChainHistoryCodec().without_bound_reasoning, history, 0
        )
    if isinstance(system, str):
        system = SystemMessage(content=system)
    sent = [*([] if system is None else [system]), *history, current]
    profile = adapter.active_profile
    asked = adapter._hook_model()
    alternatives = profile.fallback_models
    # The primary model, then each ``> fallback:`` model, each given the same messages.
    models = (
        chat,
        *(
            _chat_model_instance(
                adapter._chat_model_for_run(
                    adapter._resolve_model(item) if isinstance(item, str) else item
                )
            )
            for item in (adapter.fallback_models if alternatives is None else alternatives)
        ),
    )
    candidates = [
        (candidate, _asked(candidate, output, history))
        # The program's tools are not bound here, so a setting for them is not sent either.
        for candidate, _ in map(tool_call_settings, models)
    ]
    attempts = 0
    while True:
        attempts += 1
        raw, parsed = await send_with_fallback(
            [
                partial(
                    _request,
                    candidate,
                    runnable,
                    sent,
                    structured=not output.text,
                    stream=output.stream,
                    schema=None if output.text else output.json_schema,
                    asked=asked,
                )
                for candidate, runnable in candidates
            ],
            retries=request_retry_limit(profile.settings, adapter.request_retries),
            stream=output.stream,
        )
        try:
            value, calls = _read(output, raw, parsed)
        except DirectAnswerError as exc:
            if attempts > retries:
                raise DirectRetriesExhausted(exc, attempts=attempts) from exc
            feedback = retry_message(exc)
            output_calls = (
                [*raw.tool_calls, *raw.invalid_tool_calls] if isinstance(raw, AIMessage) else []
            )
            replies = [
                ToolMessage(content=feedback, tool_call_id=call["id"])
                for call in output_calls
                if call["id"]
            ]
            sent = [*sent, raw, *(replies or [HumanMessage(content=feedback)])]
            continue
        break
    _capture_langchain_typesafe_decision_evidence({"messages": [raw]})
    bound = await run_tool_calls(
        value,
        calls,
        profile=profile,
        adapter_shortname=adapter.shortname,
        ceilings=adapter._approval_ceiling_var.get(),
        tool_reason=output.tool_reason,
    )
    conversation = adapter._conversation_var.get()
    if isinstance(conversation, AdapterConversationContext):
        # What the model wrote, its `@` calls included; their results never reached it.
        _record(conversation, history, current, written_answer(value, calls), raw, system)
    return bound


def _asked(chat: Any, output: DirectOutput, history: list[Any]) -> Any:
    """``chat`` asked for ``output`` after ``history``."""

    closed, tools = closed_tool(chat, history)
    if not tools:
        return chat if output.text else _structured(chat, output)
    # A tool has to be defined: the output tool, or the one that is not to be called.
    return closed.bind_tools(tools) if output.text else _offered_tool(chat, _output_schema(output))


def _output_schema(output: DirectOutput) -> dict[str, Any]:
    # The title names the output tool, which LangChain's parser reads the answer from.
    return {**dict(output.json_schema or {}), "title": OUTPUT_NAME}


def _structured(chat: Any, output: DirectOutput) -> Any:
    schema = _output_schema(output)
    if asks_through_a_tool(chat):
        return chat.with_structured_output(schema, method="function_calling", include_raw=True)
    if native_structured_output(chat) and native_output_keeps(chat, schema):
        try:
            return chat.with_structured_output(schema, method="json_schema", include_raw=True)
        except (TypeError, ValueError, NotImplementedError):
            pass
    if unknown_claude(chat):
        return _offered_tool(chat, schema)
    return chat.with_structured_output(schema, include_raw=True)


def _offered_tool(chat: Any, schema: dict[str, Any]) -> Any:
    """The output tool, offered and not forced: what LangChain's own structured output builds
    for the Claude models it knows refuse a forced tool. A reply without the call has no parsed
    answer, and its text is read as the answer."""

    from operator import itemgetter

    from langchain_core.output_parsers.openai_tools import JsonOutputKeyToolsParser
    from langchain_core.runnables import RunnableMap, RunnablePassthrough

    parser = JsonOutputKeyToolsParser(key_name=OUTPUT_NAME, first_tool_only=True)
    parsed = RunnablePassthrough.assign(
        parsed=itemgetter("raw") | parser, parsing_error=lambda _: None
    )
    unparsed = RunnablePassthrough.assign(parsed=lambda _: None)
    return RunnableMap(raw=chat.bind_tools([schema])) | parsed.with_fallbacks(
        [unparsed], exception_key="parsing_error"
    )


async def _request(
    chat: Any,
    runnable: Any,
    messages: list[Any],
    *,
    structured: bool,
    stream: Any,
    schema: Any,
    asked: tuple[str, dict[str, Any]],
) -> tuple[Any, Any]:
    from .runtime import _check_model_completion

    assert_no_hidden_model_retries(chat)
    admit_run_operation("request")
    try:
        raw, parsed = await _provider_request(
            runnable, messages, structured=structured, stream=stream, schema=schema, asked=asked
        )
    except BaseException:
        # The request was made; what it used is not known (not zero, cache counts included).
        report_invocation(InvocationUsage.unmeasured())
        raise
    _check_model_completion([raw])
    # The agent path's own reading of a response's usage: the two paths report the same counts
    # for the same response, cache writes and their per-TTL keys included.
    usage = _langchain_invocation_usage({"messages": [raw]})
    charge_answered(usage)
    report_invocation(usage)
    return raw, parsed


async def _provider_request(
    runnable: Any,
    messages: list[Any],
    *,
    structured: bool,
    stream: Any,
    schema: Any,
    asked: tuple[str, dict[str, Any]],
) -> tuple[Any, Any]:
    """The provider call itself, inside admission and usage reporting: the raw message and, for
    a typed call, what LangChain parsed. A durability hook (#119), when installed, receives it
    and decides whether it is sent. It also gets what the runnable already carries, so it can
    tell two requests apart: ``schema``, the typed answer's JSON schema, and ``asked``, the
    model the request is written for with its settings (``LangChainAdapter._hook_model``)."""
    from kedi import _durability

    async def send() -> tuple[Any, Any]:
        if stream is None:
            result = await runnable.ainvoke(messages)
        else:
            # A ``Stream[str]`` call's text goes to the stream as it arrives.
            result = None
            async for chunk in runnable.astream(messages):
                text = _text(chunk)
                if text:
                    stream.publish(text)
                result = chunk if result is None else result + chunk
        if structured and isinstance(result, dict):
            return result.get("raw"), result.get("parsed")
        return result, None

    hook = _durability._active()
    if hook is None:
        return await send()
    request = _durability._ModelRequest(
        "langchain",
        "direct",
        _durability._frames(),
        {"messages": messages, "structured": structured, "schema": schema, **asked[1]},
        asked[0],
        streamed=stream is not None,
    )
    return cast("tuple[Any, Any]", await hook.model_request(request, send))


def _read(output: DirectOutput, raw: Any, parsed: Any) -> tuple[Any, list[Any]]:
    """The answer: the output call's arguments LangChain parsed, else the JSON of the text."""
    text = _text(raw)
    if output.text:
        return text, []
    # LangChain's structured-output parser reads only the first output call.
    candidates = [
        call.get("args")
        for call in (*getattr(raw, "tool_calls", ()), *getattr(raw, "invalid_tool_calls", ()))
        if call.get("name") == OUTPUT_NAME
    ]
    one_output_call(candidates, answer=json.dumps(candidates, default=str))
    if parsed is not None:
        return read_answer(output, parsed, answer=json.dumps(parsed, default=str))
    return read_answer(output, text, answer=text)


def _text(message: Any) -> str:
    """A message's text: its string content, or its content blocks' text joined."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block) for block in content
    )


def _record(
    conversation: Any, history: list[Any], current: Any, value: Any, raw: Any, system: Any
) -> None:
    """Keep the prompt and the answer's text in the conversation, as one plain exchange, with
    the digest of the system message they went out under: the thinking ``history`` still
    holds was made under it."""

    from langchain_core.messages import AIMessage, message_to_dict

    from kedi.agent_adapter.request.budget import capture_history_usage

    from .messages import _langchain_without_cache_control, instruction_digest

    usage = getattr(raw, "usage_metadata", None) or {}
    answer = AIMessage(content=answer_text(value), usage_metadata=usage or None)
    messages = [*history, current, answer]
    conversation.result_state["langchain_instruction_digest"] = instruction_digest(system)
    conversation.result_state["langchain_messages"] = [
        message_to_dict(_langchain_without_cache_control(message)) for message in messages
    ]
    capture_history_usage(
        conversation.result_state,
        "langchain_messages",
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        trailing_messages=[],
    )
    conversation.mark_completed()


__all__ = ["direct_request"]
