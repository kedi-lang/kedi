from __future__ import annotations

from typing import (
    Any,
    Sequence,
    cast,
)

from pydantic_ai.messages import (
    CompactionPart,
)

from kedi.agent_adapter.compaction.pydantic_codec import with_response_complete
from kedi.agent_adapter.conversation import AdapterConversationContext
from kedi.agent_adapter.subagents import SubagentConversationContext
from kedi.decisions import capture_decision_evidence

from .system_prompt import without_thinking


def _capture_conversation_messages(
    conversation: AdapterConversationContext | SubagentConversationContext | None,
    result: Any,
    *,
    response_complete: bool = False,
) -> None:
    if conversation is None:
        return
    from pydantic_ai.messages import (
        ModelMessagesTypeAdapter,
        ModelRequest,
        ModelResponse,
        ToolReturnPart,
        UserPromptPart,
    )

    from kedi.agent_adapter.request.budget import capture_history_usage

    messages = list(result.all_messages())
    if response_complete and messages and isinstance(last := messages[-1], ModelRequest):
        if any(isinstance(part, ToolReturnPart) for part in last.parts) and not any(
            isinstance(part, UserPromptPart) for part in last.parts
        ):
            # Only a successful run establishes that an output-tool exchange ended
            # the response. Ordinary tool returns inside a running loop do not.
            messages[-1] = with_response_complete(last)
    conversation.result_state["pydantic_messages"] = ModelMessagesTypeAdapter.dump_python(
        messages, mode="json"
    )
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, ModelResponse):
            capture_history_usage(
                conversation.result_state,
                "pydantic_messages",
                input_tokens=message.usage.input_tokens,
                output_tokens=message.usage.output_tokens,
                trailing_messages=conversation.result_state["pydantic_messages"][index + 1 :],
            )
            break
    if response_complete and isinstance(conversation, AdapterConversationContext):
        conversation.mark_completed()
    if isinstance(conversation, AdapterConversationContext) and any(
        isinstance(part, CompactionPart)
        for message in result.new_messages()
        for part in message.parts
    ):
        conversation.cache_prefix_changed = True


def _apply_conversation_history(
    run_kwargs: dict[str, object],
    conversation: AdapterConversationContext | SubagentConversationContext | None,
) -> None:
    if (
        conversation is None
        or run_kwargs.get("message_history") is not None
        or "pydantic_messages" not in conversation.resume_state
    ):
        return
    from pydantic_ai.messages import ModelMessagesTypeAdapter

    history = ModelMessagesTypeAdapter.validate_python(
        conversation.resume_state["pydantic_messages"]
    )
    if isinstance(conversation, AdapterConversationContext) and conversation.tools_changed:
        history = without_thinking(history)
    run_kwargs["message_history"] = history


def _capture_typesafe_decision_evidence(result: Any) -> None:
    """Publish metadata from the final decision response for this run only."""
    new_messages = getattr(result, "new_messages", None)
    if not callable(new_messages):
        return
    messages = cast(Sequence[Any], new_messages())
    for message in reversed(messages):
        details = getattr(message, "provider_details", None)
        if not isinstance(details, dict):
            details = getattr(message, "metadata", None)
        if not isinstance(details, dict):
            continue
        metadata = details.get("decisions", details.get("typesafe"))
        if not isinstance(metadata, dict):
            continue
        model = getattr(message, "model_name", None)
        capture_decision_evidence(
            provider=metadata.get("provider", "typesafe"),
            model=model if isinstance(model, str) else None,
            metadata=metadata,
        )
        return
