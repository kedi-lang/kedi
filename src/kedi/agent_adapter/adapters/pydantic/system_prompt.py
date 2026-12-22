"""A Claude model's thinking is replayed only under the system prompt it was made under.

Anthropic binds a thinking block to the system prompt of the request that made it, as it does
to the messages before it. A request of the same conversation under another system prompt
replays the block, and Claude Sonnet 5.6 and Opus 5.6 refuse the request (#463). Two things
change the system prompt between requests:

- Pydantic AI sends a correction or a compaction summary as a `<system>` block in a user turn,
  and adds a note on such blocks to the system prompt from the first request that needs it.
  Kedi asks for the note on every request, agent and direct, so it never arrives in the
  middle of a conversation.
- The instructions differ: a typed turn carries Kedi's template instructions and a text turn
  does not, and a procedure may have its own. The thinking made under other instructions is
  dropped, as after a history edit, and the conversation keeps it dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext

from kedi.agent_adapter.compaction.codecs import drop_bound_reasoning
from kedi.agent_adapter.compaction.pydantic_codec import PydanticHistoryCodec

if TYPE_CHECKING:
    from pydantic_ai.settings import ModelSettings


def under_instructions(
    history: Sequence[ModelMessage], instructions: str | None
) -> list[ModelMessage] | None:
    """``history`` without the thinking made under other instructions than ``instructions``,
    or ``None`` when there is none to drop."""

    sent = next(
        (
            message.instructions
            for message in reversed(history)
            if isinstance(message, ModelRequest)
        ),
        instructions,
    )
    if sent == instructions:
        return None
    kept, indices = drop_bound_reasoning(PydanticHistoryCodec().without_bound_reasoning, history, 0)
    unchanged = len(kept) == len(history) and all(
        message is history[index] for message, index in zip(kept, indices, strict=True)
    )
    return None if unchanged else kept


def with_system_note(model: Any, settings: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """``settings`` asking for Pydantic AI's note on every request of an Anthropic model,
    unless they already say when."""

    if model.system != "anthropic" or "framing_announcement" in (settings or {}):
        return settings
    return {**(settings or {}), "framing_announcement": "always"}


class AnthropicSystemPrompt(AbstractCapability[Any]):
    """Keep each replayed thinking block under the system prompt it was made under."""

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        *history, request = request_context.messages
        kept = under_instructions(history, getattr(request, "instructions", None))
        if kept is not None:
            request_context.messages = [*kept, request]
            ctx.messages[:] = request_context.messages
        settings = with_system_note(request_context.model, request_context.model_settings)
        if settings is request_context.model_settings:
            return request_context
        return replace(request_context, model_settings=cast("ModelSettings", settings))
