"""A Claude model's thinking is replayed only under the system prompt it was made under.

Anthropic binds a thinking block to the system prompt of the request that made it, as it does
to the messages before it. A request of the same conversation under another system prompt
replays the block, and Claude Sonnet 5.6 and Opus 5.6 refuse the request (#463). Two things
change the system prompt between requests:

- Pydantic AI sends a correction or a compaction summary as a `<system>` block in a user turn,
  and adds a note on such blocks to the system prompt from the first request that needs it.
  Kedi asks for the note on every request, so it never arrives in the middle of a run.
- The instructions differ: a typed turn carries Kedi's template instructions and a text turn
  does not, and a procedure may have its own. The thinking made under other instructions is
  dropped, as after a history edit, and the conversation keeps it dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext

from kedi.agent_adapter.compaction.codecs import drop_bound_reasoning
from kedi.agent_adapter.compaction.pydantic_codec import PydanticHistoryCodec


def under_instructions(
    history: Sequence[ModelMessage], instructions: str | None
) -> list[ModelMessage] | None:
    """``history`` without the thinking made under other instructions than ``instructions``,
    or ``None`` when its last request was sent under these."""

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
    kept, _ = drop_bound_reasoning(PydanticHistoryCodec().without_bound_reasoning, history, 0)
    return kept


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
        settings = request_context.model_settings or {}
        if request_context.model.system != "anthropic" or "framing_announcement" in settings:
            return request_context
        return replace(
            request_context, model_settings={**settings, "framing_announcement": "always"}
        )
