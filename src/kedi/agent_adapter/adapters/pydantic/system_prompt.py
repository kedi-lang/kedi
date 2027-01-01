"""A Claude model's thinking is replayed only under the system prompt and tools it was made under.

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

A block is bound to the request's tools as well. The thinking made with other tools of the program
is dropped where a turn takes the conversation up (:func:`without_thinking`). A request may offer
one more tool: the one that takes its typed answer, whose schema is the answer's, or the one that
may not be called (:mod:`.closed_tool`). So each answer keeps a digest of what it was made under,
and its thinking is replayed only in a request with the same one (#514).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.tools import RunContext

from kedi.agent_adapter.compaction.codecs import drop_bound_reasoning
from kedi.agent_adapter.compaction.pydantic_codec import PydanticHistoryCodec
from kedi.agent_adapter.direct import NO_TOOL_NAME

if TYPE_CHECKING:
    from pydantic_ai.settings import ModelSettings


_MADE_UNDER = "kedi_made_under"


def made_under(
    request: ModelRequest,
    model: Model,
    settings: Mapping[str, Any] | None,
    parameters: ModelRequestParameters,
) -> str | None:
    """A digest of what ``request`` tells Claude besides its messages and the program's tools:
    the instructions, and the tool that takes the answer or may not be called. ``None`` for
    another provider's model."""

    if model.system != "anthropic":
        return None
    sent = model.prepare_request(cast("ModelSettings", settings), parameters)[1]
    tools = [
        *sent.output_tools,
        *(tool for tool in sent.function_tools if tool.name == NO_TOOL_NAME),
    ]
    offered = [[tool.name, tool.description, tool.parameters_json_schema] for tool in tools]
    return sha256(json.dumps([request.instructions, offered], sort_keys=True).encode()).hexdigest()


def replayed_under(history: Sequence[ModelMessage], under: str | None) -> list[ModelMessage] | None:
    """``history`` without its thinking when some of that was not made ``under`` this, or ``None``
    when all of it may be replayed."""

    kept = without_thinking(history)
    replayed = {id(message) for message in kept}
    thought = (message for message in history if id(message) not in replayed)
    if under is None or all((each.metadata or {}).get(_MADE_UNDER) == under for each in thought):
        return None
    return kept


def without_thinking(history: Sequence[ModelMessage]) -> list[ModelMessage]:
    """``history`` without the thinking bound to what its requests carried."""

    return drop_bound_reasoning(PydanticHistoryCodec().without_bound_reasoning, history, 0)[0]


def with_system_note(model: Any, settings: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """``settings`` asking for Pydantic AI's note on every request of an Anthropic model,
    unless they already say when."""

    if model.system != "anthropic" or "framing_announcement" in (settings or {}):
        return settings
    return {**(settings or {}), "framing_announcement": "always"}


class AnthropicSystemPrompt(AbstractCapability[Any]):
    """Keep each replayed thinking block under the system prompt and the tools it was made under."""

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        *history, request = request_context.messages
        kept = replayed_under(history, _made_under(request_context))
        if kept is not None:
            request_context.messages = [*kept, request]
            ctx.messages[:] = request_context.messages
        settings = with_system_note(request_context.model, request_context.model_settings)
        if settings is request_context.model_settings:
            return request_context
        return replace(request_context, model_settings=cast("ModelSettings", settings))

    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        under = _made_under(request_context)
        if under is None:
            return response
        return replace(response, metadata={**(response.metadata or {}), _MADE_UNDER: under})


def _made_under(context: ModelRequestContext) -> str | None:
    return made_under(
        cast(ModelRequest, context.messages[-1]),
        context.model,
        context.model_settings,
        context.model_request_parameters,
    )
