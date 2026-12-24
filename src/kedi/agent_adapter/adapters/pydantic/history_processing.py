from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any, cast

from pydantic_ai.capabilities import AbstractCapability, ProcessHistory
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext

from kedi.agent_adapter.compaction.pydantic_archive import (
    PydanticArtifactHistoryCapability,
)
from kedi.agent_adapter.compaction.pydantic_codec import (
    PydanticHistoryCodec,
    split_finished_turns,
)
from kedi.agent_adapter.history.processing import (
    HistoryProcessingError,
    HistoryProcessorRunner,
    rebase_history_cache_key,
)


class PydanticHistoryMessageCodec:
    adapter_shortname = "pydantic"
    state_key = "pydantic_messages"

    def __init__(self) -> None:
        self._codec = PydanticHistoryCodec()

    def clone(self, messages: Sequence[ModelMessage]) -> list[ModelMessage]:
        if not all(isinstance(message, (ModelRequest, ModelResponse)) for message in messages):
            raise TypeError("all values must be Pydantic ModelRequest or ModelResponse instances")
        return deepcopy(list(messages))

    def inspect(self, messages: Sequence[ModelMessage]):
        return self._codec.inspect({self.state_key: list(messages)})

    def without_bound_reasoning(self, message: ModelMessage) -> ModelMessage | None:
        return self._codec.without_bound_reasoning(message)


class PydanticHistoryProcessingCapability(AbstractCapability[Any]):
    """Apply Kedi's validated user callback at Pydantic AI's durable history boundary."""

    def __init__(self, runner: HistoryProcessorRunner[ModelMessage]) -> None:
        self.runner = runner

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        from pydantic_ai.realtime import RealtimeModel

        # A realtime session keeps no history to process (#248).
        return _NO_HISTORY_PROCESSING if isinstance(ctx.model, RealtimeModel) else self

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        outcome = await self.runner.process(
            split_finished_turns(request_context.messages),
            model_id=_model_id(request_context),
        )
        messages = outcome.messages if outcome.changed else request_context.messages
        request_context.messages = messages.copy()
        ctx.messages[:] = messages

        directive = self.runner.prepare_transport()
        if not directive.rewritten:
            return request_context

        settings = dict[str, Any](request_context.model_settings or {})
        # With "auto", Pydantic AI continues only from a response whose prior history is
        # unchanged (its history digest), so a rewrite starts a new chain by itself, and the
        # first response after it records the digest the next request continues from. A
        # concrete response id would carry the server's old history past the rewrite.
        if settings.get("openai_previous_response_id") != "auto":
            settings["openai_previous_response_id"] = None
        # A server-owned conversation cannot forget removed/reordered messages. Keep it
        # disabled for the rest of this run once native history has been rewritten.
        # Explicit None also overrides defaults on the native Model itself.
        settings["openai_conversation_id"] = None
        cache_key = settings.get("openai_prompt_cache_key")
        if directive.cache_key is not None and isinstance(cache_key, str) and cache_key:
            settings["openai_prompt_cache_key"] = rebase_history_cache_key(
                directive.cache_key,
                cache_key,
            )
        request_context.model_settings = cast("ModelSettings", settings)
        return request_context

    @classmethod
    def get_serialization_name(cls) -> None:
        return None


def reject_conflicting_history_capabilities(capabilities: object | None) -> None:
    if capabilities is None:
        return
    if not isinstance(capabilities, (list, tuple)):
        raise TypeError("Pydantic AI capabilities must be a list or tuple.")
    conflicting = [
        capability
        for capability in capabilities
        if isinstance(capability, ProcessHistory)
        and not isinstance(capability, PydanticArtifactHistoryCapability)
    ]
    if conflicting:
        names = ", ".join(type(capability).__name__ for capability in conflicting)
        raise HistoryProcessingError(
            "history_processor cannot be combined with another Pydantic ProcessHistory "
            f"capability ({names}); compose that logic inside the Kedi callback instead"
        )


def _model_id(request_context: ModelRequestContext) -> str | None:
    if isinstance(request_context.model_id, str):
        return request_context.model_id
    for attribute in ("model_name", "model_id"):
        value = getattr(request_context.model, attribute, None)
        if isinstance(value, str):
            return value
    return None


class _NoHistoryProcessing(AbstractCapability[Any]):
    """The history processing of a run with no history to process: a realtime session's."""


_NO_HISTORY_PROCESSING = _NoHistoryProcessing()
