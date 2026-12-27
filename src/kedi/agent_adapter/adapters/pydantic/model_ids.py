"""A model selected by its ID is built from that ID, so Kedi's request retries own its retries."""

from __future__ import annotations

from typing import Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext

from kedi.agent_adapter.models import without_sdk_retries


class ModelIdRetries(AbstractCapability[Any]):
    """Turn off the SDK's own retries on each attempt's model that was selected by its ID.

    Pydantic AI builds such a model from the ID (`> model:`, `> fallback:`, a model string), and
    Kedi's request retries own its retries (docs/MODEL_REQUEST_RETRIES.md). A model the caller
    gives as an object is selected without an ID and keeps its own policy.
    """

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        # Each attempt, also one a fallback moved to a candidate it names by ID, before the
        # serving wrappers (a request budget's among them) check the model.
        if request_context.model_id is not None:
            without_sdk_retries(request_context.model)
        return request_context
