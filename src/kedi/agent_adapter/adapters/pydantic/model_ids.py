"""A model selected by its ID is built from that ID, so Kedi sets it up."""

from __future__ import annotations

from typing import Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.settings import merge_model_settings
from pydantic_ai.tools import RunContext

from .compat import set_up_model_from_id


class ModelIdSetup(AbstractCapability[Any]):
    """Set up each attempt's model that was selected by its ID: no SDK retries, no storage.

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
            model = set_up_model_from_id(request_context.model)
            # The request's settings were put together before this model was set up.
            request_context.model_settings = merge_model_settings(
                model.settings, request_context.model_settings
            )
        return request_context
