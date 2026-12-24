"""How a typed answer is asked of a Pydantic AI model: in the output mode Pydantic AI picks, but
a map never through Claude's native structured output.

That output closes every object of the schema (Anthropic's SDK rewrites it so): a map such as
``dict[str, int]`` becomes an empty object, and the model can only answer ``{}``. Pydantic AI
picks it for the Claude models that think by default. Such an answer is asked through the output
tool, whose parameters reach the model as they are.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.tools import RunContext

from kedi.agent_adapter.output_schema import map_field
from kedi.agent_adapter.prefix_cache import pydantic_provider_cache_policy

_SERVES_CLAUDE = frozenset({"anthropic", "bedrock"})


def keep_maps(model: Model, parameters: ModelRequestParameters) -> ModelRequestParameters:
    """``parameters``, with the output tool as their mode when the answer holds a map and
    ``model`` may be a Claude model."""

    output = parameters.output_object
    if (
        output is None
        or pydantic_provider_cache_policy(model).provider not in _SERVES_CLAUDE
        or map_field(output.json_schema) is None
    ):
        return parameters
    return parameters.with_default_output_mode("tool")


class MapAnswers(AbstractCapability[Any]):
    """Ask each attempt's model for an answer that holds a map in a mode that keeps it."""

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        request_context.model_request_parameters = keep_maps(
            request_context.model, request_context.model_request_parameters
        )
        return request_context
