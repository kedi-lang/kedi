"""The tool a request to Claude defines when it offers none and its messages hold tool calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ToolCallPart
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.tools import RunContext, ToolDefinition

from kedi.agent_adapter.direct import NO_TOOL_DESCRIPTION, NO_TOOL_NAME

if TYPE_CHECKING:
    from pydantic_ai.settings import ModelSettings


def with_closed_tool(
    model: Model,
    messages: Sequence[ModelMessage],
    settings: Mapping[str, Any] | None,
    parameters: ModelRequestParameters,
) -> tuple[Mapping[str, Any] | None, ModelRequestParameters]:
    """A request's settings and parameters with a tool that may not be called, where it needs
    one: Claude's APIs refuse tool calls in the messages of a request without tools."""

    if (
        model.system not in {"anthropic", "bedrock"}
        or parameters.function_tools
        or parameters.native_tools
        or not any(isinstance(part, ToolCallPart) for each in messages for part in each.parts)
        # The model's own settings decide whether it is asked for its answer through a tool.
        or model.prepare_request(cast("ModelSettings", settings), parameters)[1].output_tools
    ):
        return settings, parameters
    tool = ToolDefinition(name=NO_TOOL_NAME, description=NO_TOOL_DESCRIPTION)
    return {**(settings or {}), "tool_choice": "none"}, replace(parameters, function_tools=[tool])


class ClosedTool(AbstractCapability[Any]):
    """An agent without tools goes on after turns that called some."""

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        settings, parameters = with_closed_tool(
            request_context.model,
            request_context.messages,
            request_context.model_settings,
            request_context.model_request_parameters,
        )
        if parameters is request_context.model_request_parameters:
            return request_context
        return replace(
            request_context,
            model_request_parameters=parameters,
            model_settings=cast("ModelSettings", settings),
        )
