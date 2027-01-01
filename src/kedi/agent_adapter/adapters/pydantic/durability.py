"""The Pydantic AI side of the private durability seam (:mod:`kedi._durability`)."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from kedi import _durability
from kedi.agent_adapter.adapters.pydantic.approval_gate import names_another_tool
from kedi.agent_adapter.tools.specs import ToolSpec


class DurableModel(WrapperModel):
    """Hands each model generation to the durability hook.

    It is the innermost wrapper, so Kedi's request admission (``BudgetedModel``), retries and
    fallbacks stay outside it: a replayed request is admitted and counted like a sent one.
    """

    def __init__(self, wrapped: Model, hook: _durability._Hook, asked: str) -> None:
        super().__init__(wrapped)
        self.hook = hook
        self.asked = asked
        """The run's model. ``wrapped`` may be a fallback that serves a request instead."""

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        request = _durability._ModelRequest(
            "pydantic",
            "agent",
            _durability._frames(),
            {
                "messages": messages,
                "settings": model_settings,
                "parameters": model_request_parameters,
            },
            self.asked,
        )
        return await self.hook.model_request(
            request,
            lambda: super(DurableModel, self).request(
                messages, model_settings, model_request_parameters
            ),
        )

    @asynccontextmanager
    async def request_stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any]:
        raise NotImplementedError("a streamed agent request cannot pass the durability hook yet")
        yield  # pragma: no cover - makes this an async generator


@dataclass
class KediDurabilityCapability(AbstractCapability[Any]):
    """Hands each agent-mode model generation and tool call to the durability hook.

    Kedi adds it to a run only while a hook is installed, and the run keeps that hook.
    """

    hook: _durability._Hook
    spec_of: Callable[[str], ToolSpec | None]
    """The scoped tool named so, for its declared risk and whether it is a Kedi procedure."""
    model: str
    """The model the run was started on, as its requests name it."""

    def get_wrapper_model(self, model: Model) -> Model | None:
        if isinstance(model, DurableModel):
            return None
        return DurableModel(model, self.hook, self.model)

    async def wrap_tool_execute(
        self, ctx: Any, *, call: Any, tool_def: Any, args: Any, handler: Any
    ) -> Any:
        if names_another_tool(ctx, call):
            return await handler(args)  # the tool it names has a call of its own
        spec = self.spec_of(tool_def.name)
        tool_call = _durability._ToolCall(
            "pydantic",
            "agent",
            _durability._frames(),
            tool_def.name,
            args,
            call.tool_call_id,
            spec.risk if spec is not None else None,
            procedure=spec is not None and spec.proc is not None,
            settled=ctx.tool_call_approved,
            fn=spec.fn if spec is not None else None,
        )
        return await self.hook.tool_call(tool_call, lambda: handler(args))
