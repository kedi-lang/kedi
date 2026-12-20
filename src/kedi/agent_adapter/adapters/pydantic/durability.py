"""The Pydantic AI side of the private durability seam (:mod:`kedi._durability`)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai.capabilities.abstract import AbstractCapability

from kedi import _durability


@dataclass
class KediDurabilityCapability(AbstractCapability[Any]):
    """Hands each agent-mode model request and tool call to the durability hook.

    Kedi adds it to a run only while a hook is installed, and the run keeps that hook.
    """

    hook: _durability._Hook
    risk_of: Callable[[str], str | None]

    async def wrap_model_request(self, ctx: Any, *, request_context: Any, handler: Any) -> Any:
        request = _durability._ModelRequest(
            "pydantic",
            "agent",
            _durability._frames(),
            {
                "messages": request_context.messages,
                "settings": request_context.model_settings,
                "parameters": request_context.model_request_parameters,
            },
        )
        return await self.hook.model_request(request, lambda: handler(request_context))

    async def wrap_tool_execute(
        self, ctx: Any, *, call: Any, tool_def: Any, args: Any, handler: Any
    ) -> Any:
        tool_call = _durability._ToolCall(
            "pydantic",
            _durability._frames(),
            tool_def.name,
            args,
            call.tool_call_id,
            self.risk_of(tool_def.name),
        )
        return await self.hook.tool_call(tool_call, lambda: handler(args))
