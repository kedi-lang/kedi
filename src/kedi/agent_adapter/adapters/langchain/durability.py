"""The LangChain side of the private durability seam (:mod:`kedi._durability`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from langchain.agents.middleware import AgentMiddleware

from kedi import _durability
from kedi.agent_adapter.tools.specs import ToolSpec


class KediDurabilityMiddleware(AgentMiddleware):
    """Hands each agent-mode model call and tool call to the durability hook.

    Kedi adds it to a run only while a hook is installed, as the innermost middleware, so its
    retries and fallbacks stay outside a recorded call.
    """

    def __init__(
        self,
        hook: _durability._Hook,
        spec_of: Callable[[str], ToolSpec | None],
        model: str,
        asked: Mapping[str, Any],
    ) -> None:
        """``model`` and ``asked``: :meth:`LangChainAdapter._hook_model` for the run."""
        super().__init__()
        self._hook = hook
        self._spec_of = spec_of
        self._model = model
        self._asked = asked

    def _model_request(self, request: Any) -> _durability._ModelRequest:
        return _durability._ModelRequest(
            "langchain",
            "agent",
            _durability._frames(),
            {"request": request, **self._asked},
            self._model,
        )

    def _tool_call(self, request: Any) -> _durability._ToolCall:
        call = request.tool_call
        spec = self._spec_of(call["name"])
        return _durability._ToolCall(
            "langchain",
            "agent",
            _durability._frames(),
            call["name"],
            call.get("args", {}),
            call.get("id"),
            spec.risk if spec is not None else None,
            procedure=spec is not None and spec.proc is not None,
            fn=spec.fn if spec is not None else None,
        )

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        return self._hook.model_request_sync(self._model_request(request), lambda: handler(request))

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        return await self._hook.model_request(
            self._model_request(request), lambda: handler(request)
        )

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        return self._hook.tool_call_sync(self._tool_call(request), lambda: handler(request))

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        return await self._hook.tool_call(self._tool_call(request), lambda: handler(request))
