"""A stand-in for LangChain's MCP client, which only opens real transports."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest


def serve_langchain_mcp(
    monkeypatch: pytest.MonkeyPatch, load: Callable[[str, dict[str, Any]], Awaitable[list[Any]]]
) -> None:
    """Every server answers ``load(name, config)`` with its tools."""

    class Client:
        def __init__(self, configs: dict[str, dict[str, Any]]) -> None:
            self.configs = configs

        @asynccontextmanager
        async def session(self, name: str) -> AsyncGenerator[dict[str, Any], None]:
            yield self.configs[name]

    async def load_mcp_tools(session: dict[str, Any], *, server_name: str) -> list[Any]:
        return await load(server_name, session)

    monkeypatch.setattr("langchain_mcp_adapters.client.MultiServerMCPClient", Client)
    monkeypatch.setattr("langchain_mcp_adapters.tools.load_mcp_tools", load_mcp_tools)
