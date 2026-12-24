"""The tools of a profile's MCP servers in a LangChain run."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from typing import Any, cast

from kedi.agent_adapter.telemetry import mcp_initialization_span
from kedi.agent_profile import AgentProfile
from kedi.agent_profile.capabilities import capability_mcp_policy, mcp_server_identity

from .tools import _langchain_mcp_server_configs


@asynccontextmanager
async def mcp_tools(
    profile: AgentProfile, *, adapter_shortname: str
) -> AsyncGenerator[list[Any], None]:
    """Connect the profile's MCP servers for one run and give their tools.

    A server has one session for the whole run. The client's own way, a session per call, starts
    a stdio server anew each time, and a server that keeps state (a browser's page, an open
    transaction) has lost it by the next call.
    """

    servers = profile.mcp_servers
    if not servers:
        yield []
        return
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        raise ModuleNotFoundError(
            "LangChainAdapter MCP support requires langchain-mcp-adapters. "
            "Install with: uv add 'kedi[langchain]'"
        ) from exc
    client = MultiServerMCPClient(cast(Any, _langchain_mcp_server_configs(profile)))
    transports = {server.transport for server in servers}
    loading: list[asyncio.Future[list[Any]]] = []
    sessions: list[asyncio.Task[None]] = []
    run_ended = asyncio.Event()
    try:
        with mcp_initialization_span(
            adapter_shortname=adapter_shortname,
            server_name="langchain_mcp",
            transport=next(iter(transports)) if len(transports) == 1 else "mixed",
            server_count=len(servers),
        ) as active:
            for server in servers:
                capability_mcp_policy(profile, mcp_server_identity(server))
            for index in range(len(servers)):
                loading.append(asyncio.get_running_loop().create_future())
                session = _hold_session(client, f"kedi_mcp_{index}", loading[-1], run_ended)
                sessions.append(asyncio.create_task(session))
            tools: list[Any] = []
            for server, loaded in zip(servers, await asyncio.gather(*loading), strict=True):
                for tool in loaded:
                    metadata = getattr(tool, "metadata", None)
                    tool.metadata = {
                        **(dict(metadata) if isinstance(metadata, Mapping) else {}),
                        "kedi_origin": "mcp",
                        "kedi_mcp_server": mcp_server_identity(server),
                    }
                tools.extend(loaded)
            active.set_attribute("kedi.mcp.tool_count", len(tools))
            active.add_event("mcp tools discovered", {"kedi.mcp.tool_count": len(tools)})
        yield tools
    finally:
        run_ended.set()
        for loaded, session in zip(loading, sessions, strict=True):
            if loaded.cancelled() or not loaded.done():
                session.cancel()
        await asyncio.gather(*sessions, return_exceptions=True)


async def _hold_session(
    client: Any, name: str, loaded: asyncio.Future[list[Any]], run_ended: asyncio.Event
) -> None:
    """Open a server's session, load its tools, and close it when the run ends.

    The task that opens a session has to close it. With one for each, the servers start together,
    and an error of the run does not pass through their task groups, which would wrap it.
    """

    from langchain_mcp_adapters.tools import load_mcp_tools

    try:
        async with client.session(name) as session:
            loaded.set_result(await load_mcp_tools(session, server_name=name))
            await run_ended.wait()
    except Exception as error:  # noqa: BLE001 - the run gets it with the tools
        # Once those are loaded, the call that meets a broken session reports it.
        if not loaded.done():
            loaded.set_exception(error)


__all__ = ["mcp_tools"]
