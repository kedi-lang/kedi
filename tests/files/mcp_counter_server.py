"""A stdio MCP server that keeps state between calls and can end in the middle of one."""

import os

from mcp.server.fastmcp import FastMCP

server = FastMCP("counter")
calls = 0


@server.tool()
def count() -> str:
    """Count the calls of this session."""
    global calls
    calls += 1
    return f"call {calls} of process {os.getpid()}"


@server.tool()
def leave() -> str:
    """End the server."""
    os._exit(1)


server.run()
