"""An MCP server has one session for a whole run, on every framework."""

from __future__ import annotations

import asyncio
import os
import re
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from anyio import ClosedResourceError
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from mcp.shared.exceptions import McpError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kedi.agent_adapter.adapters import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.adapters.langchain.mcp import mcp_tools
from kedi.agent_adapter.approvals.policy import ApprovalPolicy
from kedi.agent_profile import AgentProfile
from kedi.agent_profile.mcp import McpServerSpec
from tests.langchain_mcp import serve_langchain_mcp

SERVER = Path(__file__).parent / "files" / "mcp_counter_server.py"
PROFILE = AgentProfile(
    mcp_servers=(McpServerSpec(command=sys.executable, args=(str(SERVER),)),),
    approval=ApprovalPolicy.allow(),
)


def scripted(kind: str, *calls: str) -> tuple[Any, list[str]]:
    """An adapter whose model calls the tools one after the other, and what they answered."""
    results: list[str] = []
    if kind == "pydantic":

        def answer(messages: Any, info: Any) -> ModelResponse:
            results.extend(
                str(getattr(part, "content", ""))
                for part in messages[-1].parts
                if part.part_kind in ("tool-return", "retry-prompt")
            )
            if len(results) < len(calls):
                return ModelResponse([ToolCallPart(calls[len(results)], {})])
            return ModelResponse([TextPart("done")])

        return PydanticAdapter(FunctionModel(answer)), results

    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if messages[-1].type == "tool":
                results.append(str(messages[-1].content))
            return super()._generate(messages, *args, **kwargs)

    asked = [
        AIMessage("", tool_calls=[{"name": name, "args": {}, "id": f"call-{index}"}])
        for index, name in enumerate(calls)
    ]
    return LangChainAdapter(Model(responses=[*asked, AIMessage("done")])), results


def alive(process: str) -> bool:
    try:
        os.kill(int(process), 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("kind", ["pydantic", "langchain"])
def test_a_server_keeps_its_state_through_a_run(kind: str) -> None:
    processes = []
    for _ in range(2):
        adapter, results = scripted(kind, "count", "count")
        with adapter.profile_override(PROFILE):
            assert asyncio.run(adapter.invoke(prompt="Count twice.")) == "done"
        counted = [re.findall(r"call (\d+) of process (\d+)", result)[0] for result in results]
        assert [number for number, _ in counted] == ["1", "2"]
        processes.append({process for _, process in counted})
    # The next run connects anew, and no server outlives its run.
    first, second = processes
    assert len(first) == len(second) == 1 and first != second
    assert not alive(*first) and not alive(*second)


@pytest.mark.parametrize(
    ("kind", "error"), [("pydantic", ClosedResourceError), ("langchain", McpError)]
)
def test_a_server_that_ends_in_a_run_ends_the_run(kind: str, error: type[Exception]) -> None:
    adapter, results = scripted(kind, "count", "leave", "count")
    with adapter.profile_override(PROFILE), pytest.raises(error):
        asyncio.run(asyncio.wait_for(adapter.invoke(prompt="Go on."), 20))
    assert "call 1 of process" in results[0]


def test_an_error_of_the_run_keeps_its_type_and_closes_the_server() -> None:
    async def scenario() -> str:
        async with mcp_tools(PROFILE, adapter_shortname="langchain") as tools:
            count = next(tool for tool in tools if tool.name == "count")
            counted.append(str(await count.ainvoke({})))
            raise LookupError("the run failed")

    counted: list[str] = []
    with pytest.raises(LookupError, match="the run failed"):
        asyncio.run(scenario())
    assert not alive(re.findall(r"process (\d+)", counted[0])[0])


def test_the_servers_of_a_run_start_together(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> list[str]:
        both = asyncio.Barrier(2)

        async def load(name: str, config: dict[str, Any]) -> list[Any]:
            await asyncio.wait_for(both.wait(), 2)
            return [StructuredTool.from_function(lambda: name, name=name, description=name)]

        serve_langchain_mcp(monkeypatch, load)
        profile = AgentProfile(
            mcp_servers=(McpServerSpec(command="reader"), McpServerSpec(command="writer"))
        )
        async with mcp_tools(profile, adapter_shortname="langchain") as tools:
            return [tool.name for tool in tools]

    assert asyncio.run(scenario()) == ["kedi_mcp_0", "kedi_mcp_1"]


def test_a_session_that_fails_to_close_leaves_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = []

    class Client:
        def __init__(self, configs: dict[str, Any]) -> None:
            pass

        @asynccontextmanager
        async def session(self, name: str) -> AsyncGenerator[None, None]:
            yield None
            closed.append(name)
            raise RuntimeError("the server is gone")

    async def load(name: str, config: dict[str, Any]) -> list[Any]:
        return []

    serve_langchain_mcp(monkeypatch, load)
    monkeypatch.setattr("langchain_mcp_adapters.client.MultiServerMCPClient", Client)
    adapter, _ = scripted("langchain")
    with adapter.profile_override(PROFILE):
        assert asyncio.run(adapter.invoke(prompt="Hello.")) == "done"
    assert closed == ["kedi_mcp_0"]
