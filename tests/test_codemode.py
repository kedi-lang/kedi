from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import time
from dataclasses import replace
from typing import Any, cast

import pytest
from mcp.server.fastmcp import FastMCP
from pydantic_ai.capabilities import MCP
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    InstructionPart,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext, Tool, ToolDenied
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, ToolsetTool
from pydantic_ai.usage import RunUsage

import kedi.agent_adapter.codemode.pydantic as pydantic_codemode_module
from kedi.agent_adapter.adapters.pydantic import (
    PydanticAdapter,
    pydantic_toolset_from_specs,
)
from kedi.agent_adapter.adapters.pydantic.compat import (
    PydanticAICompatibilityError,
    build_nested_tool_manager,
)
from kedi.agent_adapter.approvals.policy import ApprovalDecision, ApprovalPolicy, ApprovalRequest
from kedi.agent_adapter.codemode import (
    CODEMODE_INSTRUCTIONS,
    CodeModeBoundaryError,
    CodeModeCatalog,
    CodeModeCatalogError,
    CodeModeCursorError,
    CodeModeExecutionError,
    CodeModeHydrationError,
    CodeModeLimits,
    CodeModeSession,
    CodeModeTool,
)
from kedi.agent_adapter.codemode.core import _name_score, _SequentialDispatchGate
from kedi.agent_adapter.codemode.pydantic import PydanticCodeModeToolset
from kedi.agent_adapter.execution import run_in_worker
from kedi.agent_adapter.tools.execution import with_artifact_result
from kedi.agent_adapter.tools.scope import artifact_admission_scope, current_required_tool_calls
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import AgentProfile, CodeModeSettings
from kedi.artifacts import ArtifactManager, ArtifactPolicy
from kedi.lang import compile_program, parse_program
from tests.telemetry_helpers import installed_recording_backend


def _integer_tool(name: str, *, sequential: bool = False) -> CodeModeTool:
    return CodeModeTool(
        name=name,
        description=f"Return a value from {name}.",
        parameters_json_schema={
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        sequential=sequential,
    )


async def _unused_model(
    _messages: list[ModelMessage],
    _info: AgentInfo,
) -> ModelResponse:
    return ModelResponse(parts=[TextPart("unused")])


def _run_context() -> RunContext[Any]:
    return RunContext(
        deps=None,
        model=FunctionModel(_unused_model),
        usage=RunUsage(),
    )


class _StubToolset(AbstractToolset[Any]):
    def __init__(
        self,
        *,
        tools: dict[str, ToolsetTool[Any]] | None = None,
        instructions: str | InstructionPart | list[str | InstructionPart] | None = None,
        next_step: AbstractToolset[Any] | None = None,
        result: Any = None,
    ) -> None:
        self._tools = tools or {}
        self._instructions = instructions
        self.next_step = next_step
        self.result = result

    @property
    def id(self) -> str | None:
        return "stub"

    async def for_run_step(self, ctx: RunContext[Any]) -> AbstractToolset[Any]:
        del ctx
        return self.next_step or self

    async def get_instructions(
        self,
        ctx: RunContext[Any],
    ) -> str | InstructionPart | list[str | InstructionPart] | None:
        del ctx
        return self._instructions

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        del ctx
        return self._tools

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        del name, tool_args, ctx, tool
        return self.result


def _signed_cursor(catalog: CodeModeCatalog, payload: dict[str, Any]) -> str:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    signature = hmac.new(catalog._secret, body, hashlib.sha256).digest()[:16]
    return base64.urlsafe_b64encode(body + signature).decode().rstrip("=")


def test_codemode_catalog_paginates_and_binds_cursors_to_snapshot() -> None:
    session = CodeModeSession(CodeModeLimits(default_search_limit=2))
    session.update_tools([_integer_tool(name) for name in ("alpha", "beta", "gamma")])

    first = session.search_tools()
    assert first["tool_names"] == ["alpha", "beta"]
    assert first["next_cursor"] is not None
    assert session.search_tools(cursor=first["next_cursor"])["tool_names"] == ["gamma"]

    with pytest.raises(CodeModeCursorError, match="another search query"):
        session.search_tools(query="alpha", cursor=first["next_cursor"])

    cursor = first["next_cursor"]
    session.update_tools([_integer_tool(name) for name in ("alpha", "delta")])
    with pytest.raises(CodeModeCursorError, match="stale tool catalog"):
        session.search_tools(cursor=cursor)


def test_codemode_catalog_validates_limits_and_authenticated_cursor_fields() -> None:
    catalog = CodeModeCatalog([_integer_tool(name) for name in ("alpha", "beta")])
    first = catalog.search(
        query=None,
        limit=1,
        cursor=None,
        default_limit=1,
        max_limit=10,
    )

    with pytest.raises(CodeModeCursorError, match="another page size"):
        catalog.search(
            query=None,
            limit=2,
            cursor=first["next_cursor"],
            default_limit=1,
            max_limit=10,
        )
    for invalid_limit in (True, "1", 0, 11):
        with pytest.raises(CodeModeCursorError, match="limit"):
            catalog.search(
                query=None,
                limit=invalid_limit,  # type: ignore[arg-type]
                cursor=None,
                default_limit=1,
                max_limit=10,
            )

    cursor = first["next_cursor"]
    assert isinstance(cursor, str)
    midpoint = len(cursor) // 2
    replacement = "A" if cursor[midpoint] != "A" else "B"
    with pytest.raises(CodeModeCursorError, match="Invalid CodeMode search cursor"):
        catalog.search(
            query=None,
            limit=None,
            cursor=f"{cursor[:midpoint]}{replacement}{cursor[midpoint + 1 :]}",
            default_limit=1,
            max_limit=10,
        )

    base = {"version": catalog.version, "query": "", "limit": 1, "offset": 1}
    malformed = (
        {**base, "query": 1},
        {**base, "limit": "1"},
        {**base, "offset": -1},
        {"version": catalog.version},
    )
    for payload in malformed:
        with pytest.raises(CodeModeCursorError, match="Invalid CodeMode search cursor"):
            catalog.search(
                query=None,
                limit=None,
                cursor=_signed_cursor(catalog, payload),
                default_limit=1,
                max_limit=10,
            )


def test_codemode_catalog_search_ranking_and_python_aliases_are_deterministic() -> None:
    tools = [
        _integer_tool("read"),
        _integer_tool("read_file"),
        _integer_tool("filesystem_read_file"),
        _integer_tool("breadth"),
        _integer_tool("other"),
    ]
    catalog = CodeModeCatalog(tools)

    assert catalog.search(query="read", limit=10, cursor=None, default_limit=10, max_limit=10)[
        "tool_names"
    ] == ["read", "filesystem_read_file", "read_file", "breadth"]
    assert catalog.search(query="read file", limit=10, cursor=None, default_limit=10, max_limit=10)[
        "tool_names"
    ] == ["read_file", "filesystem_read_file", "breadth", "read"]
    assert catalog.search(query="file read", limit=10, cursor=None, default_limit=10, max_limit=10)[
        "tool_names"
    ] == ["filesystem_read_file", "read_file", "breadth", "read"]
    assert catalog.search(query="", limit=10, cursor=None, default_limit=10, max_limit=10)[
        "tool_names"
    ] == sorted(tool.name for tool in tools)
    assert CodeModeTool("123-tool", None, {}).callable_name == "_123_tool"
    assert CodeModeTool("class", None, {}).callable_name == "class_"
    assert CodeModeTool("type", None, {}).callable_name == "type_"
    assert CodeModeTool("print", None, {}).callable_name == "print_"
    assert CodeModeTool("asyncio", None, {}).callable_name == "asyncio_"
    assert catalog.search(query="rea", limit=10, cursor=None, default_limit=10, max_limit=10)[
        "tool_names"
    ][:2] == ["read", "read_file"]
    assert _name_score("read", "") == 1


def test_codemode_catalog_rejects_reserved_and_ambiguous_names() -> None:
    with pytest.raises(CodeModeCatalogError, match="reserved"):
        CodeModeCatalog([_integer_tool("execute_code")])
    with pytest.raises(CodeModeCatalogError, match="same Python callable name"):
        CodeModeCatalog([_integer_tool("mcp.read"), _integer_tool("mcp-read")])
    with pytest.raises(CodeModeCatalogError, match="cannot be empty"):
        CodeModeTool("", None, {})
    with pytest.raises(CodeModeCatalogError, match="Duplicate"):
        CodeModeCatalog([_integer_tool("same"), _integer_tool("same")])


def test_codemode_hydration_is_exact_and_exposes_callable_alias() -> None:
    session = CodeModeSession()
    session.update_tools([_integer_tool("mcp__files__read")])

    schema = session.get_tool_schema(tool_names=["mcp__files__read"])
    assert schema["tools"][0]["callable_name"] == "mcp__files__read"
    assert session.hydrated_names == {"mcp__files__read"}
    with pytest.raises(CodeModeHydrationError, match="Unknown CodeMode tool"):
        session.get_tool_schema(tool_names=["missing"])
    with pytest.raises(CodeModeHydrationError, match="duplicate"):
        session.get_tool_schema(tool_names=["mcp__files__read", "mcp__files__read"])


def test_codemode_preload_is_atomic_and_restart_preserves_hydration() -> None:
    async def run() -> None:
        session = CodeModeSession(CodeModeLimits(max_hydrated_tools=1))
        session.update_tools([_integer_tool("lookup"), _integer_tool("other")])

        payload = session.preload_tools(tool_names=["lookup", "lookup"])
        assert len(payload["tools"]) == 1
        assert payload["tools"][0]["callable_name"] == "lookup"
        assert session.hydrated_names == {"lookup"}
        with pytest.raises(CodeModeHydrationError, match="Unknown"):
            session.preload_tools(tool_names=["missing"])
        with pytest.raises(CodeModeHydrationError, match="at most 1"):
            session.preload_tools(tool_names=["other"])
        assert session.hydrated_names == {"lookup"}

        calls = 0

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            nonlocal calls
            calls += 1
            assert name == "lookup"
            return arguments["value"]

        assert (
            await session.execute_code(
                code="await lookup(value=7)",
                invoke=invoke,
                restart=True,
            )
            == 7
        )
        assert calls == 1
        await session.close()

    asyncio.run(run())


def test_codemode_preload_deduplication_preserves_first_occurrence_order() -> None:
    session = CodeModeSession(CodeModeLimits(max_hydrated_tools=2))
    session.update_tools([_integer_tool("alpha"), _integer_tool("beta")])
    payload = session.preload_tools(tool_names=["beta", "alpha", "beta", "alpha"])
    assert [tool["name"] for tool in payload["tools"]] == ["beta", "alpha"]
    assert session.hydrated_names == {"alpha", "beta"}


def test_native_pydantic_codemode_deduplicates_preloads_before_model_request() -> None:
    from pydantic_ai import Agent

    from kedi.agent_adapter.codemode.pydantic import PydanticCodeModeCapability

    model_calls = 0

    def lookup(value: str) -> str:
        raise AssertionError("Preloading must not execute tools")

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        assert isinstance(info.instructions, str)
        assert info.instructions.count('"name":"lookup"') == 1
        return ModelResponse(parts=[TextPart("ready")])

    agent = Agent(
        FunctionModel(respond),
        tools=[lookup],
        capabilities=[
            PydanticCodeModeCapability(
                limits=CodeModeLimits(max_hydrated_tools=1),
                preload_tools=("lookup", "lookup"),
            )
        ],
    )
    assert agent.run_sync("No tool execution required.").output == "ready"
    assert model_calls == 1


def test_codemode_bounds_discovery_payloads_and_validates_limits() -> None:
    with pytest.raises(ValueError, match="default_search_limit"):
        CodeModeLimits(default_search_limit=2, max_search_limit=1)
    with pytest.raises(ValueError, match="must be positive"):
        CodeModeLimits(max_code_chars=0)
    with pytest.raises(ValueError, match="request_timeout"):
        CodeModeLimits(request_timeout=0)

    session = CodeModeSession(CodeModeLimits(max_discovery_result_bytes=100))
    session.update_tools(
        [
            CodeModeTool(
                name="large_schema",
                description="x" * 200,
                parameters_json_schema={"type": "object", "properties": {}},
            )
        ]
    )
    with pytest.raises(CodeModeBoundaryError, match="get_tool_schema"):
        session.get_tool_schema(tool_names=["large_schema"])
    assert session.hydrated_names == set()

    hydration = CodeModeSession(CodeModeLimits(max_hydrated_tools=1))
    hydration.update_tools([_integer_tool("first"), _integer_tool("second")])
    hydration.get_tool_schema(tool_names=["first"])
    with pytest.raises(CodeModeHydrationError, match="at most 1"):
        hydration.get_tool_schema(tool_names=["second"])
    assert hydration.catalog.tools.keys() == {"first", "second"}


def test_codemode_executes_hydrated_tools_and_preserves_state() -> None:
    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("math.double")])
        session.get_tool_schema(tool_names=["math.double"])

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            assert name == "math.double"
            return arguments["value"] * 2

        first = await session.execute_code(
            code="base = await math_double(value=4)\nbase",
            invoke=invoke,
        )
        second = await session.execute_code(code="base + 1", invoke=invoke)
        assert (first, second) == (8, 9)

        assert await session.execute_code(code="base", invoke=invoke, restart=True) == {
            "output": "",
            "error": "NameError: name 'base' is not defined",
        }
        await session.close()

    asyncio.run(run())


def test_codemode_replaces_session_after_worker_timeout() -> None:
    async def run() -> None:
        session = CodeModeSession(CodeModeLimits(request_timeout=0.5))

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            raise AssertionError("No host tool should be invoked")

        try:
            assert await session.execute_code(code="previous = 7\nprevious", invoke=invoke) == 7
            result = await session.execute_code(code="while True:\n    pass", invoke=invoke)
            assert "error" in result
            assert session._monty_session is None
            assert await session.execute_code(code="2 + 3", invoke=invoke) == 5
            missing = await session.execute_code(code="previous", invoke=invoke)
            assert "NameError" in missing["error"]
        finally:
            await session.close()

    asyncio.run(run())


def test_codemode_restarts_after_a_delivered_value_ends_the_worker() -> None:
    """A result that pushes the worker over its memory limit ends it; the session restarts."""

    async def run() -> None:
        rows = [{"id": i, "customer": "c-000123", "status": "open"} for i in range(40_000)]
        session = CodeModeSession(
            CodeModeLimits(
                max_memory_bytes=32 * 1024 * 1024,
                max_tool_result_bytes=8_000_000,
                max_total_tool_result_bytes=8_000_000,
            )
        )
        session.update_tools([_integer_tool("fetch_rows")])
        session.get_tool_schema(tool_names=["fetch_rows"])

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            return rows

        try:
            assert await session.execute_code(code="kept = 41", invoke=invoke) is None
            ended = await session.execute_code(
                code="rows = await fetch_rows(value=1)\nlen(rows)", invoke=invoke
            )
            assert ended["error"].startswith("MemoryError: ")
            # The note is a sentence of its own after the error.
            assert ended["error"].endswith(
                ". The sandbox restarted, so the variables of earlier cells are gone. These calls "
                "already ran in this execution: fetch_rows(value=1); do not repeat them unless that "
                "is intended."
            )
            assert await session.execute_code(code="kept", invoke=invoke) == {
                "output": "",
                "error": "NameError: name 'kept' is not defined",
            }
            assert await session.execute_code(code="1 + 1", invoke=invoke) == 2
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("big = [0] * 100_000_000", "MemoryError: memory limit exceeded"),
        ("n = 0\nwhile True:\n    n += 1", "TimeoutError: feed time limit exceeded"),
    ],
)
def test_codemode_restarts_after_a_script_stops_at_a_resource_limit(code: str, error: str) -> None:
    """Monty stops such a script mid-operation and does not vouch for its heap afterwards."""

    async def run() -> None:
        session = CodeModeSession(
            CodeModeLimits(max_memory_bytes=8 * 1024 * 1024, max_feed_seconds=0.5)
        )

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            raise AssertionError("No host tool should be invoked")

        try:
            assert await session.execute_code(code="kept = 41", invoke=invoke) is None
            stopped = await session.execute_code(code=code, invoke=invoke)
            assert stopped["error"].startswith(error)
            assert stopped["error"].endswith(
                "The sandbox restarted, so the variables of earlier cells are gone."
            )
            assert "NameError" in (await session.execute_code(code="kept", invoke=invoke))["error"]
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("missing", "NameError: name 'missing' is not defined"),
        ("1 +", "Expected an expression"),
        ("1 + 'a'", "TypeError"),
        ("1 / 0", "ZeroDivisionError"),
        ("raise MemoryError('mine')", "MemoryError: mine"),
        ("raise TimeoutError('mine')", "TimeoutError: mine"),
        # Code that names a limit has not been stopped by one.
        ("raise MemoryError('memory limit exceeded')", "MemoryError: memory limit exceeded"),
        ("raise TimeoutError('time limit exceeded')", "TimeoutError: time limit exceeded"),
    ],
)
def test_codemode_keeps_the_sandbox_after_an_ordinary_error(code: str, error: str) -> None:
    async def run() -> None:
        session = CodeModeSession()

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            raise AssertionError("No host tool should be invoked")

        try:
            assert await session.execute_code(code="kept = 41", invoke=invoke) is None
            failed = await session.execute_code(code=code, invoke=invoke)
            assert failed["error"].startswith(error)
            assert "restarted" not in failed["error"]
            assert await session.execute_code(code="kept", invoke=invoke) == 41
        finally:
            await session.close()

    asyncio.run(run())


def test_codemode_keeps_the_sandbox_when_a_tool_fails_naming_a_limit() -> None:
    """A tool's own timeout is a failed call, whatever its message says (#359)."""

    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("fetch")])
        session.preload_tools(tool_names=["fetch"])

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            raise TimeoutError("upstream API rate limit exceeded")

        try:
            assert await session.execute_code(code="kept = 41", invoke=invoke) is None
            with pytest.raises(CodeModeExecutionError, match="rate limit exceeded") as failed:
                await session.execute_code(code="await fetch(value=1)", invoke=invoke)
            assert "restarted" not in str(failed.value)
            assert await session.execute_code(code="kept", invoke=invoke) == 41
        finally:
            await session.close()

    asyncio.run(run())


def test_codemode_restarts_when_montys_driver_gives_up() -> None:
    """Awaiting a coroutine that an earlier cell made ends the checkout with a bare error."""

    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("math.double")])
        session.get_tool_schema(tool_names=["math.double"])

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            return arguments["value"] * 2

        try:
            assert (
                await session.execute_code(
                    # Stored through a subscript, which the check before running allows.
                    code="kept = 41\nbox = {}\nbox['pending'] = math_double(value=4)",
                    invoke=invoke,
                )
                is None
            )
            given_up = await session.execute_code(code="await box['pending']", invoke=invoke)
            assert given_up["error"].startswith("RuntimeError: ")
            assert given_up["error"].endswith(
                "The sandbox restarted, so the variables of earlier cells are gone."
            )
            assert "NameError" in (await session.execute_code(code="kept", invoke=invoke))["error"]
        finally:
            await session.close()

    asyncio.run(run())


def test_codemode_raises_an_error_of_its_own_machinery() -> None:
    """A bare error that leaves the worker running is not the sandbox's: it is not a cell error."""

    class Broken:
        worker_pid = 1

        async def feed_run(self, code: str, **kwargs: Any) -> Any:
            raise RuntimeError("not Monty's")

    async def run() -> None:
        session = CodeModeSession()

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            raise AssertionError("No host tool should be invoked")

        async def broken() -> Any:
            return Broken()

        setattr(session, "_get_monty_session", broken)
        with pytest.raises(RuntimeError, match="not Monty's"):
            await session.execute_code(code="1", invoke=invoke)
        await session.close()

    asyncio.run(run())


def test_codemode_restart_waits_for_active_execution() -> None:
    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("slow")])
        session.get_tool_schema(tool_names=["slow"])
        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[int] = []

        async def invoke(_name: str, arguments: dict[str, Any]) -> int:
            calls.append(arguments["value"])
            started.set()
            await release.wait()
            return arguments["value"]

        tasks: list[asyncio.Task[Any]] = []
        try:
            tasks.append(
                asyncio.create_task(
                    session.execute_code(
                        code="previous = await slow(value=7)\nprevious", invoke=invoke
                    )
                )
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            tasks.append(
                asyncio.create_task(session.execute_code(code="42", invoke=invoke, restart=True))
            )
            await asyncio.sleep(0)
            release.set()

            assert await asyncio.wait_for(asyncio.gather(*tasks), timeout=5) == [7, 42]
            assert calls == [7]
            assert session.hydrated_names == frozenset({"slow"})
            assert await session.execute_code(code="previous", invoke=invoke) == {
                "output": "",
                "error": "NameError: name 'previous' is not defined",
            }
        finally:
            release.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await session.close()

    asyncio.run(run())


def test_codemode_chains_dependent_tools_and_bounds_parallel_fanout() -> None:
    async def run() -> None:
        session = CodeModeSession(CodeModeLimits(max_nested_calls=8, max_concurrent_calls=2))
        session.update_tools(
            [
                CodeModeTool(
                    name="find_user",
                    description="Find a user by name.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                        "additionalProperties": False,
                    },
                ),
                CodeModeTool(
                    name="list_orders",
                    description="List orders for a user.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {"user_id": {"type": "integer"}},
                        "required": ["user_id"],
                        "additionalProperties": False,
                    },
                ),
                CodeModeTool(
                    name="order_total",
                    description="Return the total for an order.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {"order_id": {"type": "integer"}},
                        "required": ["order_id"],
                        "additionalProperties": False,
                    },
                ),
            ]
        )
        session.get_tool_schema(tool_names=["find_user", "list_orders", "order_total"])
        calls: list[tuple[str, dict[str, Any]]] = []
        active_totals = 0
        max_active_totals = 0

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            nonlocal active_totals, max_active_totals
            calls.append((name, arguments))
            if name == "find_user":
                assert arguments == {"name": "Ada"}
                return {"id": 7, "name": "Ada"}
            if name == "list_orders":
                assert arguments == {"user_id": 7}
                return [{"id": order_id} for order_id in (11, 12, 13, 14)]
            assert name == "order_total"
            active_totals += 1
            max_active_totals = max(max_active_totals, active_totals)
            await asyncio.sleep(0.01)
            active_totals -= 1
            return arguments["order_id"] * 10

        summary = await session.execute_code(
            code=(
                "import asyncio\n"
                'user = await find_user(name="Ada")\n'
                'orders = await list_orders(user_id=user["id"])\n'
                "totals = await asyncio.gather(\n"
                '    order_total(order_id=orders[0]["id"]),\n'
                '    order_total(order_id=orders[1]["id"]),\n'
                '    order_total(order_id=orders[2]["id"]),\n'
                '    order_total(order_id=orders[3]["id"]),\n'
                ")\n"
                'summary = {"user": user["name"], "count": len(totals), "total": sum(totals)}\n'
                "summary"
            ),
            invoke=invoke,
        )

        assert summary == {"user": "Ada", "count": 4, "total": 500}
        assert [name for name, _arguments in calls[:2]] == ["find_user", "list_orders"]
        assert sorted(
            arguments["order_id"] for name, arguments in calls if name == "order_total"
        ) == [
            11,
            12,
            13,
            14,
        ]
        assert max_active_totals == 2

        calls_before_reuse = len(calls)
        assert await session.execute_code(code='summary["total"]', invoke=invoke) == 500
        assert len(calls) == calls_before_reuse
        await session.close()

    asyncio.run(run())


def test_codemode_rejects_unhydrated_and_non_json_tool_results() -> None:
    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("lookup")])

        async def invoke(_name: str, _arguments: dict[str, Any]) -> Any:
            return object()

        with pytest.raises(CodeModeHydrationError, match="Hydrate"):
            await session.execute_code(code="await lookup(value=1)", invoke=invoke)
        session.get_tool_schema(tool_names=["lookup"])
        with pytest.raises(CodeModeExecutionError, match="JSON-compatible"):
            await session.execute_code(code="await lookup(value=1)", invoke=invoke)
        await session.close()

    asyncio.run(run())


def test_codemode_tools_named_like_builtins_keep_both_reachable() -> None:
    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("type"), _integer_tool("len")])
        calls: list[tuple[str, dict[str, Any]]] = []

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            calls.append((name, arguments))
            return arguments["value"] * 10

        # The builtins are not mistaken for unhydrated tools.
        assert await session.execute_code(code="type(5).__name__", invoke=invoke) == "int"
        schema = session.get_tool_schema(tool_names=["type", "len"])
        assert [tool["callable_name"] for tool in schema["tools"]] == ["type_", "len_"]
        result = await session.execute_code(
            code="[await type_(value=1), await len_(value=2), type(5).__name__, len('ab')]",
            invoke=invoke,
        )
        assert result == [10, 20, "int", 2]
        assert calls == [("type", {"value": 1}), ("len", {"value": 2})]
        await session.close()

    asyncio.run(run())
    with pytest.raises(CodeModeCatalogError, match="same Python callable name"):
        CodeModeCatalog([_integer_tool("type"), _integer_tool("type_")])
    assert "`type` becomes `type_`" in CODEMODE_INSTRUCTIONS


@pytest.mark.parametrize(
    ("code", "line"),
    [
        ("lookup(value=1)", 1),
        ("x = 1\nlookup(value=1)['value']", 2),
        ("lookup(value=1).value", 1),
        ("print(lookup(value=1))", 1),
        ("str(object=lookup(value=1))", 1),
        ("for item in lookup(value=1):\n    pass", 1),
        ("[item for item in lookup(value=1)]", 1),
        ("if lookup(value=1):\n    pass", 1),
        ("lookup(value=1) + 1", 1),
        ("f'{lookup(value=1)}'", 1),
        # Kept only in names the cell never reads: no later cell can await it (#359).
        ("pending = lookup(value=1)", 1),
        ("x = 1\npending: int = lookup(value=1)", 2),
        ("first, *rest = [lookup(value=1)]", 1),
        ("rows = [lookup(value=v) for v in [1, 2]]", 1),
    ],
)
def test_codemode_rejects_unawaited_tool_calls_before_dispatch(code: str, line: int) -> None:
    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("lookup")])
        session.get_tool_schema(tool_names=["lookup"])

        async def invoke(_name: str, _arguments: dict[str, Any]) -> Any:
            raise AssertionError("no tool may run when a call is not awaited")

        with pytest.raises(CodeModeExecutionError) as caught:
            await session.execute_code(code=code, invoke=invoke)
        message = str(caught.value)
        assert f"used without await: lookup on line {line}." in message
        assert "Write `result = await lookup(...)`" in message
        assert message.endswith("Nothing was executed.")
        await session.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "code",
    [
        "pending = lookup(value=2)\nawait pending",
        "import asyncio\nsum(await asyncio.gather(lookup(value=1), lookup(value=1)))",
        "import asyncio\nsum(await asyncio.gather(*[lookup(value=v) for v in [1, 1]]))",
        "from asyncio import gather\nsum(await gather(lookup(value=1), lookup(value=1)))",
    ],
)
def test_codemode_allows_tool_calls_awaited_later(code: str) -> None:
    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("lookup")])
        session.get_tool_schema(tool_names=["lookup"])

        async def invoke(_name: str, arguments: dict[str, Any]) -> Any:
            return arguments["value"]

        assert await session.execute_code(code=code, invoke=invoke) == 2
        await session.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "code, fixed, said",
    [
        # A call starts where the code makes it: this cell fails before it awaits any.
        (
            "import asyncio\nawait asyncio.gather(fix(value=-1), fix(value=-2), "
            "return_exceptions=True)",
            {-1, -2},
            "gather() does not yet support keyword arguments. These were cancelled while they "
            "ran, and may have done their work: fix(value=-1), fix(value=-2).",
        ),
        (
            "done = await fix(value=1)\nlate = fix(value=-2)\n1 / 0\nawait late",
            {1, -2},
            "ZeroDivisionError: division by zero. These calls already ran in this execution: "
            "fix(value=1); do not repeat them unless that is intended. These were cancelled while "
            "they ran, and may have done their work: fix(value=-2).",
        ),
        (
            "for n in range(100):\n    await fix(value=n)\n{}['none']",
            {*range(100)},
            "KeyError: none. These calls already ran in this execution: fix (100 calls); do not "
            "repeat them unless that is intended.",
        ),
        ("1 / 0\nawait fix(value=1)", set(), "ZeroDivisionError: division by zero"),
    ],
    ids=["cut", "ran and cut", "many", "none"],
)
def test_the_error_of_a_cell_names_the_calls_that_ran(
    code: str, fixed: set[int], said: str
) -> None:
    async def run() -> None:
        session = CodeModeSession(limits=CodeModeLimits(max_nested_calls=100))
        session.update_tools([_integer_tool("fix")])
        session.get_tool_schema(tool_names=["fix"])
        found: set[int] = set()

        def fix(value: int) -> str:
            time.sleep(0.2 if value < 0 else 0)
            found.add(value)
            return "fixed"

        async def invoke(_name: str, arguments: dict[str, Any]) -> Any:
            return await run_in_worker(fix, **arguments)

        result = await session.execute_code(code=code, invoke=invoke)
        assert result["error"].endswith(said)
        assert found == fixed
        await session.close()

    asyncio.run(run())


def test_a_failed_tool_call_names_the_calls_that_ran_before_it() -> None:
    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("reserve"), _integer_tool("pay")])
        session.get_tool_schema(tool_names=["reserve", "pay"])

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            if name == "pay":
                raise ValueError("the card was refused")
            return arguments["value"]

        with pytest.raises(CodeModeExecutionError) as failed:
            await session.execute_code(
                code="await reserve(value=1)\nawait pay(value=1)", invoke=invoke
            )
        assert str(failed.value).endswith(
            "the card was refused. These calls already ran in this execution: reserve(value=1); do "
            "not repeat them unless that is intended."
        )
        await session.close()

    asyncio.run(run())


def test_codemode_coroutine_errors_name_the_calls_that_already_ran() -> None:
    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("lookup")])
        session.get_tool_schema(tool_names=["lookup"])
        calls = 0

        async def invoke(_name: str, arguments: dict[str, Any]) -> Any:
            nonlocal calls
            calls += 1
            return arguments["value"]

        result = await session.execute_code(
            code="pending = lookup(value=1)\npending['value']",
            invoke=invoke,
        )
        assert calls == 1
        assert result["error"].startswith("TypeError: 'coroutine' object is not subscriptable. ")
        assert result["error"].endswith(
            "Tool functions are async; call them with `await`. These calls already ran in "
            "this execution: lookup(value=1); do not repeat them unless that is intended."
        )

        # A coroutine of the code's own makes no claim about tools.
        result = await session.execute_code(
            code="async def local():\n    return 1\nlocal()['value']",
            invoke=invoke,
        )
        assert result["error"].endswith(
            "is not subscriptable. Tool functions are async; call them with `await`."
        )
        await session.close()

    asyncio.run(run())


def test_codemode_bounds_calls_and_serializes_sequential_tools() -> None:
    async def run() -> None:
        session = CodeModeSession(CodeModeLimits(max_nested_calls=2, max_concurrent_calls=4))
        session.update_tools([_integer_tool("first", sequential=True), _integer_tool("second")])
        session.get_tool_schema(tool_names=["first", "second"])
        active = 0
        max_active = 0

        async def invoke(_name: str, arguments: dict[str, Any]) -> Any:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.01)
            active -= 1
            return arguments["value"]

        result = await session.execute_code(
            code=(
                "import asyncio\n"
                "values = await asyncio.gather(first(value=1), second(value=2))\n"
                "sum(values)"
            ),
            invoke=invoke,
        )
        assert result == 3
        assert max_active == 1

        aliased = await session.execute_code(
            code=(
                "import asyncio\n"
                "indirect = first\n"
                "values = await asyncio.gather(indirect(value=3), indirect(value=4))\n"
                "sum(values)"
            ),
            invoke=invoke,
            restart=True,
        )
        assert aliased == 7
        assert max_active == 1

        active = 0
        max_active = 0
        unrelated = await session.execute_code(
            code=(
                "import asyncio\n"
                "values = await asyncio.gather(second(value=5), second(value=6))\n"
                "sum(values)"
            ),
            invoke=invoke,
            restart=True,
        )
        assert unrelated == 11
        assert max_active == 2

        with pytest.raises(CodeModeExecutionError, match="at most 2 nested calls"):
            await session.execute_code(
                code=("await first(value=1)\nawait first(value=2)\nawait first(value=3)"),
                invoke=invoke,
                restart=True,
            )
        await session.close()

    asyncio.run(run())


def test_codemode_sequential_gate_releases_cancelled_waiter() -> None:
    async def run() -> None:
        gate = _SequentialDispatchGate()
        parallel_entered = asyncio.Event()
        release_parallel = asyncio.Event()

        async def hold_parallel() -> None:
            async with gate.enter(sequential=False):
                parallel_entered.set()
                await release_parallel.wait()

        holder = asyncio.create_task(hold_parallel())
        await parallel_entered.wait()

        async def wait_exclusively() -> None:
            async with gate.enter(sequential=True):
                raise AssertionError("cancelled sequential waiter entered the gate")

        waiter = asyncio.create_task(wait_exclusively())
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        second_parallel_entered = False
        async with gate.enter(sequential=False):
            second_parallel_entered = True
        assert second_parallel_entered

        release_parallel.set()
        await holder

    asyncio.run(run())


def test_codemode_preserves_first_concurrent_host_error() -> None:
    async def run() -> None:
        session = CodeModeSession(CodeModeLimits(max_concurrent_calls=2))
        session.update_tools([_integer_tool("first"), _integer_tool("second")])
        session.get_tool_schema(tool_names=["first", "second"])
        arrived = 0
        release = asyncio.Event()

        async def invoke(name: str, _arguments: dict[str, Any]) -> Any:
            nonlocal arrived
            arrived += 1
            if arrived == 2:
                release.set()
            await release.wait()
            raise RuntimeError(f"{name} host failure")

        with pytest.raises(CodeModeExecutionError, match="host failure"):
            await session.execute_code(
                code=("import asyncio\nawait asyncio.gather(first(value=1), second(value=2))"),
                invoke=invoke,
            )
        assert arrived == 2
        await session.close()

    asyncio.run(run())


def test_codemode_bounds_code_arguments_and_nested_result_bytes() -> None:
    async def run() -> None:
        session = CodeModeSession(
            CodeModeLimits(
                max_code_chars=100,
                max_tool_result_bytes=6,
                max_total_tool_result_bytes=9,
            )
        )
        session.update_tools([_integer_tool("lookup")])
        session.get_tool_schema(tool_names=["lookup"])

        async def small(_name: str, _arguments: dict[str, Any]) -> Any:
            return "abc"

        with pytest.raises(CodeModeExecutionError, match="100 code characters"):
            await session.execute_code(code="x" * 101, invoke=small)
        with pytest.raises(CodeModeExecutionError, match="keyword arguments"):
            await session.execute_code(code="await lookup(1)", invoke=small)

        async def large(_name: str, _arguments: dict[str, Any]) -> Any:
            return "abcde"

        with pytest.raises(
            CodeModeExecutionError, match="per nested result; raise `max_tool_result_bytes`"
        ):
            await session.execute_code(
                code="await lookup(value=1)",
                invoke=large,
                restart=True,
            )

        async def huge(_name: str, _arguments: dict[str, Any]) -> Any:
            return "abcdefghij"

        with pytest.raises(
            CodeModeExecutionError,
            match="raise `max_tool_result_bytes`, and `max_total_tool_result_bytes` \\(9 bytes",
        ):
            await session.execute_code(code="await lookup(value=1)", invoke=huge, restart=True)
        with pytest.raises(
            CodeModeExecutionError,
            match="budget of 9 bytes per execution; raise `max_total_tool_result_bytes`",
        ):
            await session.execute_code(
                code="await lookup(value=1)\nawait lookup(value=2)",
                invoke=small,
                restart=True,
            )
        syntax_error = await session.execute_code(
            code="await lookup(",
            invoke=small,
            restart=True,
        )
        assert syntax_error["output"] == ""
        assert syntax_error["error"] == "unexpected EOF while parsing"
        await session.close()

    asyncio.run(run())


def test_codemode_returns_print_output_without_losing_expression_result() -> None:
    async def run() -> None:
        session = CodeModeSession()

        async def invoke(_name: str, _arguments: dict[str, Any]) -> Any:
            raise AssertionError("no host tool should be called")

        assert await session.execute_code(code="print('notice')\n42", invoke=invoke) == {
            "output": "notice",
            "result": 42,
        }
        assert await session.execute_code(code="print('notice')", invoke=invoke) == {
            "output": "notice"
        }
        await session.close()

    asyncio.run(run())


def test_codemode_returns_captured_output_separately_from_sandbox_error() -> None:
    async def run() -> None:
        session = CodeModeSession()

        async def invoke(_name: str, _arguments: dict[str, Any]) -> Any:
            raise AssertionError("no host tool should be called")

        result = await session.execute_code(
            code="print('loaded rows')\nmissing_value",
            invoke=invoke,
        )

        assert result == {
            "output": "loaded rows",
            "error": "NameError: name 'missing_value' is not defined",
        }
        await session.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("code", "kind"),
    [("int", "class"), ("{'kinds': [type(1), str]}", "class")],
)
def test_codemode_value_without_json_form_is_a_cell_error(code: str, kind: str) -> None:
    async def run() -> None:
        session = CodeModeSession()

        async def invoke(_name: str, _arguments: dict[str, Any]) -> Any:
            raise AssertionError("no host tool should be called")

        result = await session.execute_code(code=f"print('ran')\n{code}", invoke=invoke)

        assert result == {
            "output": "ran",
            "error": f"TypeError: the cell's value contains a {kind}, which has no JSON form; "
            "end the cell with plain data (str, int, float, bool, None, list, dict)",
        }
        assert await session.execute_code(code="2 + 3", invoke=invoke) == 5
        await session.close()

    asyncio.run(run())


def test_codemode_value_without_json_form_does_not_end_the_run() -> None:
    returns: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for message in messages:
            for part in getattr(message, "parts", []):
                if isinstance(part, ToolReturnPart) and part.tool_name == "execute_code":
                    returns.append(json.dumps(part.content))
        if not returns:
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": "int"})])
        return ModelResponse(parts=[TextPart("fixed")])

    rt = compile_program(
        parse_program("> codemode: enabled\n[reply] << Use execute_code.\n= `reply`\n"),
        agent=PydanticAdapter(FunctionModel(model)),
    )

    assert rt.run_main() == "fixed"
    assert "has no JSON form" in returns[0]


def test_codemode_direct_cancellation_cancels_active_host_call() -> None:
    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("slow")])
        session.get_tool_schema(tool_names=["slow"])
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def invoke(_name: str, _arguments: dict[str, Any]) -> Any:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        task = asyncio.create_task(session.execute_code(code="await slow(value=1)", invoke=invoke))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        await asyncio.wait_for(cancelled.wait(), timeout=5)
        await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("sequential", [False, True])
def test_codemode_cancellation_does_not_start_queued_tools(sequential: bool) -> None:
    async def run() -> None:
        session = CodeModeSession(CodeModeLimits(max_concurrent_calls=4))
        session.update_tools([_integer_tool("slow", sequential=sequential)])
        session.get_tool_schema(tool_names=["slow"])
        started: list[int] = []
        finished: list[int] = []
        ready = asyncio.Event()
        expected_active = 1 if sequential else 4

        async def invoke(_name: str, arguments: dict[str, Any]) -> Any:
            value = arguments["value"]
            started.append(value)
            if len(started) == expected_active:
                ready.set()
            try:
                await asyncio.Future()
            finally:
                finished.append(value)

        task = asyncio.create_task(
            session.execute_code(
                code="import asyncio\nawait asyncio.gather(*[slow(value=i) for i in range(16)])",
                invoke=invoke,
            )
        )
        try:
            await asyncio.wait_for(ready.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            assert await session.execute_code(code="6 * 7", invoke=invoke) == 42
            assert len(started) == expected_active
            assert sorted(finished) == sorted(started)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await session.close()

    asyncio.run(run())


def test_pydantic_codemode_hides_application_tools_and_executes_nested_call() -> None:
    seen_tools: list[list[str]] = []
    calls: list[tuple[int, int]] = []
    step = 0

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        seen_tools.append([tool.name for tool in info.function_tools])
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart("search_tools", {"limit": 10})])
        if step == 2:
            return ModelResponse(parts=[ToolCallPart("get_tool_schema", {"tool_names": ["add"]})])
        if step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "execute_code",
                        {"code": "value = await add(a=2, b=3)\nvalue * 2"},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("done")])

    def add(*, a: int, b: int) -> int:
        calls.append((a, b))
        return a + b

    adapter = PydanticAdapter(FunctionModel(respond), tools=[Tool(add)], codemode=True)
    with adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())):
        result = adapter.run_sync("Compute the value.")

    assert result.output == "done"
    assert calls == [(2, 3)]
    assert seen_tools == [["search_tools", "get_tool_schema", "execute_code"]] * 4


def test_pydantic_codemode_wrapper_preserves_lifecycle_instructions_and_native_tools() -> None:
    async def run() -> None:
        ctx = _run_context()
        function_toolset = FunctionToolset([Tool(lambda: "ok", name="native_search")])
        function_tools = await function_toolset.get_tools(ctx)
        native = replace(
            function_tools["native_search"],
            tool_def=replace(
                function_tools["native_search"].tool_def,
                tool_kind="tool-search",
            ),
        )
        replacement = _StubToolset(tools={"native_search": native})
        wrapped = _StubToolset(
            tools={"native_search": native},
            instructions=InstructionPart("upstream"),
            next_step=replacement,
            result="passthrough",
        )
        projected = PydanticCodeModeToolset(wrapped=wrapped)

        stepped = await projected.for_run_step(ctx)
        assert isinstance(stepped, PydanticCodeModeToolset)
        assert stepped is not projected
        assert stepped.wrapped is replacement
        assert stepped._session is projected._session
        instructions = await projected.get_instructions(ctx)
        assert isinstance(instructions, list)
        assert instructions[0] == InstructionPart("upstream")

        wrapped._instructions = ["one", InstructionPart("two")]
        instructions = await projected.get_instructions(ctx)
        assert isinstance(instructions, list)
        assert instructions[:2] == ["one", InstructionPart("two")]

        tools = await projected.get_tools(ctx)
        assert "native_search" in tools
        assert (
            await projected.call_tool("native_search", {}, ctx, tools["native_search"])
            == "passthrough"
        )
        await projected.__aenter__()
        assert await projected.__aexit__(None, None, None) is None

    asyncio.run(run())


def test_pydantic_codemode_preloads_schema_before_model_and_executes_once() -> None:
    calls = 0
    model_calls = 0

    def lookup_release(*, version: str) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return {"version": version}

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        if model_calls == 1:
            instructions = info.instructions
            assert isinstance(instructions, str)
            assert '"name":"lookup_release"' in instructions
            assert '"callable_name":"lookup_release"' in instructions
            assert '"version":{"type":"string"}' in instructions
            assert [tool.name for tool in info.function_tools] == [
                "search_tools",
                "get_tool_schema",
                "execute_code",
            ]
            assert calls == 0
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "execute_code",
                        {"code": 'await lookup_release(version="v1")'},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("done")])

    adapter = PydanticAdapter(
        FunctionModel(respond),
        tools=[Tool(lookup_release)],
        codemode=CodeModeSettings(preload_tools=("lookup_release",)),
    )
    with adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())):
        result = adapter.run_sync("Read the release.")

    assert result.output == "done"
    assert calls == 1
    assert model_calls == 2


def test_native_tool_requirements_preload_and_selective_retry_compose() -> None:
    class ReleaseClient:
        def __init__(self) -> None:
            self.calls = 0

        def fetch(self, version: str) -> str:
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("temporary release index failure")
            return f"release:{version}"

    client = ReleaseClient()
    model_calls = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        if model_calls == 1:
            instructions = info.instructions
            assert isinstance(instructions, str)
            assert '"name":"lookup_release"' in instructions
            assert '"version"' in instructions
            assert '"type":"string"' in instructions
            assert client.calls == 0
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "execute_code",
                        {"code": 'await lookup_release(version="v1")'},
                    )
                ]
            )

        tool_results = [
            part
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert tool_results
        assert "release:v1" in str(tool_results[-1].content)
        return ModelResponse(parts=[TextPart("Release v1 is available.")])

    source = """
> requires:
    tool_registration
    codemode
> approval: allow

@read_release(version: str) -> str:
    > tool:
        name: lookup_release
        description: Read one exact release version.
        risk: read_only
        retries: 1
        retry_on:
            TimeoutError
    = `release_client.fetch(version)`

> use: read_release
> codemode:
    preload_tools: lookup_release

[answer] << Read release v1 with the available tool.
= <answer>
"""
    adapter = PydanticAdapter(FunctionModel(respond))
    runtime = compile_program(
        parse_program(source),
        agent=adapter,
        runtime_globals={"release_client": client},
    )

    assert runtime.run_main() == "Release v1 is available."
    assert model_calls == 2
    assert client.calls == 2


def test_pydantic_codemode_unknown_preload_fails_before_model_request() -> None:
    model_calls = 0

    async def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        return ModelResponse(parts=[TextPart("unexpected")])

    adapter = PydanticAdapter(
        FunctionModel(respond),
        tools=[Tool(lambda: "ok", name="known")],
        codemode=CodeModeSettings(preload_tools=("missing",)),
    )
    with pytest.raises(UserError, match="Unknown CodeMode tool name"):
        adapter.run_sync("Do not call the model.")
    assert model_calls == 0


def test_pydantic_nested_tool_manager_reports_missing_private_contracts() -> None:
    ctx = _run_context()
    toolset = FunctionToolset()
    with pytest.raises(PydanticAICompatibilityError, match="did not attach a tool manager"):
        build_nested_tool_manager(ctx=ctx, toolset=toolset, tools={})

    ctx.tool_manager = cast(Any, object())
    with pytest.raises(PydanticAICompatibilityError, match="unsupported Agent tool layout"):
        build_nested_tool_manager(ctx=ctx, toolset=toolset, tools={})


def test_pydantic_codemode_reports_reserved_and_ambiguous_tool_names() -> None:
    async def run() -> None:
        ctx = _run_context()
        reserved_set = FunctionToolset([Tool(lambda: "x", name="search_tools")])
        reserved = PydanticCodeModeToolset(wrapped=reserved_set)
        with pytest.raises(UserError, match="reserves"):
            await reserved.get_tools(ctx)

        base = FunctionToolset([Tool(lambda: "x", name="source")])
        source = (await base.get_tools(ctx))["source"]
        ambiguous = _StubToolset(
            tools={
                "mcp.read": source,
                "mcp-read": replace(
                    source,
                    tool_def=replace(source.tool_def, name="mcp-read"),
                ),
            }
        )
        projected = PydanticCodeModeToolset(wrapped=ambiguous)
        with pytest.raises(UserError, match="same Python callable name"):
            await projected.get_tools(ctx)

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["approval_required", "denied"])
def test_pydantic_codemode_normalizes_unresolved_nested_call_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    class Manager:
        async def handle_call(
            self,
            _call: ToolCallPart,
            *,
            wrap_validation_errors: bool,
        ) -> Any:
            assert wrap_validation_errors is False
            if outcome == "approval_required":
                from pydantic_ai.exceptions import ApprovalRequired

                raise ApprovalRequired()
            return ToolDenied("policy rejected the call")

    async def run() -> None:
        ctx = _run_context()
        wrapped = FunctionToolset([Tool(lambda: "ok", name="target")])
        projected = PydanticCodeModeToolset(wrapped=wrapped)
        tools = await projected.get_tools(ctx)
        await projected.call_tool(
            "get_tool_schema",
            {"tool_names": ["target"]},
            ctx,
            tools["get_tool_schema"],
        )
        monkeypatch.setattr(
            pydantic_codemode_module,
            "build_nested_tool_manager",
            lambda **_kwargs: Manager(),
        )
        expected = "inline approval" if outcome == "approval_required" else "denied"
        with pytest.raises(ModelRetry, match=expected):
            await projected.call_tool(
                "execute_code",
                {"code": "await target()"},
                ctx,
                tools["execute_code"],
            )
        await projected._session.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("code", "artifacted"),
    [
        ("value = await large_result()\nlen(value)", False),
        ("await large_result()", True),
    ],
)
def test_pydantic_codemode_artifactizes_only_final_result(
    code: str,
    artifacted: bool,
) -> None:
    manager = ArtifactManager()
    policy = ArtifactPolicy(threshold_bytes=100)
    spec = with_artifact_result(
        ToolSpec(fn=lambda: "x" * 10_000, name="large_result"),
        manager=manager,
        policy=policy,
    )
    observed_results: list[Any] = []
    step = 0

    async def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart("get_tool_schema", {"tool_names": ["large_result"]})]
            )
        if step == 2:
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        observed_results.extend(
            part.content
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == "execute_code"
        )
        return ModelResponse(parts=[TextPart("done")])

    adapter = PydanticAdapter(FunctionModel(respond), codemode=True)
    try:
        with (
            artifact_admission_scope(manager=manager, policy=policy),
            adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())),
        ):
            result = adapter.run_sync(
                "Reduce the large result.",
                toolsets=[pydantic_toolset_from_specs([spec])],
            )

        assert result.output == "done"
        assert len(observed_results) == 1
        if artifacted:
            assert observed_results[0]["ref_id"] == "tool_call_result_1"
        else:
            assert observed_results[0] == 10_000
        tool_events = [
            event
            for event in manager.history.snapshot()
            if event.kind in {"tool_call", "tool_result"}
        ]
        assert [event.data["tool_name"] for event in tool_events] == [
            "execute_code",
            "execute_code",
        ]
        assert tool_events[-1].data["artifacted"] is artifacted
    finally:
        manager.close()


def test_pydantic_codemode_preserves_kedi_approval_edit() -> None:
    calls: list[str] = []
    approvals: list[ApprovalRequest] = []
    step = 0

    async def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart("get_tool_schema", {"tool_names": ["read_file"]})]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "execute_code",
                        {"code": "await read_file(path=' .env ')"},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("done")])

    def read_file(*, path: str) -> str:
        calls.append(path)
        return path

    def approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        return ApprovalDecision.edit({"path": " README.md "})

    spec = ToolSpec(
        fn=read_file,
        name="read_file",
        description="Read a project file.",
        json_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        risk="sensitive",
        argument_validator=lambda arguments: {"path": str(arguments["path"]).strip()},
    )
    adapter = PydanticAdapter(FunctionModel(respond), codemode=True)
    with adapter.profile_override(AgentProfile(approval=ApprovalPolicy.dynamic(approve))):
        result = adapter.run_sync(
            "Read the file.",
            toolsets=[pydantic_toolset_from_specs([spec])],
        )

    assert result.output == "done"
    assert calls == ["README.md"]
    assert approvals[0].arguments == {"path": ".env"}


def test_pydantic_codemode_preserves_denial_and_nested_tool_metadata() -> None:
    denied_calls = 0
    denial_step = 0

    async def deny_respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal denial_step
        denial_step += 1
        if denial_step == 1:
            return ModelResponse(
                parts=[ToolCallPart("get_tool_schema", {"tool_names": ["dangerous"]})]
            )
        if denial_step == 2:
            return ModelResponse(
                parts=[ToolCallPart("execute_code", {"code": "await dangerous()"})]
            )
        return ModelResponse(parts=[TextPart("denied safely")])

    def dangerous() -> str:
        nonlocal denied_calls
        denied_calls += 1
        return "unexpected"

    denied_adapter = PydanticAdapter(FunctionModel(deny_respond), codemode=True)
    with denied_adapter.profile_override(AgentProfile(approval=ApprovalPolicy.deny())):
        denied = denied_adapter.run_sync(
            "Do not run it.",
            toolsets=[
                pydantic_toolset_from_specs([ToolSpec(dangerous, "dangerous", risk="destructive")])
            ],
        )
    assert denied.output == "denied safely"
    assert denied_calls == 0

    metadata_step = 0
    observed: list[ToolReturnPart] = []

    async def metadata_respond(
        messages: list[ModelMessage],
        _info: AgentInfo,
    ) -> ModelResponse:
        nonlocal metadata_step
        metadata_step += 1
        if metadata_step == 1:
            return ModelResponse(
                parts=[ToolCallPart("get_tool_schema", {"tool_names": ["annotated"]})]
            )
        if metadata_step == 2:
            return ModelResponse(
                parts=[ToolCallPart("execute_code", {"code": "await annotated()"})]
            )
        observed.extend(
            part
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == "execute_code"
        )
        return ModelResponse(parts=[TextPart("metadata retained")])

    def annotated() -> ToolReturn:
        return ToolReturn(return_value={"value": 1}, metadata={"source": "nested"})

    metadata_adapter = PydanticAdapter(
        FunctionModel(metadata_respond),
        tools=[Tool(annotated)],
        codemode=True,
    )
    with metadata_adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())):
        result = metadata_adapter.run_sync("Keep metadata.")
    assert result.output == "metadata retained"
    nested_return = next(iter(observed[0].metadata["tool_returns"].values()))
    assert nested_return.metadata == {"source": "nested"}


def test_pydantic_codemode_rejects_multiple_artifact_boundaries() -> None:
    first_manager = ArtifactManager()
    second_manager = ArtifactManager()
    policy = ArtifactPolicy(threshold_bytes=1)
    first = with_artifact_result(
        ToolSpec(lambda: "first", "first"),
        manager=first_manager,
        policy=policy,
    )
    second = with_artifact_result(
        ToolSpec(lambda: "second", "second"),
        manager=second_manager,
        policy=policy,
    )

    async def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("unreachable")])

    adapter = PydanticAdapter(FunctionModel(respond), codemode=True)
    try:
        with (
            adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())),
            pytest.raises(UserError, match="multiple artifact result boundaries"),
        ):
            adapter.run_sync(
                "Reject split stores.",
                toolsets=[
                    pydantic_toolset_from_specs([first]),
                    pydantic_toolset_from_specs([second]),
                ],
            )
    finally:
        first_manager.close()
        second_manager.close()


def test_pydantic_codemode_satisfies_required_tool_tracking() -> None:
    calls = 0
    step = 0

    async def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart("get_tool_schema", {"tool_names": ["required_lookup"]})]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "execute_code",
                        {"code": "await required_lookup()"},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("verified")])

    def required_lookup() -> str:
        nonlocal calls
        calls += 1
        return "source"

    spec = ToolSpec(
        fn=required_lookup,
        name="required_lookup",
        metadata={"required_before_output": True},
    )
    adapter = PydanticAdapter(FunctionModel(respond), codemode=True, retries=2)
    with adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())):
        result = adapter.run_sync(
            "Use the required lookup.",
            toolsets=[pydantic_toolset_from_specs([spec])],
        )

    assert result.output == "verified"
    assert calls == 1
    assert current_required_tool_calls() is None


def test_pydantic_codemode_cancellation_unwinds_nested_tool() -> None:
    async def run() -> None:
        step = 0
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[ToolCallPart("get_tool_schema", {"tool_names": ["slow_tool"]})]
                )
            return ModelResponse(
                parts=[ToolCallPart("execute_code", {"code": "await slow_tool()"})]
            )

        async def slow_tool() -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
            return "unreachable"

        adapter = PydanticAdapter(FunctionModel(respond), codemode=True)

        async def execute() -> None:
            with adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())):
                await adapter.run(
                    "Start the slow tool.",
                    toolsets=[pydantic_toolset_from_specs([ToolSpec(slow_tool, "slow_tool")])],
                )

        task = asyncio.create_task(execute())
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        await asyncio.wait_for(cancelled.wait(), timeout=5)

    asyncio.run(run())


def test_pydantic_codemode_discovers_and_invokes_local_mcp_tool() -> None:
    server = FastMCP("kedi-codemode-test")

    @server.tool()
    def mcp_lookup(query: str) -> dict[str, str]:
        return {"query": query, "source": "mcp"}

    step = 0

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        assert [tool.name for tool in info.function_tools] == [
            "search_tools",
            "get_tool_schema",
            "execute_code",
        ]
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart("search_tools", {"query": "mcp"})])
        if step == 2:
            return ModelResponse(
                parts=[ToolCallPart("get_tool_schema", {"tool_names": ["mcp_lookup"]})]
            )
        if step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "execute_code",
                        {"code": ("item = await mcp_lookup(query='kedi')\nitem['source']")},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("done")])

    adapter = PydanticAdapter(FunctionModel(respond), codemode=True)
    with adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())):
        result = adapter.run_sync(
            "Use the MCP tool.",
            toolsets=[MCPToolset(server)],
        )

    assert result.output == "done"


def test_pydantic_codemode_rejects_duplicate_mcp_tool_names() -> None:
    first = FastMCP("first")
    second = FastMCP("second")

    @first.tool(name="shared_lookup")
    def first_lookup() -> str:
        return "first"

    @second.tool(name="shared_lookup")
    def second_lookup() -> str:
        return "second"

    async def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("unreachable")])

    adapter = PydanticAdapter(FunctionModel(respond), codemode=True)
    with (
        adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())),
        pytest.raises(UserError, match="name conflicts with existing tool"),
    ):
        adapter.run_sync(
            "Reject ambiguous tools.",
            toolsets=[MCPToolset(first), MCPToolset(second)],
        )


def test_pydantic_codemode_rejects_provider_native_mcp() -> None:
    async def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("unreachable")])

    adapter = PydanticAdapter(
        FunctionModel(respond),
        capabilities=[MCP("https://example.com/mcp", native=True, local=False)],
        codemode=True,
    )

    with pytest.raises(UserError, match="provider-native MCP"):
        adapter.run_sync("Do not bypass CodeMode.")


def test_pydantic_codemode_rejects_external_approval_resolution() -> None:
    adapter = PydanticAdapter(
        FunctionModel(_unused_model),
        codemode=True,
        approval_resolution="external",
    )
    with pytest.raises(ValueError, match="inline Kedi approval resolution"):
        adapter.run_sync("Approval must stay inline.")


def test_profile_codemode_directive_state_is_not_forwarded_to_model() -> None:
    observed: list[tuple[list[str], dict[str, Any]]] = []

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        observed.append(
            ([tool.name for tool in info.function_tools], dict(info.model_settings or {}))
        )
        return ModelResponse(parts=[TextPart("done")])

    adapter = PydanticAdapter(FunctionModel(respond), tools=[Tool(lambda: "unused", name="raw")])
    with adapter.profile_override(AgentProfile(codemode=True, settings={"temperature": 0.2})):
        result = adapter.run_sync("Inspect settings.")

    assert result.output == "done"
    assert observed == [(["search_tools", "get_tool_schema", "execute_code"], {"temperature": 0.2})]


def test_profile_codemode_limits_reach_pydantic_control_tools() -> None:
    search_result: dict[str, Any] | None = None
    step = 0

    async def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal search_result, step
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart("search_tools", {})])
        for message in messages:
            for part in message.parts:
                if isinstance(part, ToolReturnPart) and part.tool_name == "search_tools":
                    search_result = cast(dict[str, Any], part.content)
        return ModelResponse(parts=[TextPart("done")])

    adapter = PydanticAdapter(
        FunctionModel(respond),
        tools=[
            Tool(lambda: "alpha", name="alpha"),
            Tool(lambda: "beta", name="beta"),
        ],
    )
    profile = AgentProfile(
        approval=ApprovalPolicy.allow(),
        codemode=CodeModeSettings(default_search_limit=1),
    )
    with adapter.profile_override(profile):
        result = adapter.run_sync("Browse one tool.")

    assert result.output == "done"
    assert search_result is not None
    assert search_result["tool_names"] == ["alpha"]
    assert search_result["next_cursor"] is not None


def test_profile_codemode_disabled_overrides_adapter_default() -> None:
    observed: list[list[str]] = []

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        observed.append([tool.name for tool in info.function_tools])
        return ModelResponse(parts=[TextPart("done")])

    adapter = PydanticAdapter(
        FunctionModel(respond),
        tools=[Tool(lambda: "raw", name="raw")],
        codemode=True,
    )
    with adapter.profile_override(AgentProfile(codemode=False)):
        result = adapter.run_sync("Use the direct surface.")

    assert result.output == "done"
    assert observed == [["raw"]]


def test_codemode_boundary_error_is_a_codemode_execution_error() -> None:
    assert issubclass(CodeModeBoundaryError, CodeModeExecutionError)


def test_codemode_telemetry_is_payload_free() -> None:
    async def run() -> Any:
        session = CodeModeSession()
        session.update_tools([_integer_tool("echo")])
        session.search_tools(query="private search text")
        session.get_tool_schema(tool_names=["echo"])

        async def invoke(_name: str, arguments: dict[str, Any]) -> Any:
            return arguments["value"]

        try:
            return await session.execute_code(
                code="private_value = await echo(value=1)\nprivate_value",
                invoke=invoke,
            )
        finally:
            await session.close()

    with installed_recording_backend() as backend:
        assert asyncio.run(run()) == 1

    spans = {span.operation: span for span in backend.finished_spans}
    assert {"search_tools", "get_tool_schema", "execute_code"} <= spans.keys()
    assert spans["execute_code"].attributes["kedi.codemode.execute.nested_calls"] == 1
    rendered = repr(backend.finished_spans)
    assert "private search text" not in rendered
    assert "private_value" not in rendered
    assert {metric.name for metric in backend.metrics} >= {
        "kedi.codemode.operations",
        "kedi.codemode.duration",
    }


@pytest.mark.parametrize(
    "code",
    [
        "pending = lookup(value=1)\nawait pending",
        "box = {}\nbox['pending'] = lookup(value=1)",
        "(pending := lookup(value=1))",
        "x: [lookup(value=1)] = 1",
        "box = {}\nbox['a'], kept = lookup(value=1), lookup(value=1)",
        "import asyncio\nawait asyncio.gather(*[lookup(value=1)])",
    ],
)
def test_codemode_check_allows_coroutines_the_cell_may_still_await(code: str) -> None:
    session = CodeModeSession()
    session.update_tools([_integer_tool("lookup")])
    _, unawaited = session._scan_tool_calls(code)
    assert unawaited == []


def test_a_call_still_running_when_the_cell_ends_is_cancelled() -> None:
    """Monty starts a call the code never awaits; Kedi stops it and fails the cell (#359)."""

    async def run() -> None:
        session = CodeModeSession()
        session.update_tools([_integer_tool("lookup")])
        session.get_tool_schema(tool_names=["lookup"])
        log: list[str] = []

        async def invoke(_name: str, arguments: dict[str, Any]) -> Any:
            log.append("start")
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                log.append("cancelled")
                raise
            return arguments["value"]

        try:
            result = await session.execute_code(
                code="box = {}\nbox['pending'] = lookup(value=1)\n1", invoke=invoke
            )
            assert result["error"] == (
                "These tool calls were not awaited and had not returned when the cell ended, so "
                "Kedi cancelled them: lookup. Await each call in the cell that makes it. These were "
                "cancelled while they ran, and may have done their work: lookup(value=1)."
            )
            assert log == ["start", "cancelled"]
            assert not session._active_host_tasks
        finally:
            await session.close()

    asyncio.run(run())
