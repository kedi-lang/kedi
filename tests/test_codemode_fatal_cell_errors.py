"""A fatal host error out of an ``execute_code`` cell ends the call on every adapter (#339).

Pydantic AI and LangChain raise it out of the tool. Claude Agent SDK and Codex App Server show
a tool's exception to the model as a failed call, so there the run is ended and the error
raised from it.
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import AbstractContextManager
from contextvars import copy_context
from pathlib import Path
from typing import Any, cast

import pytest

from kedi.agent_adapter.adapters import ClaudeAdapter, CodexAdapter
from kedi.agent_adapter.adapters.claude.fatal_errors import fatal_hook_errors, record_fatal_error
from kedi.agent_adapter.adapters.claude.hooks import _claude_post_tool_use_failure_hook
from kedi.agent_adapter.adapters.claude.tools import _claude_sdk_mcp_server
from kedi.agent_adapter.adapters.codex.app_server import CodexAppServerClient, CodexTurnResult
from kedi.agent_adapter.approvals.policy import ApprovalPolicy, ToolApprovalDenied
from kedi.agent_adapter.codemode import CodeModeExecutionError, CodeModeLimits
from kedi.agent_adapter.codemode.errors import CodeModeResultError
from kedi.agent_adapter.codemode.tool_specs import CodeModeToolSpecBridge
from kedi.agent_adapter.hooks.models import HookDeniedError
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import AgentProfile, CodeModeSettings
from kedi.errors import KediExecutionError
from kedi.run_budget import RunBudgetExceeded
from tests.test_agent_adapters import _install_fake_claude_sdk
from tests.test_codex_adapter import FAKE_APP_SERVER, _messages, _method

NO_ARGUMENTS = {"type": "object", "properties": {}, "additionalProperties": False}


def _oversized() -> list[int]:
    return list(range(200))


def _over_budget() -> None:
    raise RunBudgetExceeded("tool_attempt", 1, 2, 0)


def _stopped_by_kedi() -> None:
    raise KediExecutionError(message="the program stopped this call")


def _broken() -> None:
    raise ValueError("bad input")


def _hook_denied() -> None:
    raise HookDeniedError(event="pre_tool_use", reason="not now")


def _mutate() -> str:
    return "changed"


# The cell that raises each fatal host error, and what the error says.
FATAL = {
    "result": ("await oversized()", CodeModeResultError, "could not be delivered"),
    "budget": ("await over_budget()", RunBudgetExceeded, "budget exhausted"),
    "kedi": ("await stopped_by_kedi()", KediExecutionError, "the program stopped this call"),
}
FATAL_CASES = [pytest.param(*case, id=name) for name, case in FATAL.items()]
TOOLS = tuple(
    ToolSpec(fn=fn, name=fn.__name__.lstrip("_"), json_schema=NO_ARGUMENTS, risk="read_only")
    for fn in (_oversized, _over_budget, _stopped_by_kedi, _broken, _hook_denied)
) + (ToolSpec(fn=_mutate, name="mutate", json_schema=NO_ARGUMENTS, risk="mutating"),)
# A denial leaves the cell as a failed call the model can answer, on every adapter.
DENIALS = [
    pytest.param("await mutate()", ApprovalPolicy.deny(), ToolApprovalDenied, id="approval"),
    pytest.param("await hook_denied()", ApprovalPolicy.allow(), HookDeniedError, id="hook"),
]
SETTINGS = CodeModeSettings(
    preload_tools=tuple(tool.name for tool in TOOLS), max_tool_result_bytes=100
)


def _bridge(policy: ApprovalPolicy | None = None, **options: Any) -> CodeModeToolSpecBridge:
    return CodeModeToolSpecBridge(
        TOOLS,
        limits=CodeModeLimits(**SETTINGS.limit_values()),
        policies=(policy or ApprovalPolicy.allow(),),
        adapter_shortname="test",
        preload_tools=SETTINGS.preload_tools,
        **options,
    )


def _scoped(adapter: Any, policy: ApprovalPolicy | None = None) -> AbstractContextManager[Any]:
    """``adapter`` with CodeMode on and the tools above in scope."""
    from contextlib import ExitStack

    stack = ExitStack()
    stack.enter_context(
        adapter.profile_override(
            AgentProfile(approval=policy or ApprovalPolicy.allow(), codemode=SETTINGS)
        )
    )
    stack.enter_context(adapter.tool_scope(TOOLS))
    return stack


# ------------------------------------------------------------------------------ the bridge


@pytest.mark.parametrize(("cell", "error", "message"), FATAL_CASES)
def test_the_bridge_reports_a_fatal_host_error_and_raises_it(
    cell: str, error: type[Exception], message: str
) -> None:
    async def run() -> None:
        reported: list[Exception] = []
        bridge = _bridge(on_fatal_error=reported.append)
        try:
            with pytest.raises(error, match=message) as raised:
                await bridge.execute_code(code=cell)
            assert reported == [raised.value]
        finally:
            await bridge.close()

    asyncio.run(run())


def test_a_cell_cannot_swallow_a_fatal_host_error() -> None:
    async def run() -> None:
        reported: list[Exception] = []
        bridge = _bridge(on_fatal_error=reported.append)
        cell = "try:\n    await oversized()\nexcept Exception:\n    pass\n'went on'"
        try:
            with pytest.raises(CodeModeResultError, match="could not be delivered"):
                await bridge.execute_code(code=cell)
            assert len(reported) == 1
        finally:
            await bridge.close()

    asyncio.run(run())


def test_a_bridge_nobody_listens_to_raises_the_error_all_the_same() -> None:
    async def run() -> None:
        bridge = _bridge()
        try:
            with pytest.raises(CodeModeResultError, match="could not be delivered"):
                await bridge.execute_code(code="await oversized()")
        finally:
            await bridge.close()

    asyncio.run(run())


def test_the_bridge_does_not_report_an_error_the_model_can_correct() -> None:
    async def run() -> None:
        reported: list[Exception] = []
        bridge = _bridge(on_fatal_error=reported.append)
        try:
            with pytest.raises(CodeModeExecutionError, match="bad input"):
                await bridge.execute_code(code="await broken()")
            assert (await bridge.execute_code(code="1 / 0"))["error"].startswith("ZeroDivision")
            assert reported == []
        finally:
            await bridge.close()

    asyncio.run(run())


@pytest.mark.parametrize(("cell", "policy", "error"), DENIALS)
def test_the_bridge_does_not_report_a_denial(
    cell: str, policy: ApprovalPolicy, error: type[Exception]
) -> None:
    async def run() -> None:
        reported: list[Exception] = []
        bridge = _bridge(policy, on_fatal_error=reported.append)
        try:
            with pytest.raises(error):
                await bridge.execute_code(code=cell)
            assert reported == []
        finally:
            await bridge.close()

    asyncio.run(run())


# ------------------------------------------------------------------------- Claude Agent SDK


def _claude_cells(monkeypatch: pytest.MonkeyPatch, *cells: str) -> dict[str, Any]:
    """A Claude session that runs each cell and, like the real SDK, shows a tool's exception to
    the model as a failed call and goes on."""

    events = _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]
    events["failed_calls"] = []

    async def query(*, prompt: Any, options: Any) -> Any:
        tools = {tool.name: tool for tool in options.kwargs["mcp_servers"]["kedi"]["tools"]}
        for cell in cells:
            try:
                await tools["execute_code"]({"code": cell})
            except Exception as exc:
                events["failed_calls"].append(f"{type(exc).__name__}: {exc}")
            yield sdk.UserMessage(content=[])
        yield sdk.ResultMessage(result="the model went on")

    setattr(sdk, "query", query)
    return events


@pytest.mark.parametrize(("cell", "error", "message"), FATAL_CASES)
def test_claude_ends_the_call_on_a_fatal_cell_error(
    monkeypatch: pytest.MonkeyPatch, cell: str, error: type[Exception], message: str
) -> None:
    events = _claude_cells(monkeypatch, cell, "1 + 1")
    adapter = ClaudeAdapter()

    with _scoped(adapter), pytest.raises(error, match=message):
        adapter.invoke_sync(prompt="Use CodeMode.")
    # The session stopped at the failing cell: the model never ran the next one.
    assert len(events["failed_calls"]) == 1


def test_claude_shows_a_correctable_cell_error_to_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _claude_cells(monkeypatch, "await broken()", "1 + 1")
    adapter = ClaudeAdapter()

    with _scoped(adapter):
        assert adapter.invoke_sync(prompt="Use CodeMode.") == "the model went on"
    assert events["failed_calls"] == ["CodeModeExecutionError: ValueError: bad input"]


def test_the_real_claude_sdk_server_answers_the_model_and_the_hooks_stop_the_session() -> None:
    """The SDK's own MCP server turns the exception into an ``isError`` result, so recording
    it is what ends the session: every later hook stops it, and the query raises it."""

    sdk = pytest.importorskip("claude_agent_sdk")
    from mcp import types

    async def run() -> None:
        bridge = _bridge(on_fatal_error=record_fatal_error)
        server = _claude_sdk_mcp_server(sdk, bridge.control_tools)["instance"]
        call_tool = server.request_handlers[types.CallToolRequest]
        after_failure = _claude_post_tool_use_failure_hook(tools=bridge.control_tools)
        try:
            with pytest.raises(CodeModeResultError, match="could not be delivered"):
                with fatal_hook_errors():
                    answered = await call_tool(
                        types.CallToolRequest(
                            method="tools/call",
                            params=types.CallToolRequestParams(
                                name="execute_code", arguments={"code": "await oversized()"}
                            ),
                        )
                    )
                    assert answered.root.isError is True
                    assert "could not be delivered" in answered.root.content[0].text
                    stop = await after_failure(
                        {
                            "hook_event_name": "PostToolUseFailure",
                            "tool_name": "mcp__kedi__execute_code",
                            "tool_input": {"code": "await oversized()"},
                            "error": answered.root.content[0].text,
                        },
                        "call_1",
                        None,
                    )
                    assert stop["continue_"] is False
                    assert "could not be delivered" in stop["stopReason"]
        finally:
            await bridge.close()

    asyncio.run(run())


@pytest.mark.parametrize(("cell", "policy", "error"), DENIALS)
def test_claude_shows_a_denied_cell_to_the_model(
    monkeypatch: pytest.MonkeyPatch, cell: str, policy: ApprovalPolicy, error: type[Exception]
) -> None:
    events = _claude_cells(monkeypatch, cell, "1 + 1")
    adapter = ClaudeAdapter()

    with _scoped(adapter, policy):
        assert adapter.invoke_sync(prompt="Use CodeMode.") == "the model went on"
    assert [call.split(":")[0] for call in events["failed_calls"]] == [error.__name__]


def test_a_fatal_error_outside_a_claude_session_is_left_to_its_raiser() -> None:
    record_fatal_error(RuntimeError("not recorded: no session is running"))


# ------------------------------------------------------------------------- Codex App Server


class _CodexCells:
    """Runs each cell through the turn's tools and, like the App Server, answers a tool's
    exception as a failed call and goes on until Kedi asks the turn to finish."""

    def __init__(self, *cells: str) -> None:
        self.cells = cells
        self.failed_calls: list[str] = []
        self.finished = False

    async def run_conversation_turn(self, **kwargs: Any) -> CodexTurnResult:
        return await self.run_stateless_turn(**kwargs)

    async def run_stateless_turn(self, **kwargs: Any) -> CodexTurnResult:
        finish_when = kwargs["finish_when"]
        for cell in self.cells:
            try:
                await kwargs["tools"]["execute_code"](code=cell)
            except Exception as exc:
                self.failed_calls.append(f"{type(exc).__name__}: {exc}")
            if finish_when is not None and finish_when():
                self.finished = True
                break
        kwargs["raise_fatal"]()
        return CodexTurnResult(text="the model went on", turn={}, finished=self.finished)

    def close(self) -> None:
        pass

    async def aclose(self) -> None:
        pass


def _codex(client: _CodexCells) -> CodexAdapter:
    return CodexAdapter(model="gpt-test", client=cast(CodexAppServerClient, client))


@pytest.mark.parametrize(("cell", "error", "message"), FATAL_CASES)
def test_codex_ends_the_call_on_a_fatal_cell_error(
    cell: str, error: type[Exception], message: str
) -> None:
    client = _CodexCells(cell, "1 + 1")
    adapter = _codex(client)

    with _scoped(adapter), pytest.raises(error, match=message):
        adapter.invoke_sync(prompt="Use CodeMode.")
    assert client.finished is True
    assert len(client.failed_calls) == 1


def test_codex_does_not_commit_a_conversation_turn_that_ended_on_a_fatal_cell_error() -> None:
    from kedi.agent_adapter.conversation import AdapterConversationContext

    client = _CodexCells("await oversized()")
    adapter = _codex(client)
    conversation = AdapterConversationContext()

    with (
        _scoped(adapter),
        adapter.conversation_scope(conversation),
        pytest.raises(CodeModeResultError, match="could not be delivered"),
    ):
        adapter.invoke_sync(prompt="Use CodeMode.")
    assert conversation.result_state == {}


def test_codex_shows_a_correctable_cell_error_to_the_model() -> None:
    client = _CodexCells("await broken()", "1 + 1")
    adapter = _codex(client)

    with _scoped(adapter):
        assert adapter.invoke_sync(prompt="Use CodeMode.") == "the model went on"
    assert client.finished is False
    assert client.failed_calls == ["CodeModeExecutionError: ValueError: bad input"]


def test_the_codex_client_answers_the_failed_cell_and_then_ends_the_turn(tmp_path: Path) -> None:
    log_path = tmp_path / "app-server.jsonl"
    reported: list[Exception] = []
    bridge = _bridge(on_fatal_error=reported.append)
    client = CodexAppServerClient(
        (sys.executable, str(FAKE_APP_SERVER)),
        env={"KEDI_CODEX_FAKE_LOG": str(log_path), "KEDI_CODEX_FAKE_HOLD_AFTER_TOOL": "1"},
        request_timeout=5,
    )
    try:
        result = client.run_stateless_turn_sync(
            thread_params={},
            turn_params={
                "input": [
                    {"type": "text", "text": 'tool:execute_code:{"code": "await oversized()"}'}
                ]
            },
            tools={"execute_code": bridge.execute_code},
            tool_context=copy_context(),
            turn_timeout=5,
            # As the adapter runs a plain CodeMode turn: an ended turn needs no final message.
            final_message_optional=False,
            finish_when=lambda: bool(reported),
        )
    finally:
        client.close()
        asyncio.run(bridge.close())

    assert result.finished is True
    assert isinstance(reported[0], CodeModeResultError)
    messages = _messages(log_path)
    # The failed call was answered before the interrupt, so the thread stays whole.
    assert len(_method(messages, "turn/start")) == 1
    assert len(_method(messages, "turn/interrupt")) == 1


@pytest.mark.parametrize(("cell", "policy", "error"), DENIALS)
def test_codex_shows_a_denied_cell_to_the_model(
    cell: str, policy: ApprovalPolicy, error: type[Exception]
) -> None:
    client = _CodexCells(cell, "1 + 1")
    adapter = _codex(client)

    with _scoped(adapter, policy):
        assert adapter.invoke_sync(prompt="Use CodeMode.") == "the model went on"
    assert client.finished is False
    assert [call.split(":")[0] for call in client.failed_calls] == [error.__name__]
