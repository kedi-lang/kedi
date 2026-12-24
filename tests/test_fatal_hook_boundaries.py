from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from kedi.agent_adapter.adapters.claude import ClaudeAdapter
from kedi.agent_adapter.adapters.claude import hooks as claude_hooks
from kedi.agent_adapter.adapters.claude.fatal_errors import stop_session
from kedi.agent_adapter.adapters.langchain import middleware as langchain_middleware
from kedi.agent_adapter.approvals.policy import (
    ApprovalCancelled,
    ApprovalHandlerError,
    ApprovalPolicy,
    ToolApprovalDenied,
)
from kedi.agent_adapter.cancellation import RunCancelled
from kedi.agent_adapter.execution import RunDeadlineExceeded
from kedi.agent_adapter.hooks import HookDeniedError, HookExecutionError
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import AgentProfile
from kedi.errors import KediExecutionError
from kedi.run_budget import RunBudgetExceeded
from tests.test_agent_adapters import _install_fake_claude_sdk


@pytest.fixture(params=["hook", "handler", "approval", "budget", "deadline", "cancelled"])
def fatal_error(request: pytest.FixtureRequest) -> Exception:
    if request.param == "hook":
        return HookExecutionError(
            event="pre_tool_use", handler_name="check", cause=RuntimeError("hook failed")
        )
    if request.param == "handler":
        return ApprovalHandlerError(tool_name="write", cause=ValueError("no answer"))
    if request.param == "approval":
        return ApprovalCancelled("approval cancelled")
    if request.param == "deadline":
        return RunDeadlineExceeded("adapter execution deadline elapsed")
    if request.param == "cancelled":
        return RunCancelled("adapter execution was interrupted")
    return RunBudgetExceeded("request", 0, 0, 0)


def test_claude_fatal_hook_without_a_run_scope_raises_immediately(fatal_error: Exception) -> None:
    with pytest.raises(type(fatal_error)) as caught:
        stop_session(fatal_error)
    assert caught.value is fatal_error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        HookDeniedError(event="pre_tool_use", reason="blocked path"),
        ToolApprovalDenied("Tool 'write' was denied: static deny policy"),
        KediExecutionError(message="tool input could not be prepared"),
    ],
)
async def test_langchain_tool_refusals_reach_the_model_without_a_stack_trace(
    monkeypatch: pytest.MonkeyPatch, error: KediExecutionError
) -> None:
    async def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise error

    async def tool(_request: Any) -> Any:
        pytest.fail("A refused call must not run the tool")

    monkeypatch.setattr(langchain_middleware, "dispatch_pre_tool_use", refuse)
    middleware = langchain_middleware._langchain_approval_middleware(
        profile=AgentProfile.empty(), tools=()
    )
    message = await middleware.awrap_tool_call(
        SimpleNamespace(tool_call={"name": "write", "args": {}, "id": "call"}), tool
    )

    assert message.status == "error"
    assert message.content == error.message
    assert "Kedi stack trace" not in message.content


@pytest.mark.asyncio
async def test_langchain_pre_tool_fatal_error_escapes_without_running_tool(
    monkeypatch: pytest.MonkeyPatch, fatal_error: Exception
) -> None:
    async def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise fatal_error

    async def tool(_request: Any) -> Any:
        pytest.fail("A fatal pre-tool error must not run the tool")

    monkeypatch.setattr(langchain_middleware, "dispatch_pre_tool_use", fail)
    middleware = langchain_middleware._langchain_approval_middleware(
        profile=AgentProfile.empty(), tools=()
    )
    with pytest.raises(type(fatal_error)) as raised:
        await middleware.awrap_tool_call(
            SimpleNamespace(tool_call={"name": "write", "args": {}, "id": "call"}), tool
        )
    assert raised.value is fatal_error


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_fails", [False, True])
async def test_claude_fatal_hook_stops_native_run_and_preserves_original_error(
    monkeypatch: pytest.MonkeyPatch, fatal_error: Exception, transport_fails: bool
) -> None:
    _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]
    decisions: list[dict[str, Any]] = []
    attempts = 0

    async def fail(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        raise fatal_error

    async def query(*, prompt: str, options: Any) -> Any:
        if prompt == "fail":
            hook = options.kwargs["hooks"]["PreToolUse"][0].hooks[0]
            for index in range(2):
                decisions.append(
                    await hook({"tool_name": "Write", "tool_input": {}}, f"call-{index}", None)
                )
            if transport_fails:
                raise RuntimeError("Native run stopped")
        await asyncio.sleep(0)
        yield sdk.ResultMessage(result="ready")

    monkeypatch.setattr(claude_hooks, "dispatch_pre_tool_use", fail)
    monkeypatch.setattr(sdk, "query", query)
    adapter = ClaudeAdapter(model="test-model")
    failed, successful = await asyncio.gather(
        adapter.invoke(prompt="fail"), adapter.invoke(prompt="ok"), return_exceptions=True
    )
    assert failed is fatal_error
    assert successful == "ready"
    assert attempts == 1
    assert len(decisions) == 2
    assert all(decision["continue_"] is False for decision in decisions)
    assert all(decision["stopReason"] == str(fatal_error) for decision in decisions)


@pytest.mark.parametrize("kind", [None, "subagent"])
def test_claude_ends_the_run_with_a_tools_error_unless_it_is_a_childs(
    monkeypatch: pytest.MonkeyPatch, fatal_error: Exception, kind: str | None
) -> None:
    """A tool can ask a model itself, and that run can end like this one."""
    _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]
    answers: list[Any] = []

    async def query(*, prompt: Any, options: Any) -> Any:
        (write,) = options.kwargs["mcp_servers"]["kedi"]["tools"]
        try:
            answers.append(await write({}))
        except type(fatal_error) as error:
            answers.append(error)
        yield sdk.ResultMessage(result="the model went on")

    def write() -> None:
        raise fatal_error

    monkeypatch.setattr(sdk, "query", query)
    adapter = ClaudeAdapter(model="test-model")
    spec = ToolSpec(fn=write, name="write", json_schema={}, metadata={"kind": kind})
    with adapter.tool_scope((spec,)):
        if kind is None or isinstance(fatal_error, RunBudgetExceeded):
            with pytest.raises(type(fatal_error)) as caught:
                adapter.invoke_sync(prompt="Write it.")
            assert (caught.value, answers) == (fatal_error, [fatal_error])
        else:
            assert adapter.invoke_sync(prompt="Write it.") == "the model went on"
            assert answers[0]["is_error"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["post_tool_use", "post_tool_use_failure"])
async def test_claude_post_hook_failures_stop_the_native_run(
    monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]
    failure = HookExecutionError(event=event, handler_name="observe", cause=ValueError("failed"))

    async def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise failure

    async def query(*, prompt: str, options: Any) -> Any:
        native_event = "PostToolUse" if event == "post_tool_use" else "PostToolUseFailure"
        hook = options.kwargs["hooks"][native_event][0].hooks[0]
        result = await hook(
            {"tool_name": "Read", "tool_input": {}, "tool_response": "done"}, "call", None
        )
        assert result == {"continue_": False, "stopReason": str(failure)}
        yield sdk.ResultMessage(result="must not succeed")

    monkeypatch.setattr(claude_hooks, "dispatch_" + event, fail)
    monkeypatch.setattr(sdk, "query", query)
    adapter = ClaudeAdapter(model="test-model")
    adapter.on(event)(lambda _event: None)
    with pytest.raises(HookExecutionError) as raised:
        await adapter.invoke(prompt="Read")
    assert raised.value is failure


def _writer(adapter_name: str) -> tuple[Any, list[Any]]:
    """An adapter whose model calls ``write`` first, and the messages of each of its requests."""
    if adapter_name == "pydantic":
        from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
        from pydantic_ai.models.function import FunctionModel

        from kedi.agent_adapter import PydanticAdapter

        asked: list[Any] = []

        def respond(messages: list[Any], _info: Any) -> ModelResponse:
            asked.append(messages)
            call = ToolCallPart("write", {"path": "a"})
            return ModelResponse(parts=[call if len(asked) == 1 else TextPart("done")])

        return PydanticAdapter(FunctionModel(respond)), asked
    from langchain_core.messages import AIMessage

    from kedi.agent_adapter.adapters.langchain import LangChainAdapter
    from tests.test_langchain_branch_parity import ScriptedModel

    call = {"name": "write", "args": {"path": "a"}, "id": "call"}
    model = ScriptedModel(
        responses=[AIMessage(content="", tool_calls=[call]), AIMessage(content="done")]
    )
    return LangChainAdapter(model), model.seen


@pytest.mark.parametrize("adapter_name", ["pydantic", "langchain"])
def test_what_ends_the_run_inside_an_approval_handler_keeps_its_type(
    adapter_name: str, fatal_error: Exception
) -> None:
    """A handler can ask a model itself, and that request meets the run's budget or deadline."""

    def handler(_request: Any) -> Any:
        raise fatal_error

    adapter, asked = _writer(adapter_name)
    with (
        adapter.profile_override(AgentProfile(approval=ApprovalPolicy.dynamic(handler))),
        adapter.tool_scope((ToolSpec(fn=lambda path: path, name="write"),)),
        pytest.raises(type(fatal_error)) as caught,
    ):
        adapter.invoke_sync(prompt="Write it.")
    assert (caught.value, len(asked)) == (fatal_error, 1)


def _fails(_request: Any) -> Any:
    raise ValueError("no answer")


async def _says_nothing(_request: Any) -> Any:
    return None


@pytest.mark.parametrize(
    ("handler", "message"), [(_fails, "no answer"), (_says_nothing, "must return ApprovalDecision")]
)
@pytest.mark.parametrize("adapter_name", ["pydantic", "langchain"])
def test_an_approval_handler_that_does_not_decide_ends_the_run(
    adapter_name: str, handler: Any, message: str
) -> None:
    adapter, asked = _writer(adapter_name)
    written: list[str] = []

    def write(path: str) -> None:
        written.append(path)

    with (
        adapter.profile_override(AgentProfile(approval=ApprovalPolicy.dynamic(handler))),
        adapter.tool_scope((ToolSpec(fn=write, name="write"),)),
        pytest.raises(ApprovalHandlerError, match=message),
    ):
        adapter.invoke_sync(prompt="Write it.")
    assert (len(asked), written) == (1, [])


@pytest.mark.parametrize("adapter_name", ["pydantic", "langchain"])
def test_an_approval_handler_can_refuse_with_the_error_of_a_refusal(adapter_name: str) -> None:
    def refuses(_request: Any) -> Any:
        raise ToolApprovalDenied("not on a Friday")

    adapter, asked = _writer(adapter_name)
    with (
        adapter.profile_override(AgentProfile(approval=ApprovalPolicy.dynamic(refuses))),
        adapter.tool_scope((ToolSpec(fn=lambda path: path, name="write"),)),
    ):
        assert adapter.invoke_sync(prompt="Write it.") == "done"
    assert "not on a Friday" in str(asked[1])
