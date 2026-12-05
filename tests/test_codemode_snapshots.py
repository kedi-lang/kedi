"""Sandbox snapshots (#331): ``execute_code`` names its sandbox, and a later call continues it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from kedi.agent_adapter.codemode import (
    CODEMODE_INSTRUCTIONS,
    CodeModeExecutionError,
    CodeModeLimits,
    CodeModeSession,
    SandboxSnapshots,
    codemode_instructions,
)


async def _no_tools(name: str, arguments: dict[str, Any]) -> Any:
    raise AssertionError("No host tool should be invoked")


def _run(body: Callable[[], Awaitable[None]]) -> None:
    asyncio.run(body())


def test_a_snapshot_keeps_one_id_and_travels_between_runs() -> None:
    async def run() -> None:
        snapshots = SandboxSnapshots()
        first_run = CodeModeSession(snapshots=snapshots)
        try:
            first = await first_run.execute_code(
                code="order = [3, 4]\nlen(order)", invoke=_no_tools
            )
            snapshot_id = first["snapshot_id"]
            assert first == {"result": 2, "snapshot_id": snapshot_id}
            assert snapshot_id.startswith("snap_")
            second = await first_run.execute_code(
                code="total = sum(order)\ntotal", invoke=_no_tools, snapshot_id=snapshot_id
            )
            assert second == {"result": 7, "snapshot_id": snapshot_id}
        finally:
            await first_run.close()
        assert snapshots.latest == snapshot_id

        later_run = CodeModeSession(snapshots=snapshots)
        try:
            assert await later_run.execute_code(
                code="total, len(order)", invoke=_no_tools, snapshot_id=snapshot_id
            ) == {"result": (7, 2), "snapshot_id": snapshot_id}
        finally:
            await later_run.close()

    _run(run)


def test_a_call_without_an_id_never_runs_in_an_existing_sandbox() -> None:
    async def run() -> None:
        session = CodeModeSession(snapshots=SandboxSnapshots())
        try:
            first = await session.execute_code(code="secret = 1", invoke=_no_tools)
            second = await session.execute_code(code="secret", invoke=_no_tools)
            assert first == {"snapshot_id": first["snapshot_id"]}
            assert second["error"] == "NameError: name 'secret' is not defined"
            assert second["snapshot_id"] != first["snapshot_id"]
            # Both stay available, whichever ran last.
            assert await session.execute_code(
                code="secret", invoke=_no_tools, snapshot_id=first["snapshot_id"]
            ) == {"result": 1, "snapshot_id": first["snapshot_id"]}
        finally:
            await session.close()

    _run(run)


def test_restart_empties_the_sandbox_and_keeps_its_id() -> None:
    async def run() -> None:
        session = CodeModeSession(snapshots=SandboxSnapshots())
        try:
            snapshot_id = (await session.execute_code(code="kept = 1", invoke=_no_tools))[
                "snapshot_id"
            ]
            emptied = await session.execute_code(
                code="kept", invoke=_no_tools, snapshot_id=snapshot_id, restart=True
            )
            assert emptied == {
                "output": "",
                "error": "NameError: name 'kept' is not defined",
                "snapshot_id": snapshot_id,
            }
        finally:
            await session.close()

    _run(run)


def test_cell_results_keep_their_fields_next_to_the_id() -> None:
    async def run() -> None:
        session = CodeModeSession(snapshots=SandboxSnapshots())
        try:
            printed = await session.execute_code(code="print('seen')\n5", invoke=_no_tools)
            snapshot_id = printed["snapshot_id"]
            assert printed == {"output": "seen", "result": 5, "snapshot_id": snapshot_id}
            failed = await session.execute_code(
                code="kept = 2\n1 / 0", invoke=_no_tools, snapshot_id=snapshot_id
            )
            assert failed == {
                "output": "",
                "error": "ZeroDivisionError: division by zero",
                "snapshot_id": snapshot_id,
            }
            # Variables assigned before an ordinary error are saved with the sandbox.
            assert await session.execute_code(
                code="kept", invoke=_no_tools, snapshot_id=snapshot_id
            ) == {"result": 2, "snapshot_id": snapshot_id}
        finally:
            await session.close()

    _run(run)


def test_the_id_stays_outside_the_artifact_boundary() -> None:
    async def run() -> None:
        session = CodeModeSession(snapshots=SandboxSnapshots())

        async def to_reference(result: Any, tool_name: str) -> Any:
            assert tool_name == "execute_code"
            return {"ref_id": "art_1"} if result == "large" else dict(result)

        try:
            stored = await session.execute_code(
                code="'large'", invoke=_no_tools, admit=to_reference
            )
            assert stored == {"result": {"ref_id": "art_1"}, "snapshot_id": stored["snapshot_id"]}
            inline = await session.execute_code(
                code="print('seen')", invoke=_no_tools, admit=to_reference
            )
            assert inline == {"output": "seen", "snapshot_id": inline["snapshot_id"]}
        finally:
            await session.close()

    _run(run)


def test_unknown_and_expired_ids_say_to_start_without_one() -> None:
    async def run() -> None:
        snapshots = SandboxSnapshots(max_snapshots=2)
        session = CodeModeSession(snapshots=snapshots)
        try:
            with pytest.raises(CodeModeExecutionError, match="Unknown or expired snapshot_id"):
                await session.execute_code(code="1", invoke=_no_tools, snapshot_id="snap_guess")
            ids = [
                (await session.execute_code(code=f"n = {n}", invoke=_no_tools))["snapshot_id"]
                for n in range(3)
            ]
            # Two are kept: the least recently used one expired.
            assert [snapshots.holds(snapshot_id) for snapshot_id in ids] == [False, True, True]
            with pytest.raises(
                CodeModeExecutionError, match="Call execute_code without snapshot_id"
            ):
                await session.execute_code(code="n", invoke=_no_tools, snapshot_id=ids[0])
            with pytest.raises(CodeModeExecutionError, match="Unknown or expired"):
                await session.execute_code(
                    code="n", invoke=_no_tools, snapshot_id=ids[0], restart=True
                )
            # Continuing one makes it the most recently used.
            await session.execute_code(code="n", invoke=_no_tools, snapshot_id=ids[1])
            await session.execute_code(code="n = 9", invoke=_no_tools)
            assert [snapshots.holds(snapshot_id) for snapshot_id in ids] == [False, True, False]
        finally:
            await session.close()

    _run(run)


def test_a_state_too_large_to_keep_gets_no_id() -> None:
    async def run() -> None:
        snapshots = SandboxSnapshots(max_snapshot_bytes=4_000)
        session = CodeModeSession(snapshots=snapshots)
        try:
            small = await session.execute_code(code="rows = [1]", invoke=_no_tools)
            snapshot_id = small["snapshot_id"]
            grown = await session.execute_code(
                code="rows = list(range(5_000))\nlen(rows)",
                invoke=_no_tools,
                snapshot_id=snapshot_id,
            )
            assert grown["result"] == 5_000
            assert "snapshot_id" not in grown
            assert grown["snapshot_error"].startswith(
                "This sandbox cannot be continued: the sandbox's state is "
            )
            assert grown["snapshot_error"].endswith(
                "over the 4000 bytes a snapshot can hold. The next call starts an empty sandbox."
            )
            assert snapshots.latest is None
            with pytest.raises(CodeModeExecutionError, match="Unknown or expired"):
                await session.execute_code(code="1", invoke=_no_tools, snapshot_id=snapshot_id)
        finally:
            await session.close()

    _run(run)


def test_a_sandbox_that_ends_goes_back_to_its_last_saved_state() -> None:
    async def run() -> None:
        session = CodeModeSession(
            CodeModeLimits(max_feed_seconds=0.5), snapshots=SandboxSnapshots()
        )
        try:
            snapshot_id = (await session.execute_code(code="kept = 41", invoke=_no_tools))[
                "snapshot_id"
            ]
            stopped = await session.execute_code(
                code="kept = 0\nwhile True:\n    pass", invoke=_no_tools, snapshot_id=snapshot_id
            )
            assert stopped["snapshot_id"] == snapshot_id
            assert stopped["error"].startswith("TimeoutError: feed time limit exceeded")
            assert stopped["error"].endswith(
                f"The sandbox restarted: snapshot {snapshot_id!r} is back at its last saved state."
            )
            assert await session.execute_code(
                code="kept", invoke=_no_tools, snapshot_id=snapshot_id
            ) == {"result": 41, "snapshot_id": snapshot_id}

            # A sandbox that ends in its first cell was never saved, so it has no id.
            never_saved = await session.execute_code(code="while True:\n    pass", invoke=_no_tools)
            assert "snapshot_id" not in never_saved
            assert never_saved["error"].endswith(
                "The sandbox restarted, so its variables are gone."
            )
        finally:
            await session.close()

    _run(run)


def test_a_snapshot_is_bound_to_the_limits_it_was_saved_under() -> None:
    async def run() -> None:
        snapshots = SandboxSnapshots()
        saved_under = CodeModeSession(snapshots=snapshots)
        try:
            snapshot_id = (await saved_under.execute_code(code="kept = 1", invoke=_no_tools))[
                "snapshot_id"
            ]
        finally:
            await saved_under.close()
        other_limits = CodeModeSession(
            CodeModeLimits(max_memory_bytes=64 * 1024 * 1024), snapshots=snapshots
        )
        try:
            with pytest.raises(CodeModeExecutionError, match="saved under other sandbox limits"):
                await other_limits.execute_code(
                    code="kept", invoke=_no_tools, snapshot_id=snapshot_id
                )
            assert not snapshots.holds(snapshot_id)
        finally:
            await other_limits.close()

    _run(run)


def test_a_state_that_cannot_be_restored_expires_and_leaves_a_working_session() -> None:
    async def run() -> None:
        snapshots = SandboxSnapshots()
        session = CodeModeSession(snapshots=snapshots)
        try:
            snapshots.save("snap_broken", b"not a dump", session._sandbox_limits)
            with pytest.raises(CodeModeExecutionError, match="could not be restored") as raised:
                await session.execute_code(code="1", invoke=_no_tools, snapshot_id="snap_broken")
            assert "Call execute_code without snapshot_id" in str(raised.value)
            assert not snapshots.holds("snap_broken")
            assert (await session.execute_code(code="1 + 1", invoke=_no_tools))["result"] == 2
        finally:
            await session.close()

    _run(run)


def test_snapshot_id_needs_snapshots_enabled() -> None:
    async def run() -> None:
        session = CodeModeSession()
        try:
            with pytest.raises(CodeModeExecutionError, match="snapshots: enabled"):
                await session.execute_code(code="1", invoke=_no_tools, snapshot_id="snap_1")
            # Without snapshots the result and the run's one sandbox are as before.
            assert await session.execute_code(code="kept = 4", invoke=_no_tools) is None
            assert await session.execute_code(code="kept", invoke=_no_tools) == 4
        finally:
            await session.close()

    _run(run)


def test_instructions_describe_the_sandbox_a_model_gets() -> None:
    assert codemode_instructions() == CODEMODE_INSTRUCTIONS
    assert "The sandbox lasts for this run only" in CODEMODE_INSTRUCTIONS
    with_snapshots = codemode_instructions(snapshots=True)
    assert "The sandbox lasts for this run only" not in with_snapshots
    assert "A call without `snapshot_id` starts an empty sandbox." in with_snapshots
    assert with_snapshots.count("snapshot_id") == 3


# ------------------------------------------------------------------ the setting and its scope


def test_the_setting_is_an_activation() -> None:
    from kedi.agent_profile import CODEMODE_SETTING_FIELDS, CodeModeSettings
    from kedi.directive_values import FIELD_RULES
    from kedi.lang import parse_program

    assert "snapshots" in CODEMODE_SETTING_FIELDS
    assert FIELD_RULES["codemode"]["snapshots"].completion_values == ("enabled", "disabled")
    assert CodeModeSettings().snapshots is False
    with pytest.raises(TypeError, match="codemode snapshots must be a boolean"):
        CodeModeSettings(snapshots="enabled")  # type: ignore[arg-type]
    parse_program("> codemode:\n    snapshots: enabled\n= done\n")


def test_a_run_keeps_its_snapshots_in_the_conversation_or_for_the_call() -> None:
    from kedi.agent_adapter.request.context import (
        conversation_sandbox_scope,
        run_sandbox_snapshots,
    )
    from kedi.agent_profile import CodeModeSettings

    enabled = CodeModeSettings(snapshots=True)
    conversation = SandboxSnapshots()
    assert run_sandbox_snapshots(CodeModeSettings()) is None
    with conversation_sandbox_scope(conversation):
        assert run_sandbox_snapshots(enabled) is conversation
        assert run_sandbox_snapshots(CodeModeSettings()) is None
    own = run_sandbox_snapshots(enabled)
    assert isinstance(own, SandboxSnapshots) and own is not conversation


def test_the_bridge_shows_snapshot_id_only_when_snapshots_are_on() -> None:
    from kedi.agent_adapter.codemode.tool_specs import (
        EXECUTE_CODE_SCHEMA,
        CodeModeToolSpecBridge,
        codemode_projection,
    )

    def bridge(**options: Any) -> CodeModeToolSpecBridge:
        return CodeModeToolSpecBridge(
            (), limits=CodeModeLimits(), policies=(), adapter_shortname="test", **options
        )

    plain = bridge().control_tools[-1]
    assert plain.json_schema == EXECUTE_CODE_SCHEMA
    assert set(EXECUTE_CODE_SCHEMA["properties"]) == {"code", "restart"}
    assert "snapshot_id" not in str(plain.description)

    with_snapshots = bridge(snapshots=SandboxSnapshots()).control_tools[-1]
    assert list(with_snapshots.json_schema["properties"]) == ["code", "snapshot_id", "restart"]
    assert "A call without `snapshot_id` starts an empty sandbox." in str(
        with_snapshots.description
    )

    assert (
        codemode_projection((), limits=None, policies=(), adapter_shortname="t").snapshots is False
    )
    projection = codemode_projection(
        (),
        limits=CodeModeLimits(),
        policies=(),
        adapter_shortname="t",
        snapshots=SandboxSnapshots(),
    )
    assert projection.snapshots is True

    async def run() -> None:
        try:
            first = await projection.bridge.execute_code(code="kept = 5")  # type: ignore[union-attr]
            assert await projection.bridge.execute_code(  # type: ignore[union-attr]
                code="kept", snapshot_id=first["snapshot_id"]
            ) == {"result": 5, "snapshot_id": first["snapshot_id"]}
        finally:
            await projection.close()

    _run(run)


# ------------------------------------------------------------------ Pydantic AI programs

SNAPSHOTS = "> codemode:\n    snapshots: enabled\n"


def _tool_results(messages: list[Any]) -> list[Any]:
    """What each ``execute_code`` call of the conversation returned, in order."""
    from pydantic_ai.messages import RetryPromptPart, ToolReturnPart

    return [
        part.content
        for message in messages
        for part in getattr(message, "parts", [])
        if isinstance(part, (ToolReturnPart, RetryPromptPart)) and part.tool_name == "execute_code"
    ]


def _two_turns(history: bool) -> tuple[Any, list[Any]]:
    """Turn one keeps a variable; turn two continues with the id it read in its history."""
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, UserPromptPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter.adapters import PydanticAdapter
    from kedi.engine import SequentialEngine
    from kedi.lang import compile_program, parse_program

    seen: list[Any] = []
    first_id: list[str] = []

    def respond(messages: list[Any], info: Any) -> ModelResponse:
        seen.append((messages, info))
        prompts = [
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if isinstance(part, UserPromptPart)
        ]
        results = _tool_results(messages)
        second_turn = prompts[-1].startswith("And")
        if not second_turn and not results:
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": "order = [3, 4]"})])
        if not second_turn:
            first_id.append(results[0]["snapshot_id"])
            return ModelResponse(parts=[TextPart("kept")])
        if len(results) == (1 if history else 0):
            return ModelResponse(
                parts=[
                    ToolCallPart("execute_code", {"code": "sum(order)", "snapshot_id": first_id[0]})
                ]
            )
        return ModelResponse(parts=[TextPart(str(results[-1]))])

    source = (
        ("> history: enabled\n" if history else "")
        + SNAPSHOTS
        + "[kept] << Keep the order.\n[total] << And its total?\n= `total`\n"
    )
    runtime = compile_program(
        parse_program(source),
        adapter=PydanticAdapter(FunctionModel(respond)),
        engine=SequentialEngine(),
    )
    return runtime.run_main(), seen


def test_with_history_a_later_turn_continues_the_sandbox() -> None:
    total, seen = _two_turns(history=True)

    snapshot_id = _tool_results(seen[-1][0])[0]["snapshot_id"]
    assert total == str({"result": 7, "snapshot_id": snapshot_id})
    _messages, info = seen[0]
    execute_code = next(tool for tool in info.function_tools if tool.name == "execute_code")
    assert "snapshot_id" in execute_code.parameters_json_schema["properties"]
    assert "A call without `snapshot_id` starts an empty sandbox." in str(info.instructions)


def test_without_history_a_snapshot_lasts_for_the_call() -> None:
    total, _seen = _two_turns(history=False)

    assert "Unknown or expired snapshot_id" in total
    assert "Call execute_code without snapshot_id" in total


def test_a_correction_names_the_snapshot_of_the_last_cell() -> None:
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, UserPromptPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter.adapters import PydanticAdapter
    from kedi.lang import compile_program, parse_program

    corrections: list[str] = []

    def respond(messages: list[Any], info: Any) -> ModelResponse:
        results = _tool_results(messages)
        feedback = [
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if isinstance(part, UserPromptPart) and "retry_feedback" in str(part.content)
        ]
        if not results:
            code = "base = 4\nawait submit_output_field('a', base)"
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        if not feedback:
            return ModelResponse(parts=[TextPart("done")])
        if len(results) == 1:
            corrections.extend(feedback)
            code = "await submit_output_field('b', base + 1)\nawait finalize()"
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "execute_code", {"code": code, "snapshot_id": results[0]["snapshot_id"]}
                    )
                ]
            )
        raise AssertionError("finalize() ends the run")

    source = (
        "> codemode:\n    snapshots: enabled\n    submit_outputs: enabled\n"
        ">> Give [a: int] and [b: int].\n= `(a, b)`\n"
    )
    runtime = compile_program(
        parse_program(source), adapter=PydanticAdapter(FunctionModel(respond))
    )

    assert runtime.run_main() == (4, 5)
    assert 'Pass `snapshot_id="snap_' in corrections[0]
    assert "to continue the sandbox of your last cell." in corrections[0]


# ------------------------------------------------------------------ the other adapters


def test_langchain_runs_with_snapshots() -> None:
    from langchain_core.messages import AIMessage

    from kedi.agent_adapter.adapters import LangChainAdapter
    from kedi.lang import compile_program, parse_program
    from tests.test_codemode_submit_outputs_adapters import _call, _Chat

    chat = _Chat(responses=[_call("kept = 5", "c1"), AIMessage("done")])
    source = SNAPSHOTS + "[reply] << Keep five.\n= `reply`\n"

    assert (
        compile_program(parse_program(source), adapter=LangChainAdapter(chat)).run_main() == "done"
    )
    assert "A call without `snapshot_id` starts an empty sandbox." in str(chat.seen[0][0].content)
    assert '"snapshot_id": "snap_' in str(chat.seen[1][-1].content)


def test_claude_runs_with_snapshots(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from kedi.agent_adapter.adapters import ClaudeAdapter
    from kedi.lang import compile_program, parse_program
    from tests.test_agent_adapters import _install_fake_claude_sdk

    events = _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]
    cells: list[Any] = []

    async def query(*, prompt: Any, options: Any) -> Any:
        events["prompts"].append({"prompt": prompt, "options": options})
        execute_code = next(
            tool
            for tool in options.kwargs["mcp_servers"]["kedi"]["tools"]
            if tool.name == "execute_code"
        )
        cells.append(execute_code.input_schema)
        cells.append(await execute_code({"code": "kept = 5"}))
        yield sdk.ResultMessage(result="done")

    setattr(sdk, "query", query)
    source = SNAPSHOTS + "[reply] << Keep five.\n= `reply`\n"

    assert compile_program(parse_program(source), adapter=ClaudeAdapter()).run_main() == "done"
    assert "snapshot_id" in cells[0]["properties"]
    assert '"snapshot_id":"snap_' in cells[1]["content"][0]["text"]
    system_prompt = str(events["options"][-1]["system_prompt"])
    assert "A call without `snapshot_id` starts an empty sandbox." in system_prompt


def test_codex_runs_with_snapshots() -> None:
    from typing import cast

    from kedi.agent_adapter.adapters import CodexAdapter
    from kedi.agent_adapter.adapters.codex.app_server import CodexAppServerClient, CodexTurnResult
    from kedi.lang import compile_program, parse_program

    seen: dict[str, Any] = {}

    class Client:
        async def run_stateless_turn(self, **kwargs: Any) -> CodexTurnResult:
            seen.update(kwargs)
            first = await kwargs["tools"]["execute_code"](code="kept = 5")
            again = await kwargs["tools"]["execute_code"](
                code="kept", snapshot_id=first["snapshot_id"]
            )
            return CodexTurnResult(text=str(again["result"]), turn={})

        def close(self) -> None:
            pass

        async def aclose(self) -> None:
            pass

    adapter = CodexAdapter(model="gpt-test", client=cast(CodexAppServerClient, Client()))
    source = SNAPSHOTS + "[reply] << Keep five.\n= `reply`\n"

    assert compile_program(parse_program(source), adapter=adapter).run_main() == "5"
    execute_code = next(
        tool for tool in seen["thread_params"]["dynamicTools"] if tool["name"] == "execute_code"
    )
    assert "snapshot_id" in execute_code["inputSchema"]["properties"]
    assert "A call without `snapshot_id`" in seen["thread_params"]["developerInstructions"]


def test_a_restored_conversation_starts_with_every_snapshot_expired() -> None:
    from kedi.agent_adapter.conversation import ConversationState

    state = ConversationState()
    state.sandbox_snapshots.save("snap_kept", b"state", (1, 1.0))
    # Monty does not authenticate a dump, so states stay in the process that saved them.
    portable = state.export_portable()
    assert "snap_kept" not in str(portable)
    restored = ConversationState.from_portable(portable)
    assert state.sandbox_snapshots.holds("snap_kept")
    assert not restored.sandbox_snapshots.holds("snap_kept")
    state.close()
    restored.close()


def test_a_failed_tool_call_names_the_sandbox_it_left() -> None:
    """A tool failure is a failed call with no result fields, so its text carries the id."""
    from kedi.agent_adapter.codemode import CodeModeTool

    async def failing(name: str, arguments: dict[str, Any]) -> Any:
        raise ValueError("bad input")

    async def run() -> None:
        snapshots = SandboxSnapshots(max_snapshot_bytes=4_000)
        session = CodeModeSession(CodeModeLimits(max_feed_seconds=0.5), snapshots=snapshots)
        session.update_tools(
            [CodeModeTool(name="broken", description=None, parameters_json_schema={})]
        )
        session.get_tool_schema(tool_names=["broken"])
        try:
            with pytest.raises(CodeModeExecutionError, match="bad input") as raised:
                await session.execute_code(code="kept = 1\nawait broken()", invoke=failing)
            snapshot_id = snapshots.latest
            assert snapshot_id is not None
            assert str(raised.value).endswith(
                "Variables assigned before the error are kept: continue with snapshot_id "
                f"{snapshot_id!r}."
            )
            assert await session.execute_code(
                code="kept", invoke=_no_tools, snapshot_id=snapshot_id
            ) == {"result": 1, "snapshot_id": snapshot_id}

            # The failure is caught, then the cell is stopped at its time limit: the restart
            # note already names the snapshot.
            caught = "try:\n    await broken()\nexcept Exception:\n    pass\nwhile True:\n    pass"
            with pytest.raises(CodeModeExecutionError) as stopped:
                await session.execute_code(code=caught, invoke=failing, snapshot_id=snapshot_id)
            assert str(stopped.value).endswith(
                f"The sandbox restarted: snapshot {snapshot_id!r} is back at its last saved state."
            )

            # A sandbox too large to keep says so in the failed call too.
            grown = "rows = list(range(5_000))\nawait broken()"
            with pytest.raises(CodeModeExecutionError, match="This sandbox cannot be continued"):
                await session.execute_code(code=grown, invoke=failing)
        finally:
            await session.close()

    _run(run)


def test_codex_continues_a_snapshot_in_a_later_turn_of_the_conversation() -> None:
    from typing import cast

    from kedi.agent_adapter.adapters import CodexAdapter
    from kedi.agent_adapter.adapters.codex.app_server import CodexAppServerClient, CodexTurnResult
    from kedi.engine import SequentialEngine
    from kedi.lang import compile_program, parse_program

    ids: list[str] = []

    class Client:
        async def run_conversation_turn(self, **kwargs: Any) -> CodexTurnResult:
            execute_code = kwargs["tools"]["execute_code"]
            if not ids:
                ids.append((await execute_code(code="order = [3, 4]"))["snapshot_id"])
                return CodexTurnResult(text="kept", turn={}, thread_id="thread_1")
            # A new run with a new CodeMode session: the conversation holds the sandbox.
            total = await execute_code(code="sum(order)", snapshot_id=ids[0])
            return CodexTurnResult(text=str(total["result"]), turn={}, thread_id="thread_1")

        def close(self) -> None:
            pass

        async def aclose(self) -> None:
            pass

    adapter = CodexAdapter(model="gpt-test", client=cast(CodexAppServerClient, Client()))
    source = (
        "> history: enabled\n"
        + SNAPSHOTS
        + "[kept] << Keep the order.\n[total] << And its total?\n= `total`\n"
    )
    runtime = compile_program(parse_program(source), adapter=adapter, engine=SequentialEngine())

    assert runtime.run_main() == "7"
