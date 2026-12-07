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


def test_a_state_too_large_to_keep_lasts_for_its_run() -> None:
    """As without snapshots, the run's sandbox goes on whatever its size; it is not saved."""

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
            assert grown["snapshot_id"] == snapshot_id
            assert grown["snapshot_note"].startswith(
                "This sandbox is not saved: the sandbox's state is "
            )
            assert grown["snapshot_note"].endswith(
                "over the 4000 bytes a snapshot can hold. Continue it with this snapshot_id in "
                "this run. It cannot be forked, a later run cannot continue it, and starting or "
                "continuing another sandbox ends it."
            )
            assert snapshots.latest is None

            # The same run continues it, and is told each time.
            again = await session.execute_code(
                code="len(rows)", invoke=_no_tools, snapshot_id=snapshot_id
            )
            assert again["result"] == 5_000
            assert again["snapshot_id"] == snapshot_id and "snapshot_note" in again

            # There is no saved state to copy.
            with pytest.raises(CodeModeExecutionError, match="too large to copy"):
                await session.execute_code(
                    code="1", invoke=_no_tools, snapshot_id=snapshot_id, fork=True
                )
            assert (
                await session.execute_code(
                    code="len(rows)", invoke=_no_tools, snapshot_id=snapshot_id
                )
            )["result"] == 5_000

            # A later run cannot continue it.
            later = CodeModeSession(snapshots=snapshots)
            try:
                with pytest.raises(CodeModeExecutionError, match="Unknown or expired"):
                    await later.execute_code(code="1", invoke=_no_tools, snapshot_id=snapshot_id)
            finally:
                await later.close()

            # Small again, it is saved like any other.
            shrunk = await session.execute_code(
                code="rows = [1]\nlen(rows)", invoke=_no_tools, snapshot_id=snapshot_id
            )
            assert shrunk == {"result": 1, "snapshot_id": snapshot_id}
            assert snapshots.latest == snapshot_id
        finally:
            await session.close()

    _run(run)


def test_an_unsaved_sandbox_ends_with_another_sandbox_a_restart_or_a_failure() -> None:
    grow = "rows = list(range(5_000))\nlen(rows)"

    async def run() -> None:
        snapshots = SandboxSnapshots(max_snapshot_bytes=4_000)
        session = CodeModeSession(CodeModeLimits(max_feed_seconds=1.0), snapshots=snapshots)
        try:
            # Starting another sandbox ends it.
            unsaved = (await session.execute_code(code=grow, invoke=_no_tools))["snapshot_id"]
            other = (await session.execute_code(code="x = 1", invoke=_no_tools))["snapshot_id"]
            with pytest.raises(CodeModeExecutionError, match="Unknown or expired"):
                await session.execute_code(code="1", invoke=_no_tools, snapshot_id=unsaved)
            assert (await session.execute_code(code="x", invoke=_no_tools, snapshot_id=other))[
                "result"
            ] == 1

            # restart empties it and keeps its id; the empty sandbox is saved.
            unsaved = (await session.execute_code(code=grow, invoke=_no_tools))["snapshot_id"]
            emptied = await session.execute_code(
                code="try:\n    rows\n    kept = True\nexcept NameError:\n    kept = False\nkept",
                invoke=_no_tools,
                snapshot_id=unsaved,
                restart=True,
            )
            assert emptied == {"result": False, "snapshot_id": unsaved}

            # A failure that ends the sandbox leaves nothing to go back to.
            unsaved = (await session.execute_code(code=grow, invoke=_no_tools))["snapshot_id"]
            stopped = await session.execute_code(
                code="while True:\n    pass", invoke=_no_tools, snapshot_id=unsaved
            )
            assert stopped["error"].endswith(". The sandbox restarted, so its variables are gone.")
            assert "snapshot_id" not in stopped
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
            # Refused, not deleted: a run under the limits it was saved with continues it.
            assert snapshots.holds(snapshot_id)
        finally:
            await other_limits.close()
        same_limits = CodeModeSession(snapshots=snapshots)
        try:
            kept = await same_limits.execute_code(
                code="kept", invoke=_no_tools, snapshot_id=snapshot_id
            )
            assert kept["result"] == 1
        finally:
            await same_limits.close()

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
    assert list(with_snapshots.json_schema["properties"]) == [
        "code",
        "snapshot_id",
        "fork",
        "restart",
    ]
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
        agent=PydanticAdapter(FunctionModel(respond)),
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
    runtime = compile_program(parse_program(source), agent=PydanticAdapter(FunctionModel(respond)))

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

    assert compile_program(parse_program(source), agent=LangChainAdapter(chat)).run_main() == "done"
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

    assert compile_program(parse_program(source), agent=ClaudeAdapter()).run_main() == "done"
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

    assert compile_program(parse_program(source), agent=adapter).run_main() == "5"
    execute_code = next(
        tool for tool in seen["thread_params"]["dynamicTools"] if tool["name"] == "execute_code"
    )
    assert "snapshot_id" in execute_code["inputSchema"]["properties"]
    assert "A call without `snapshot_id`" in seen["thread_params"]["developerInstructions"]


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
                "bad input. Variables assigned before the error are kept: continue with "
                f"snapshot_id {snapshot_id!r}."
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
                f". The sandbox restarted: snapshot {snapshot_id!r} is back at its last saved state."
            )

            # A sandbox too large to keep says so in the failed call too.
            grown = "rows = list(range(5_000))\nawait broken()"
            with pytest.raises(
                CodeModeExecutionError,
                match=r"bad input\. Variables assigned before the error are kept: continue "
                r"with snapshot_id 'snap_\S+'\. This sandbox is not saved: ",
            ):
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
    runtime = compile_program(parse_program(source), agent=adapter, engine=SequentialEngine())

    assert runtime.run_main() == "7"


# ------------------------------------------------------------------ checkpoints


def _conversation_with_a_sandbox() -> tuple[Any, str]:
    """A conversation whose store holds one real sandbox: ``kept = 41``."""
    from kedi.agent_adapter.conversation import ConversationState

    state = ConversationState()

    async def run() -> str:
        session = CodeModeSession(snapshots=state.sandbox_snapshots)
        try:
            return (await session.execute_code(code="kept = 41", invoke=_no_tools))["snapshot_id"]
        finally:
            await session.close()

    return state, asyncio.run(run())


def _kept(snapshots: SandboxSnapshots, snapshot_id: str) -> Any:
    """What a new run reads from the sandbox, or the error it gets."""

    async def run() -> Any:
        session = CodeModeSession(snapshots=snapshots)
        try:
            return await session.execute_code(
                code="kept", invoke=_no_tools, snapshot_id=snapshot_id
            )
        except CodeModeExecutionError as exc:
            return str(exc)
        finally:
            await session.close()

    return asyncio.run(run())


def test_a_checkpoint_holds_the_sandbox_and_a_restored_conversation_continues_it() -> None:
    import json

    from kedi.agent_adapter.conversation import ConversationState

    state, snapshot_id = _conversation_with_a_sandbox()
    # As the A2A store and a Python snapshot keep it: through JSON.
    checkpoint = json.loads(json.dumps(state.export_checkpoint("pydantic")))
    restored = ConversationState.from_checkpoint(
        checkpoint, adapter_shortname="pydantic", artifacts=state.artifacts
    )

    assert _kept(restored.sandbox_snapshots, snapshot_id) == {
        "result": 41,
        "snapshot_id": snapshot_id,
    }
    restored.close()
    state.close()


def test_a_portable_snapshot_restores_sandboxes_only_when_trusted() -> None:
    import json

    from kedi.agent_adapter.conversation import ConversationState

    state, snapshot_id = _conversation_with_a_sandbox()
    portable = json.loads(json.dumps(state.export_portable()))
    state.close()

    trusted = ConversationState.from_portable(portable, trusted=True)
    assert _kept(trusted.sandbox_snapshots, snapshot_id)["result"] == 41
    trusted.close()

    # Monty does not authenticate a dump: from a file nobody vouched for, the ids are expired.
    untrusted = ConversationState.from_portable(portable)
    assert "Unknown or expired snapshot_id" in _kept(untrusted.sandbox_snapshots, snapshot_id)
    untrusted.close()


def test_a_conversation_without_sandboxes_keeps_its_checkpoint_form() -> None:
    from kedi.agent_adapter.conversation import ConversationState, drop_sandbox_snapshots

    state = ConversationState()
    assert "sandbox_snapshots" not in state.export_checkpoint("pydantic")
    assert "sandbox_snapshots" not in state.export_portable()
    assert drop_sandbox_snapshots(state.export_portable()) is False
    state.close()

    kept, _snapshot_id = _conversation_with_a_sandbox()
    exported = kept.export_portable()
    assert drop_sandbox_snapshots(exported) is True
    assert "sandbox_snapshots" not in exported
    kept.close()


def test_a_checkpoint_keeps_the_most_recently_used_states_that_fit() -> None:
    snapshots = SandboxSnapshots()
    for name, size in (("snap_old", 40), ("snap_big", 90), ("snap_new", 40)):
        snapshots.save(name, b"x" * size, (1, 1.0))

    # 100 bytes of room: the newest, not the 90-byte one, then the oldest.
    exported = snapshots.export(max_bytes=100)
    assert [entry["id"] for entry in exported] == ["snap_old", "snap_new"]

    restored = SandboxSnapshots()
    restored.restore(exported)
    assert restored.latest == "snap_new"
    assert restored.load("snap_old", (1, 1.0)) == b"x" * 40
    assert not restored.holds("snap_big")


@pytest.mark.parametrize(
    "exported",
    [
        None,
        {"id": "snap_1"},
        ["snap_1"],
        [{"id": "snap_1", "limits": [1, 1.0]}],
        [{"id": "snap_1", "limits": [1], "state": "c3RhdGU="}],
        [{"id": "snap_1", "limits": [1, "soon"], "state": "c3RhdGU="}],
        [{"id": "snap_1", "limits": [1, 1.0], "state": "not base64!"}],
        [{"id": "snap_1", "limits": [1, 1.0], "state": 5}],
    ],
)
def test_an_entry_that_is_not_a_snapshot_is_left_out(exported: Any) -> None:
    """A damaged entry expires its id; it never makes a conversation unrestorable."""
    snapshots = SandboxSnapshots()
    snapshots.restore(exported)
    assert not snapshots.holds("snap_1")
    snapshots.restore([*([] if not isinstance(exported, list) else exported), _VALID_ENTRY])
    assert snapshots.load("snap_2", (1, 1.0)) == b"state"


_VALID_ENTRY = {"id": "snap_2", "limits": [1, 1.0], "state": "c3RhdGU="}


def test_an_a2a_checkpoint_over_its_cap_leaves_the_sandboxes_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from types import SimpleNamespace

    import kedi.a2a.runtime as a2a_runtime

    state, _snapshot_id = _conversation_with_a_sandbox()
    served = SimpleNamespace(
        artifacts=SimpleNamespace(export_checkpoint=lambda: {}), conversation=state
    )
    server = SimpleNamespace(adapter=SimpleNamespace(shortname="pydantic"))
    checkpoint = a2a_runtime.A2AServedProgram._session_checkpoint  # the method under test

    with_sandboxes = len(json.dumps(checkpoint(server, served)))
    assert "sandbox_snapshots" in checkpoint(server, served)["conversation"]

    # Room for the conversation but not for its sandboxes.
    monkeypatch.setattr(a2a_runtime, "DEFAULT_A2A_MAX_CHECKPOINT_BYTES", with_sandboxes - 1)
    assert "sandbox_snapshots" not in checkpoint(server, served)["conversation"]

    # No room for the conversation either: the task fails, as before.
    monkeypatch.setattr(a2a_runtime, "DEFAULT_A2A_MAX_CHECKPOINT_BYTES", 10)
    with pytest.raises(ValueError, match="exceeds the 64 MiB limit"):
        checkpoint(server, served)
    served.conversation = None
    with pytest.raises(ValueError, match="exceeds the 64 MiB limit"):
        checkpoint(server, served)
    state.close()


# ------------------------------------------------------------------ fork


def test_a_fork_runs_in_a_copy_and_leaves_the_original_as_it_was() -> None:
    async def run() -> None:
        snapshots = SandboxSnapshots(max_snapshots=2)
        session = CodeModeSession(snapshots=snapshots)
        try:
            original = (await session.execute_code(code="rows = [1, 2]", invoke=_no_tools))[
                "snapshot_id"
            ]
            other = (await session.execute_code(code="rows = []", invoke=_no_tools))["snapshot_id"]
            forked = await session.execute_code(
                code="rows.append(3)\nrows", invoke=_no_tools, snapshot_id=original, fork=True
            )
            copy = forked["snapshot_id"]
            assert forked == {"result": [1, 2, 3], "snapshot_id": copy}
            assert copy not in (original, other)
            # The store was full: the copy took the place of the sandbox used least recently,
            # not of its original.
            assert [snapshots.holds(name) for name in (original, other, copy)] == [
                True,
                False,
                True,
            ]
            assert await session.execute_code(
                code="rows", invoke=_no_tools, snapshot_id=original
            ) == {"result": [1, 2], "snapshot_id": original}
            assert await session.execute_code(code="rows", invoke=_no_tools, snapshot_id=copy) == {
                "result": [1, 2, 3],
                "snapshot_id": copy,
            }
        finally:
            await session.close()

    _run(run)


def test_a_copy_that_ends_in_its_first_cell_has_no_id() -> None:
    async def run() -> None:
        session = CodeModeSession(
            CodeModeLimits(max_feed_seconds=0.5), snapshots=SandboxSnapshots()
        )
        try:
            original = (await session.execute_code(code="kept = 41", invoke=_no_tools))[
                "snapshot_id"
            ]
            ended = await session.execute_code(
                code="kept = 0\nwhile True:\n    pass",
                invoke=_no_tools,
                snapshot_id=original,
                fork=True,
            )
            assert "snapshot_id" not in ended
            assert ended["error"].endswith(
                f"The sandbox restarted, so its variables are gone. Snapshot {original!r} is as "
                "it was."
            )
            assert await session.execute_code(
                code="kept", invoke=_no_tools, snapshot_id=original
            ) == {"result": 41, "snapshot_id": original}
        finally:
            await session.close()

    _run(run)


@pytest.mark.parametrize(
    ("arguments", "snapshots", "message"),
    [
        ({"fork": True}, True, "pass snapshot_id, and not restart"),
        ({"fork": True, "snapshot_id": "snap_1", "restart": True}, True, "and not restart"),
        ({"fork": True, "snapshot_id": "snap_guess"}, True, "Unknown or expired snapshot_id"),
        ({"fork": True}, False, "snapshot_id and fork need `snapshots: enabled`"),
    ],
)
def test_fork_needs_a_snapshot_to_copy(
    arguments: dict[str, Any], snapshots: bool, message: str
) -> None:
    async def run() -> None:
        session = CodeModeSession(snapshots=SandboxSnapshots() if snapshots else None)
        try:
            with pytest.raises(CodeModeExecutionError, match=message):
                await session.execute_code(code="1", invoke=_no_tools, **arguments)
        finally:
            await session.close()

    _run(run)


def test_a_model_forks_through_the_pydantic_tool_and_a_bridge() -> None:
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter.adapters import PydanticAdapter
    from kedi.agent_adapter.codemode.tool_specs import CodeModeToolSpecBridge
    from kedi.lang import compile_program, parse_program

    seen: list[Any] = []

    def respond(messages: list[Any], info: Any) -> ModelResponse:
        seen.append(info)
        results = _tool_results(messages)
        if not results:
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": "rows = [1]"})])
        if len(results) == 1:
            arguments = {
                "code": "rows.append(2)\nrows",
                "snapshot_id": results[0]["snapshot_id"],
                "fork": True,
            }
            return ModelResponse(parts=[ToolCallPart("execute_code", arguments)])
        assert results[1]["snapshot_id"] != results[0]["snapshot_id"]
        return ModelResponse(parts=[TextPart(str(results[1]["result"]))])

    source = SNAPSHOTS + "[reply] << Try it in a copy.\n= `reply`\n"
    runtime = compile_program(parse_program(source), agent=PydanticAdapter(FunctionModel(respond)))
    assert runtime.run_main() == "[1, 2]"
    execute_code = next(tool for tool in seen[0].function_tools if tool.name == "execute_code")
    assert "fork" in execute_code.parameters_json_schema["properties"]
    assert "With `fork=True`" in str(seen[0].instructions)

    async def bridged() -> None:
        bridge = CodeModeToolSpecBridge(
            (),
            limits=CodeModeLimits(),
            policies=(),
            adapter_shortname="test",
            snapshots=SandboxSnapshots(),
        )
        try:
            first = await bridge.execute_code(code="rows = [1]")
            forked = await bridge.execute_code(
                code="rows.append(2)\nrows", snapshot_id=first["snapshot_id"], fork=True
            )
            assert forked["result"] == [1, 2]
            assert forked["snapshot_id"] != first["snapshot_id"]
        finally:
            await bridge.close()

    _run(bridged)


# ------------------------------------------------------------------ interactive sessions


def _sandbox_in(conversation: Any) -> str:
    """Save one real sandbox, ``kept = 41``, in the conversation's store."""

    async def run() -> str:
        session = CodeModeSession(snapshots=conversation.sandbox_snapshots)
        try:
            return (await session.execute_code(code="kept = 41", invoke=_no_tools))["snapshot_id"]
        finally:
            await session.close()

    return asyncio.run(run())


def test_a_portable_session_snapshot_carries_sandboxes_for_a_trusted_load(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kedi
    from kedi._interactive import persistence
    from kedi._interactive.persistence import SessionDumpError
    from kedi.agent_adapter.conversation import ConversationState

    conversation = ConversationState(session_id="portable-session")
    snapshot_id = _sandbox_in(conversation)
    snapshot = tmp_path / "session.kedi-state"
    smaller = tmp_path / "smaller.kedi-state"
    with kedi.InteractiveSession(conversation_state=conversation) as session:
        session.dump(snapshot)
        # No room for the sandboxes: the dump leaves them out and succeeds.
        monkeypatch.setattr(persistence, "MAX_SNAPSHOT_BYTES", snapshot.stat().st_size - 1)
        session.dump(smaller)
        # No room for the session either: the dump fails, as before.
        monkeypatch.setattr(persistence, "MAX_SNAPSHOT_BYTES", 10)
        with pytest.raises(SessionDumpError, match="snapshot is"):
            session.dump(tmp_path / "none.kedi-state")
    with kedi.InteractiveSession() as without_conversation:
        with pytest.raises(SessionDumpError, match="snapshot is"):
            without_conversation.dump(tmp_path / "none.kedi-state")
    monkeypatch.undo()
    conversation.close()

    def loaded(path: Any, **options: Any) -> Any:
        supplied = ConversationState(session_id="portable-session")
        restored = kedi.load_session(path, conversation_state=supplied, **options)
        try:
            return _kept(supplied.sandbox_snapshots, snapshot_id)
        finally:
            restored.close()
            supplied.close()

    assert loaded(snapshot, trusted=True) == {"result": 41, "snapshot_id": snapshot_id}
    assert "Unknown or expired snapshot_id" in loaded(snapshot)
    assert "Unknown or expired snapshot_id" in loaded(smaller, trusted=True)


def test_a_python_session_snapshot_carries_sandboxes(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    import kedi
    from kedi._interactive import bundle
    from kedi._interactive.persistence import SessionDumpError
    from kedi.agent_adapter.conversation import ConversationState

    conversation = ConversationState(session_id="python-session")
    snapshot_id = _sandbox_in(conversation)
    snapshot = tmp_path / "session.state"
    smaller = tmp_path / "smaller.state"

    def measured(path: Any) -> int:
        # What the writer's size limit counts: the manifest and the graph.
        with zipfile.ZipFile(path) as archive:
            return sum(archive.getinfo(name).file_size for name in ("manifest.json", "graph.pkl"))

    with kedi.InteractiveSession(conversation_state=conversation) as session:
        session.dump(snapshot, format="python")
        # No room for the sandboxes: the real writer refuses, the dump leaves them out.
        monkeypatch.setattr(bundle, "MAX_SNAPSHOT_BYTES", measured(snapshot) - 1)
        session.dump(smaller, format="python")
        assert measured(smaller) < measured(snapshot)
        # No room for the session either: the dump fails, as before.
        monkeypatch.setattr(bundle, "MAX_SNAPSHOT_BYTES", 10)
        with pytest.raises(SessionDumpError, match="exceed 64 MiB"):
            session.dump(tmp_path / "none.state", format="python")
    with kedi.InteractiveSession() as without_sandboxes:
        with pytest.raises(SessionDumpError, match="exceed 64 MiB"):
            without_sandboxes.dump(tmp_path / "none.state", format="python")
    monkeypatch.undo()
    conversation.close()

    # A Python snapshot loads only when trusted, so its sandboxes come back with it.
    with kedi.InteractiveSession.load(snapshot, trusted=True) as restored:
        assert _kept(restored._conversation_state.sandbox_snapshots, snapshot_id) == {
            "result": 41,
            "snapshot_id": snapshot_id,
        }
    with kedi.InteractiveSession.load(smaller, trusted=True) as restored:
        assert "Unknown or expired snapshot_id" in _kept(
            restored._conversation_state.sandbox_snapshots, snapshot_id
        )
    # A conversation the caller supplies receives them too.
    supplied = ConversationState(session_id="python-session")
    with kedi.InteractiveSession.load(snapshot, trusted=True, conversation_state=supplied):
        assert _kept(supplied.sandbox_snapshots, snapshot_id) == {
            "result": 41,
            "snapshot_id": snapshot_id,
        }
    supplied.close()


def _two_turn_model() -> Any:
    """A model that keeps 41 in turn one and continues that sandbox by id in turn two."""
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
    from pydantic_ai.models.function import FunctionModel

    def respond(messages: Any, _info: Any) -> ModelResponse:
        prompts = sum(1 for m in messages for part in m.parts if part.part_kind == "user-prompt")
        cells = [
            part.content
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == "execute_code"
        ]
        if prompts == 1:
            if not cells:
                return ModelResponse(parts=[ToolCallPart("execute_code", {"code": "kept = 41"})])
            return ModelResponse(parts=[TextPart("kept")])
        if len(cells) == 1:
            call = {"code": "kept + 1", "snapshot_id": cells[0]["snapshot_id"]}
            return ModelResponse(parts=[ToolCallPart("execute_code", call)])
        return ModelResponse(parts=[TextPart(str(cells[1]))])

    return FunctionModel(respond)


SESSION = "> history: enabled\n> approval: allow\n" + SNAPSHOTS


@pytest.mark.parametrize("format", ["portable", "python"])
def test_a_session_dump_carries_the_sandbox_a_model_made(tmp_path: Any, format: str) -> None:
    """Through the adapter, not a store filled by hand: a cell the model ran is in the dump,
    and the model continues it after a trusted load."""
    import kedi
    from kedi.agent_adapter.adapters import PydanticAdapter
    from kedi.agent_adapter.conversation import ConversationState

    dumped = tmp_path / "session.state"
    conversation = ConversationState()
    with kedi.InteractiveSession(
        agent=PydanticAdapter(_two_turn_model()), conversation_state=conversation
    ) as session:
        session.execute(SESSION + "[first] << Keep 41.\n")
        assert session.value("first") == "kept"
        session.dump(dumped, format=format)
    conversation.close()

    with kedi.load_session(
        dumped, trusted=True, agent=PydanticAdapter(_two_turn_model())
    ) as restored:
        restored.execute("[second] << Add one.\n")
        assert "'result': 42" in restored.value("second")
    if format == "portable":
        # A portable file nobody vouched for: the id is expired.
        with kedi.load_session(dumped, agent=PydanticAdapter(_two_turn_model())) as untrusted:
            untrusted.execute("[second] << Add one.\n")
            assert "Unknown or expired snapshot_id" in untrusted.value("second")


def test_a_session_with_an_application_tool_has_no_portable_dump(tmp_path: Any) -> None:
    """A cell of a program with application tools leaves artifact history, which a portable
    snapshot cannot carry: such a session, and its sandbox, is dumped in the Python format."""
    import kedi
    from kedi._interactive.persistence import SessionDumpError
    from kedi.agent_adapter.adapters import PydanticAdapter
    from kedi.agent_adapter.conversation import ConversationState

    conversation = ConversationState()
    with kedi.InteractiveSession(
        agent=PydanticAdapter(_two_turn_model()), conversation_state=conversation
    ) as session:
        session.execute("@lookup() -> int:\n  = `7`\n")
        session.execute(SESSION + "> use:\n    lookup\n[first] << Keep 41.\n")
        assert session.value("first") == "kept"
        with pytest.raises(SessionDumpError, match="artifact history"):
            session.dump(tmp_path / "session.kedi-state")
        session.dump(tmp_path / "session.state", format="python")
    conversation.close()


def test_a_served_agent_continues_its_sandbox_after_a_restart(tmp_path: Any) -> None:
    """An A2A session's sandbox is in its stored checkpoint: a second server over the same
    state directory continues it by the id in the restored history."""
    import httpx
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        ToolCallPart,
        ToolReturnPart,
    )
    from pydantic_ai.models.function import FunctionModel

    from kedi.a2a.runtime import prepare_a2a_program
    from kedi.a2a.server import create_a2a_app
    from kedi.agent_adapter.adapters import PydanticAdapter

    def respond(messages: Any, _info: Any) -> ModelResponse:
        prompts = [
            m
            for m in messages
            if isinstance(m, ModelRequest) and m.parts[0].part_kind == "user-prompt"
        ]
        cells = [
            part.content
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == "execute_code"
        ]
        if len(prompts) == 1:
            if not cells:
                return ModelResponse(parts=[ToolCallPart("execute_code", {"code": "kept = 41"})])
            return ModelResponse(parts=[TextPart("kept")])
        if len(cells) == 1:
            call = {"code": "kept + 1", "snapshot_id": cells[0]["snapshot_id"]}
            return ModelResponse(parts=[ToolCallPart("execute_code", call)])
        return ModelResponse(parts=[TextPart(str(cells[1]))])

    source = tmp_path / "agent.kedi"
    source.write_text(
        "> profile: remote:\n"
        "    > approval: allow\n"
        "    > history:\n"
        "        enabled: true\n"
        "    > codemode:\n"
        "        snapshots: enabled\n\n"
        "> export:\n"
        "    remote\n",
        encoding="utf-8",
    )

    async def turn(prompt: str, context_id: str | None) -> tuple[str, str]:
        program = prepare_a2a_program(
            source, entry="remote", model="test", adapter=PydanticAdapter(FunctionModel(respond))
        )
        app = create_a2a_app(
            program,
            public_url="http://127.0.0.1:8000",
            auth=None,
            allow_unauthenticated_loopback=True,
            state_dir=tmp_path / "state",
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1:8000",
                headers={"A2A-Version": "1.0"},
            ) as client,
        ):
            message = {
                "messageId": prompt,
                "role": "ROLE_USER",
                "parts": [{"text": prompt}],
                **({"contextId": context_id} if context_id else {}),
            }
            response = await client.post(
                "/a2a",
                json={
                    "jsonrpc": "2.0",
                    "id": prompt,
                    "method": "SendMessage",
                    "params": {"message": message},
                },
            )
            task = response.json()["result"]["task"]
            assert task["status"]["state"] == "TASK_STATE_COMPLETED", task
            return task["artifacts"][0]["parts"][0]["text"], task["contextId"]

    async def scenario() -> None:
        first, context_id = await turn("first", None)
        assert first == "kept"
        # A second server object: the session comes back from its stored checkpoint.
        second, _ = await turn("second", context_id)
        assert "'result': 42" in second, second

    asyncio.run(scenario())


def test_closing_a_conversation_frees_its_sandbox_snapshots() -> None:
    from kedi.agent_adapter.conversation import ConversationState

    conversation = ConversationState(session_id="closing")
    snapshot_id = _sandbox_in(conversation)
    assert conversation.sandbox_snapshots.holds(snapshot_id)
    conversation.close()
    assert not conversation.sandbox_snapshots.holds(snapshot_id)


def test_a_subagent_child_keeps_its_sandboxes_in_a_store_of_its_own() -> None:
    # Q9: a child's CodeMode run does not take its parent's slots or checkpoint.
    from kedi.agent_adapter.request.context import conversation_sandbox_scope, run_sandbox_snapshots
    from kedi.agent_profile import CodeModeSettings
    from tests.test_subagents import _manager_tools

    adapter, _, tools = _manager_tools()
    settings = CodeModeSettings(enabled=True, snapshots=True)
    stores: list[Any] = []

    async def invoke(*, prompt: str, **kwargs: Any) -> str:
        stores.append(run_sandbox_snapshots(settings))
        return f"child:{prompt}"

    adapter.invoke = invoke  # type: ignore[method-assign]
    parent = SandboxSnapshots()
    with conversation_sandbox_scope(parent):
        _run(lambda: tools["delegate_task"].fn(subagent="worker", task="Look", final_schema=None))
    assert len(stores) == 1 and stores[0] is not parent
