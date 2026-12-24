"""A stop from outside ends a synchronous call of a harness that waits for its own process."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from kedi.agent_adapter.adapters import ACPAdapter, CodexAdapter
from kedi.agent_adapter.adapters.acp import ACPClient
from kedi.agent_adapter.adapters.codex.app_server import CodexAppServerError
from kedi.agent_adapter.cancellation import RunCancellation, RunCancelled, use_run_cancellation
from kedi.agent_adapter.conversation import ConversationState
from kedi.agent_adapter.execution import RunDeadlineExceeded, run_stop, use_run_deadline
from kedi.agent_adapter.hooks import HookExecutionError
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.lang import compile_program, parse_program

FILES = Path(__file__).parent / "files"
TURN_TIMEOUT = 60


def _codex(log: Path) -> CodexAdapter:
    command = (sys.executable, str(FILES / "fake_codex_app_server.py"))
    env = {"KEDI_CODEX_FAKE_LOG": str(log)}
    return CodexAdapter(command=command, env=env, turn_timeout=TURN_TIMEOUT)


def _acp(log: Path) -> ACPAdapter:
    command = (sys.executable, str(FILES / "fake_acp_agent.py"))
    return ACPAdapter(client=ACPClient(command, env={"KEDI_ACP_FAKE_LOG": str(log)}))


# The adapter, a prompt its fake never answers, the message that starts it and the one that ends it.
HARNESSES = [
    pytest.param(_codex, "timeout", "turn/start", "turn/interrupt", id="codex"),
    pytest.param(_acp, "wait", "session/prompt", "session/cancel", id="acp"),
]


def _sent(log: Path, method: str) -> list[dict[str, Any]]:
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    messages = [json.loads(line) for line in lines]
    return [message["params"] for message in messages if message.get("method") == method]


def _wait_for(log: Path, method: str) -> None:
    deadline = time.monotonic() + 30
    while not _sent(log, method):
        assert time.monotonic() < deadline, f"no {method}"
        time.sleep(0.01)


@pytest.mark.parametrize(("harness", "prompt", "start", "end"), HARNESSES)
def test_an_owners_cancellation_ends_a_synchronous_call(
    tmp_path: Path, harness: Callable[[Path], Any], prompt: str, start: str, end: str
) -> None:
    log, owner = tmp_path / "log.jsonl", RunCancellation()
    adapter = harness(log)

    def cancel() -> None:
        _wait_for(log, start)
        owner.cancel()

    canceller = threading.Thread(target=cancel)
    canceller.start()
    with use_run_cancellation(owner), pytest.raises(RunCancelled):
        adapter.invoke_sync(prompt=prompt)
    canceller.join()
    adapter.close()
    assert len(_sent(log, end)) == 1


@pytest.mark.parametrize(("harness", "prompt", "start", "end"), HARNESSES)
def test_a_deadline_ends_a_synchronous_call(
    tmp_path: Path, harness: Callable[[Path], Any], prompt: str, start: str, end: str
) -> None:
    log = tmp_path / "log.jsonl"
    adapter = harness(log)
    adapter.invoke_sync(prompt="This one starts the process.")
    with use_run_deadline(time.monotonic() + 0.5), pytest.raises(RunDeadlineExceeded):
        adapter.invoke_sync(prompt=prompt)
    adapter.close()
    assert len(_sent(log, start)) == 2
    assert len(_sent(log, end)) == 1


@pytest.mark.parametrize(("harness", "prompt", "start", "end"), HARNESSES)
def test_a_cancelled_run_asks_nothing(
    tmp_path: Path, harness: Callable[[Path], Any], prompt: str, start: str, end: str
) -> None:
    log, owner = tmp_path / "log.jsonl", RunCancellation()
    adapter = harness(log)
    owner.cancel()
    with use_run_cancellation(owner), pytest.raises(RunCancelled):
        adapter.invoke_sync(prompt=prompt)
    adapter.close()
    assert not _sent(log, start) and not _sent(log, end)


@pytest.mark.parametrize(
    ("prompt", "seconds", "error"),
    [
        pytest.param("timeout", 0.5, RunDeadlineExceeded, id="stopped"),
        pytest.param("failed-turn", None, CodexAppServerError, id="failed"),
        pytest.param('tool:audit:{"path":"a"}', None, HookExecutionError, id="a tool's error"),
    ],
)
def test_a_run_that_does_not_end_well_leaves_no_turn_in_its_thread(
    tmp_path: Path, prompt: str, seconds: float | None, error: type[Exception]
) -> None:
    log, conversation = tmp_path / "log.jsonl", ConversationState(session_id="turns")
    adapter = _codex(log)

    def audit(path: str) -> None:
        raise HookExecutionError(event="pre_tool_use", handler_name="audit", cause=OSError(path))

    def ask(text: str) -> str:
        with conversation.adapter_turn("codex") as turn, adapter.conversation_scope(turn):
            return adapter.invoke_sync(prompt=text)

    with adapter.tool_scope((ToolSpec(fn=audit, name="audit", risk="read_only"),)):
        assert ask("first") == '{"answer": "first"}'
        deadline = None if seconds is None else time.monotonic() + seconds
        with use_run_deadline(deadline), pytest.raises(error):
            ask(prompt)
        assert ask("third") == '{"answer": "third"}'
    adapter.close()
    assert [turn["threadId"] for turn in _sent(log, "turn/start")] == ["thread-1"] * 3
    assert _sent(log, "thread/revert") == [{"threadId": "thread-1", "beforeTurnId": "turn-2"}]


SESSION = """> profile: helper:
  > instructions: Be brief.

> session [chat]: helper:
  >> timeout
`running()`
> interrupt: chat:
  >> Answer this instead.
> loop [event]: `chat`:
  `seen.append(event.kind)`
  > if: `event.kind in ("turn_complete", "error")`:
    > close: chat
> close [result]: chat
= `[turn.text for turn in result.transcript]`
"""


def test_interrupt_cuts_a_sessions_turn_on_a_harness(tmp_path: Path) -> None:
    log, seen = tmp_path / "log.jsonl", []
    adapter = _codex(log)
    names = {"seen": seen, "running": lambda: _wait_for(log, "turn/start")}
    program = compile_program(parse_program(SESSION), agent=adapter, runtime_globals=names)
    begun = time.monotonic()
    assert program.run_main() == [
        "timeout",
        "Answer this instead.",
        '{"answer": "Answer this instead."}',
    ]
    assert time.monotonic() - begun < TURN_TIMEOUT  # The turn was cut, and did not time out.
    adapter.close()
    assert seen == ["interrupted", "text", "turn_complete"]
    # The first turn is in no conversation: its thread is gone, and the next turn has its own.
    assert [turn["threadId"] for turn in _sent(log, "turn/start")] == ["thread-1", "thread-2"]
    assert _sent(log, "thread/delete")[0] == {"threadId": "thread-1"}


def test_a_cancellation_that_no_owner_asked_for_stays_as_it_is() -> None:
    with pytest.raises(asyncio.CancelledError), run_stop():
        raise asyncio.CancelledError
