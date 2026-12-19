"""A failure stops an invocation's jobs that have not started (#448).

On success every scheduled template still runs, consumed or not. Once a failure is seen (a
drained job failed, or the body raised), the invocation's jobs that have not started are
cancelled and new ones do not start; running jobs finish, and the first failure is raised.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from kedi.engine import ThreadEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from tests.mock_adapter import MockAdapter


class ScriptedAdapter(MockAdapter):
    """Fails a template that says FAIL, holds one that says slow, answers the rest."""

    def __init__(self, *, fail: bool = True, hold: float = 0.3) -> None:
        super().__init__()
        self.fail = fail
        self.hold = hold
        self.started = threading.Event()

    def produce_sync(self, *, template: str, output_schema=None, **kwargs: Any):  # type: ignore[override]
        if "slow" in template:
            self.started.set()
            time.sleep(self.hold)
        if self.fail and "FAIL" in template:
            with self._record_lock:
                self.request_calls.append(template)
            raise RuntimeError("first template failed")
        return super().produce_sync(template=template, output_schema=output_schema, **kwargs)

    def ran(self, word: str) -> bool:
        return any(word in call for call in self.request_calls)


def test_a_failed_job_cancels_the_jobs_that_have_not_started() -> None:
    # One worker. The job after the failure may start before the drain sees it, so it holds the
    # worker long enough for the drain to begin; the two after it never start. A job that
    # finished before the drain began cannot be cancelled.
    src = ">> FAIL job [w]\n>> slow second job [x]\n>> third job [y]\n>> fourth job [z]\n"
    adapter = ScriptedAdapter(hold=1.0)
    runtime = compile_program(parse_program(src), adapter=adapter, engine=ThreadEngine(1))

    with pytest.raises(KediExecutionError, match="first template failed"):
        runtime.run_main()

    assert not adapter.ran("third job") and not adapter.ran("fourth job")


def test_a_failure_cancels_an_earlier_job_still_waiting_for_its_dependency(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The second job comes before the failing one but waits for the slow first job, so it has
    # not started when the failure is seen. It is cancelled, as in a task group; the running
    # first job finishes. The run happens on a thread so a hang fails instead of stalling.
    src = ">> slow first job [a]\n>> second job after <a> [b]\n>> FAIL job [c]\n"
    adapter = ScriptedAdapter(hold=1.0)
    runtime = compile_program(parse_program(src), adapter=adapter, engine=ThreadEngine(2))
    outcome: dict[str, BaseException] = {}

    def run() -> None:
        try:
            runtime.run_main()
        except BaseException as exc:  # noqa: BLE001 - asserted below
            outcome["error"] = exc

    runner = threading.Thread(target=run)
    runner.start()
    runner.join(10)

    assert not runner.is_alive()
    assert isinstance(outcome.get("error"), KediExecutionError)
    assert "first template failed" in str(outcome["error"])
    assert adapter.ran("slow first job")
    assert not adapter.ran("second job")
    assert "Suppressed additional template failure" not in caplog.text


def test_a_body_failure_cancels_the_jobs_that_have_not_started() -> None:
    src = (
        ">> slow job [a]\n"
        ">> second job [b]\n"
        ">> third job [c]\n"
        "```\n"
        "started.wait(5)\n"
        'raise ValueError("body failed")\n'
        "```\n"
    )
    adapter = ScriptedAdapter()
    runtime = compile_program(
        parse_program(src),
        adapter=adapter,
        engine=ThreadEngine(1),
        runtime_globals={"started": adapter.started},
    )

    with pytest.raises(KediExecutionError, match="body failed"):
        runtime.run_main()

    # The running job finishes; the queued ones never start.
    assert adapter.ran("slow job")
    assert not adapter.ran("second job") and not adapter.ran("third job")


def test_a_successful_run_still_runs_every_template() -> None:
    src = ">> first job [x]\n>> second job [y]\n>> third job [z]\n= done\n"
    adapter = ScriptedAdapter()
    runtime = compile_program(parse_program(src), adapter=adapter, engine=ThreadEngine(1))

    assert runtime.run_main() == "done"
    assert all(adapter.ran(word) for word in ("first job", "second job", "third job"))


def test_the_next_run_after_a_failed_one_starts_its_jobs() -> None:
    src = ">> FAIL job [w]\n>> second job [x]\n>> third job [y]\n>> fourth job [z]\n"
    adapter = ScriptedAdapter()
    runtime = compile_program(parse_program(src), adapter=adapter, engine=ThreadEngine(1))
    with pytest.raises(KediExecutionError):
        runtime.run_main()

    adapter.fail = False
    adapter.request_calls.clear()
    runtime.run_main()

    assert all(adapter.ran(word) for word in ("FAIL job", "second job", "third job", "fourth job"))


def test_another_run_on_the_same_engine_keeps_its_jobs() -> None:
    engine = ThreadEngine(2)
    failing = ScriptedAdapter()
    healthy = ScriptedAdapter(fail=False)
    healthy_src = ">> slow one [a]\n>> slow two [b]\n>> slow three [c]\n= done\n"
    healthy_runtime = compile_program(parse_program(healthy_src), adapter=healthy, engine=engine)
    failing_runtime = compile_program(
        parse_program(">> FAIL job [w]\n>> second job [x]\n"), adapter=failing, engine=engine
    )
    results: dict[str, Any] = {}
    other = threading.Thread(target=lambda: results.update(value=healthy_runtime.run_main()))
    other.start()
    assert healthy.started.wait(5)

    with pytest.raises(KediExecutionError):
        failing_runtime.run_main()
    other.join(10)

    assert results == {"value": "done"}
    assert all(healthy.ran(word) for word in ("slow one", "slow two", "slow three"))


def test_a_failed_owner_admits_no_new_work() -> None:
    # A drained template that schedules more work after the failure registers it here.
    from concurrent.futures import Future

    runtime = compile_program(
        parse_program("= done\n"), adapter=MockAdapter(), engine=ThreadEngine(2)
    )
    late: Future = Future()
    runtime._failed_owners.add(runtime._outstanding_owner())
    runtime._register_outstanding(late)
    assert late.cancelled()


def test_a_failure_callback_after_the_drain_ended_leaves_the_owner_clean() -> None:
    # A Future wakes its waiters before it runs its done callbacks, so the drain can end first.
    from concurrent.futures import Future

    runtime = compile_program(
        parse_program("= done\n"), adapter=MockAdapter(), engine=ThreadEngine(2)
    )
    held = threading.Event()
    release = threading.Event()
    failing: Future = Future()

    def hold(_future: Future) -> None:
        held.set()
        release.wait(5)

    failing.add_done_callback(hold)  # runs before the drain's own callback
    runtime._register_outstanding(failing)

    def fail_once_the_drain_waits() -> None:
        while len(failing._done_callbacks) < 2:  # the drain has attached its own callback
            time.sleep(0.001)
        failing.set_exception(RuntimeError("late"))

    failer = threading.Thread(target=fail_once_the_drain_waits)

    failer.start()
    with pytest.raises(RuntimeError, match="late"):
        runtime.drain()
    assert held.wait(5)
    release.set()
    failer.join(5)

    assert runtime._outstanding_owner() not in runtime._failed_owners


def test_an_early_return_in_a_branch_still_runs_every_template() -> None:
    # A return is not a failure: the drain after it cancels nothing.
    src = (
        "@p():\n"
        "  >> slow first job [a]\n"
        "  >> second job [b]\n"
        "  >> third job [c]\n"
        "  > if: `True`:\n"
        "    = early\n"
        "  = late\n\n"
        "= <p()>\n"
    )
    adapter = ScriptedAdapter(fail=False)
    runtime = compile_program(parse_program(src), adapter=adapter, engine=ThreadEngine(1))

    assert runtime.run_main() == "early"
    assert all(adapter.ran(word) for word in ("slow first job", "second job", "third job"))
