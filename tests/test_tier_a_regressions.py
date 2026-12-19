"""Regression tests for the Tier-A concurrency fixes (PR #50 review cycle).

Each test pins one merge-gate fix so a future change can't silently reintroduce the bug:

- A1  ``KEDI_PARALLEL`` parsing (covered in ``test_nonblocking_coverage.py``).
- A2  JobManager retry classifies on the *original* provider error (unwraps ``__kedi_cause__``).
- A3  the depth-0 drain runs even when a procedure body raises, without masking the body error.
- A4  a re-entrant ``schedule`` honors not-yet-ready deps instead of running inline (no deadlock).
- A5  a cancelled Future settles ``map``/``drain`` loudly instead of hanging forever.
- A6  a failed ``pool.submit`` surfaces on the result Future instead of leaving it pending.
- A7  the value-env is snapshot by value at schedule time (later writes don't leak into a worker).
- A8  the interpreter-routing self-check runs once in ``ThreadEngine.__init__``.
- A9  shared parallel engines are cached by worker count (no sticky first-pool-size).
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import CancelledError, Future
from contextvars import ContextVar

import pytest

import kedi.core.engines as core_engines_module
import kedi.engine as engine_mod
from kedi.engine import JobManagerEngine, RetryPolicy, ThreadEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.promise import KediPromise
from tests.mock_adapter import MockAdapter


class RateLimitError(Exception):
    """Type name contains 'ratelimit' → classified as a retryable transient error."""


# --- A2: retry classification unwraps the wrapped provider error ----------------------------


def test_a2_is_retryable_unwraps_original() -> None:
    policy = RetryPolicy()
    # core's _job wraps every provider error in KediExecutionError, keeping the provider error on
    # `.original`. is_retryable must classify on the original, not the (terminal) wrapper.
    wrapped = KediExecutionError("wrapped provider failure", original=RateLimitError())
    assert policy.is_retryable(wrapped)

    plain = KediExecutionError("our own validation error")  # no provider cause → terminal
    assert not policy.is_retryable(plain)


def test_a2_job_manager_retries_wrapped_transient() -> None:
    # End-to-end: a job that raises a KediExecutionError wrapping a transient must be retried.
    eng = JobManagerEngine(max_workers=2, _sleep=lambda _d: None)
    calls = {"n": 0}

    def job() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise KediExecutionError("boom", original=RateLimitError())
        return "ok"

    assert eng.schedule([], job).result() == "ok"
    assert calls["n"] == 3  # retried twice, succeeded on the third attempt


# --- A3: drain runs on exceptional exit without masking the primary error -------------------


class AlwaysFailAdapter(MockAdapter):
    def produce_sync(self, *, template: str, output_schema=None, **kwargs):  # type: ignore[override]
        raise RuntimeError("template boom")


class StartedThenFailAdapter(MockAdapter):
    """Signals that the template is running, then fails it a little later."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()

    def produce_sync(self, *, template: str, output_schema=None, **kwargs):  # type: ignore[override]
        self.started.set()
        threading.Event().wait(0.2)
        raise RuntimeError("template boom")


def test_a3_drain_runs_on_exceptional_exit_and_preserves_primary(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The procedure schedules a (failing) template, which is running when its body raises. The
    # depth-0 drain must still run on the exceptional exit, await the running job, and LOG its
    # failure rather than mask the body's primary error. (A job that had not started yet would be
    # cancelled instead, #448.)
    src = (
        "@gen():\n"
        "  >> failing [x]\n"
        "  ```\n"
        "  started.wait(5)\n"
        '  raise RuntimeError("body boom")\n'
        "  ```\n"
        "  = done\n\n"
        "= <gen()>\n"
    )
    adapter = StartedThenFailAdapter()
    rt = compile_program(
        parse_program(src),
        adapter=adapter,
        engine=ThreadEngine(2),
        runtime_globals={"started": adapter.started},
    )
    with caplog.at_level(logging.ERROR, logger="kedi"):
        with pytest.raises(BaseException):
            rt.run_main()
    # The drain-after-primary branch only fires when the body already raised AND the drain found a
    # failure — its log is direct evidence that the primary error was preserved, not masked.
    assert any("during drain after a primary error" in rec.message for rec in caplog.records)


def test_a3_drain_does_not_log_the_failure_that_is_the_primary_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The failed template is itself the primary error: reading <x> raises it, and the drain then
    # meets the same failure. It is reported once, by the raise, with no second traceback.
    src = ">> failing [x]\n= <x>\n"
    rt = compile_program(parse_program(src), adapter=AlwaysFailAdapter(), engine=ThreadEngine(2))
    with caplog.at_level(logging.ERROR, logger="kedi"):
        with pytest.raises(KediExecutionError, match="template boom"):
            rt.run_main()
    assert not any("during drain" in rec.message for rec in caplog.records)


# --- A4: re-entrant schedule honors not-yet-ready deps --------------------------------------


def test_a4_reentrant_schedule_defers_until_deps_done() -> None:
    eng = ThreadEngine(2)
    eng._local.on_worker = True  # simulate a tool issuing a nested template on a worker thread
    dep: Future = Future()  # not done yet
    ran: list[int] = []

    def job() -> str:
        ran.append(1)
        return "ok"

    result = eng.schedule([dep], job)
    assert ran == []  # must NOT run inline while a dep is unresolved
    assert not result.done()

    dep.set_result({"k": 1})  # deps ready → continuation fires
    assert result.result() == "ok"
    assert ran == [1]


def test_a4_reentrant_schedule_runs_inline_when_deps_done() -> None:
    eng = ThreadEngine(2)
    eng._local.on_worker = True
    dep: Future = Future()
    dep.set_result({"k": 1})  # already done
    result = eng.schedule([dep], lambda: "v")
    assert result.done()  # ran inline, no pool round-trip
    assert result.result() == "v"


def test_a4_reentrant_continuation_keeps_context_and_kedi_worker_affinity() -> None:
    marker: ContextVar[str] = ContextVar("marker", default="missing")
    eng = ThreadEngine(2)
    eng._local.on_worker = True
    dep: Future = Future()
    token = marker.set("request-context")
    try:
        result = eng.schedule(
            [dep],
            lambda: (marker.get(), threading.current_thread().name),
        )
    finally:
        marker.reset(token)

    completer = threading.Thread(target=lambda: dep.set_result(None), name="foreign-completer")
    completer.start()
    completer.join(timeout=1)

    context_value, thread_name = result.result(timeout=2)
    assert context_value == "request-context"
    assert thread_name.startswith("kedi-llm")


def test_a4_cancelled_queued_continuation_never_runs() -> None:
    eng = ThreadEngine(1)
    eng._local.on_worker = True
    dep: Future = Future()
    ran = threading.Event()
    result = eng.schedule([dep], lambda: ran.set())

    assert result.cancel()
    dep.set_result(None)
    barrier = eng.schedule([], lambda: None)
    barrier.result(timeout=2)

    assert result.cancelled()
    assert not ran.is_set()


def test_a4_cancelled_job_already_queued_on_pool_never_runs() -> None:
    eng = ThreadEngine(1)
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    ran = threading.Event()

    def block_worker() -> None:
        blocker_started.set()
        assert release_blocker.wait(timeout=2)

    blocker = eng.schedule([], block_worker)
    assert blocker_started.wait(timeout=1)
    result = eng.schedule([], lambda: ran.set())
    assert result.cancel()
    release_blocker.set()
    blocker.result(timeout=2)
    barrier = eng.schedule([], lambda: None)
    barrier.result(timeout=2)

    assert result.cancelled()
    assert not ran.is_set()


def test_a4_submit_failure_does_not_overwrite_concurrent_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = ThreadEngine(1)
    dep: Future = Future()
    submit_started = threading.Event()
    allow_failure = threading.Event()

    def fail_submit(_job: object) -> None:
        submit_started.set()
        assert allow_failure.wait(timeout=2)
        raise RuntimeError("submit failed")

    monkeypatch.setattr(eng._pool, "submit", fail_submit)
    result = eng.schedule([dep], lambda: None)
    completer = threading.Thread(target=lambda: dep.set_result(None))
    completer.start()
    assert submit_started.wait(timeout=1)
    assert result.cancel()
    allow_failure.set()
    completer.join(timeout=1)

    assert result.cancelled()


# --- A5: a cancelled Future settles map/drain loudly instead of hanging ----------------------


def test_a5_map_settles_on_cancelled_source() -> None:
    src: Future = Future()
    assert src.cancel()  # cancellable while never submitted
    promise = KediPromise(src, "k")
    derived = promise.map(lambda v: v + 1)
    with pytest.raises(CancelledError):
        derived.resolve()  # derived was settled with the CancelledError, not left pending


def test_a5_drain_surfaces_cancelled_outstanding_future() -> None:
    rt = compile_program(parse_program("= done\n"), adapter=MockAdapter(), engine=ThreadEngine(2))
    cancelled: Future = Future()
    assert cancelled.cancel()
    rt._register_outstanding(cancelled)
    with pytest.raises(CancelledError):
        rt.drain()  # the cancelled job surfaces as an error rather than blocking forever


def test_a5_concurrent_invocations_only_drain_their_own_work() -> None:
    rt = compile_program(parse_program("= done\n"), adapter=MockAdapter(), engine=ThreadEngine(2))
    first_future: Future = Future()
    second_future: Future = Future()
    first_registered = threading.Event()
    second_registered = threading.Event()
    results: dict[str, object] = {}
    errors: dict[str, BaseException] = {}

    def procedure(future: Future, registered: threading.Event, value: str) -> str:
        rt._register_outstanding(future)
        registered.set()
        return value

    def invoke(name: str, future: Future, registered: threading.Event) -> None:
        try:
            results[name] = rt._invoke_procedure(procedure, (future, registered, name))
        except BaseException as exc:  # noqa: BLE001 - assert invocation-specific propagation
            errors[name] = exc

    first = threading.Thread(
        target=invoke,
        args=("first", first_future, first_registered),
    )
    second = threading.Thread(
        target=invoke,
        args=("second", second_future, second_registered),
    )
    first.start()
    second.start()
    assert first_registered.wait(timeout=1)
    assert second_registered.wait(timeout=1)

    first_future.set_result(None)
    first.join(timeout=1)
    assert not first.is_alive()
    assert second.is_alive()
    assert results["first"] == "first"
    assert "first" not in errors

    second_future.set_exception(RuntimeError("second invocation failed"))
    second.join(timeout=1)
    assert not second.is_alive()
    assert isinstance(errors["second"], RuntimeError)


# --- A6: a failed pool.submit surfaces on the result Future ----------------------------------


def test_a6_schedule_surfaces_pool_submit_failure() -> None:
    eng = ThreadEngine(2)
    eng.shutdown()  # the pool now rejects new submissions
    dep: Future = Future()
    dep.set_result({"k": 1})  # deps ready → _submit runs immediately
    result = eng.schedule([dep], lambda: "v")
    with pytest.raises(RuntimeError):
        result.result(timeout=2)  # submit failure mirrored onto the Future, not a hang


# --- A7: the value-env is snapshot by value at schedule time --------------------------------


class EnvProbeAdapter(MockAdapter):
    """Records the worker's view of ``_current_env`` after a controlled delay."""

    def __init__(self, runtime_box: dict, started: threading.Event, release: threading.Event):
        super().__init__()
        self._box = runtime_box
        self._started = started
        self._release = release
        self.seen_marker: object = "UNSET"

    def produce_sync(self, *, template: str, output_schema=None, **kwargs):  # type: ignore[override]
        self._started.set()
        self._release.wait(2)  # park the worker until the main thread has mutated the live env
        env = self._box["rt"]._current_env.get()
        self.seen_marker = (env or {}).get("marker", "MISSING")
        return super().produce_sync(template=template, output_schema=output_schema, **kwargs)


def test_a7_env_snapshot_isolates_worker_from_later_writes() -> None:
    # marker="first" is set, the template is scheduled (snapshot taken), THEN the live env's marker
    # is rewritten. A by-value snapshot means the parked worker still sees "first".
    src = (
        "[marker] = first\n"
        "@gen():\n"
        "  >> tmpl [out]\n"
        "  ```\n"
        '  marker = marker + "-second"\n'
        "  ```\n"
        "  = done\n\n"
        "= <gen()>\n"
    )
    started = threading.Event()
    release = threading.Event()
    box: dict = {}
    adapter = EnvProbeAdapter(box, started, release)
    rt = compile_program(parse_program(src), adapter=adapter, engine=ThreadEngine(2))
    box["rt"] = rt

    outcome: dict = {}

    def go() -> None:
        try:
            outcome["result"] = rt.run_main()
        except BaseException as exc:  # noqa: BLE001 - surfaced via the assertion below
            outcome["error"] = exc

    worker = threading.Thread(target=go)
    worker.start()
    assert started.wait(2), "worker never reached produce_sync"
    release.set()
    worker.join(5)

    assert "error" not in outcome, outcome.get("error")
    assert adapter.seen_marker == "first"  # the later "second" write did not leak into the worker


# --- A8: the routing self-check runs once in ThreadEngine.__init__ --------------------------


def test_a8_thread_engine_runs_routing_check_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kedi.lang.compiler.environment as env_mod

    monkeypatch.setattr(engine_mod, "_ROUTING_CHECKED", False)
    calls: list[int] = []
    monkeypatch.setattr(env_mod, "assert_kedienv_routing", lambda: calls.append(1))

    ThreadEngine(2)
    assert calls == [1]  # checked on first construction (even a directly-built engine)
    ThreadEngine(2)
    assert calls == [1]  # once-flagged: not re-run on the second construction


# --- A9: shared parallel engines are cached by worker count ---------------------------------


def test_a9_shared_engine_cached_by_worker_count() -> None:
    e4a = core_engines_module.shared_thread_engine(max_workers=4)
    e4b = core_engines_module.shared_thread_engine(max_workers=4)
    e7 = core_engines_module.shared_thread_engine(max_workers=7)
    assert e4a is e4b  # same worker count → reused
    assert e4a is not e7  # different worker count → a distinct pool, not the sticky first one
