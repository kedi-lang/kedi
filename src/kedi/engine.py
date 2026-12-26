"""Execution engines for Kedi template jobs.

An engine decides *when* a produce job (one LLM request + validation) runs and how its
result Future is fulfilled. The promise/dataflow layer (``promise.py``) decides *readiness*
(a job's dependency promises must resolve first); the engine decides *admission*.

- :class:`SequentialEngine` (opt-out of concurrency) runs each job inline the moment it is
  scheduled and returns an already-completed Future.
- :class:`ThreadEngine` (the default) schedules each job as a continuation of its dependency Futures
  (via :func:`when_all`, so no worker ever blocks waiting on a dependency) and runs it on a worker
  thread under a snapshot of the submitting context. A bounded number of jobs is at work at a
  time. A job that a worker's own thread schedules runs there, inline.
  A job can still wait in the middle of its code: a tool of its request, or Python in a map's body,
  uses the answer of another request. Such a wait goes through :func:`waiting`: the job is not at
  work meanwhile, so another one can be, and what it waits for goes first. Workers that all wait
  for queued jobs would otherwise wait for ever.

- :class:`JobManagerEngine` (opt-in, for real rate-limited LLMs) layers an adaptive controller on
  :class:`ThreadEngine`: AIMD concurrency, retry of transient/throttle failures with exponential
  backoff + full jitter, and a circuit breaker. Mock-backed tests use :class:`ThreadEngine` (no
  rate limits); the controller's pure pieces are unit-tested directly.
"""

from __future__ import annotations

import contextvars
import random
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import partial
from typing import Any, Callable, Generator, Sequence

from .promise import DependentFuture, when_all
from .utils import is_integer

__all__ = [
    "Engine",
    "SequentialEngine",
    "ThreadEngine",
    "JobManagerEngine",
    "RetryPolicy",
    "AIMDLimiter",
    "CircuitBreaker",
    "CircuitOpenError",
    "EndlessWaitError",
    "leave_job",
    "waiting",
]

Job = Callable[[], Any]


class Engine:
    """Engine interface. ``parallel`` flags whether promises should flow through the env."""

    parallel: bool = False

    def schedule(self, deps: Sequence[Future], job: Job) -> Future:  # pragma: no cover - iface
        raise NotImplementedError

    def shutdown(self) -> None:  # pragma: no cover - iface
        pass

    def schedule_control(self, job: Job, deps: Sequence[Future] = ()) -> Future:
        """Run orchestration once, without applying model retry policies to its side effects."""
        return self.schedule(deps, job)

    def wait(self, future: Future) -> Any:
        """The result of other work of the program."""
        with waiting(future):
            return future.result()


class SequentialEngine(Engine):
    """Run each job inline and return a completed Future (today's behavior)."""

    parallel = False

    def schedule(self, deps: Sequence[Future], job: Job) -> Future:
        fut: Future = Future()
        try:
            fut.set_result(job())
        except BaseException as exc:  # noqa: BLE001 - mirror onto the Future for uniform handling
            fut.set_exception(exc)
        return fut

    def shutdown(self) -> None:
        return None


class _Job(DependentFuture):
    """A scheduled job, and the Future of what it gives: it runs once, after what it needs."""

    def __init__(self, engine: ThreadEngine, needs: Sequence[Future]) -> None:
        super().__init__(needs)
        self.engine = engine
        self.wanted = False
        """Whether a job that runs waits for it, or for what needs it."""
        self.waits: list[tuple[Future, ...]] = []
        """What its own code waits for, in each place that does: the tools of a request can at the
        same time."""


class EndlessWaitError(RuntimeError):
    """The program's code waits for an answer that comes only after the code itself."""


_running_job: contextvars.ContextVar[_Job | None] = contextvars.ContextVar(
    "kedi_running_job", default=None
)
"""The job this code runs in, also in a tool of its request, on whatever thread that runs."""

_left_job: contextvars.ContextVar[_Job | None] = contextvars.ContextVar(
    "kedi_left_job", default=None
)
"""The job this code was started in and does not belong to: see :func:`leave_job`."""


def running_job() -> Future | None:
    """The job this code runs in; none on the program's main line."""
    return _running_job.get()


def leave_job() -> None:
    """What runs in this context from now on goes on by itself, a subagent or a live session: the
    job it was started in can end before it."""
    _left_job.set(_running_job.get())


@contextmanager
def waiting(*futures: Future, answer: str | None = None) -> Generator[None, None, None]:
    """Around a wait for all of ``futures``, which other work of the program settles.

    A job in which the program's code waits so holds a worker and does nothing with it. It lets
    another one work meanwhile, first of all what the futures need. (In a tool, a wait for
    something that is no job, such as a subagent's end, is part of the request's own work.) If one
    of them needs the job itself, the wait would never end, and raises instead. ``answer``: its
    name in the program, if it is one."""
    job = _running_job.get()
    if job is None or not any(
        isinstance(future, DependentFuture) or job.engine._on_worker()
        for future in futures
        if not future.done()
    ):
        yield
        return
    belongs = job is not _left_job.get()
    # Of two waits that need each other, at least the second one finds the first one here.
    goes_on = job.engine._waits(job, futures if belongs else ())
    try:
        if _put_first(futures, job) and belongs:
            raise EndlessWaitError(
                f"This code waits for {f'the answer <{answer}>' if answer else 'an answer'}, which "
                "needs the request, or the item of a map, that the code runs in. Neither could "
                "ever go on. Use the answer after it."
            )
        # Told by whoever settles the last one, before it looks for more to do: the waiting thread
        # wakes up later than that.
        when_all(futures, goes_on)
        yield
    finally:
        goes_on()


def _put_first(futures: Sequence[Future], waiter: _Job) -> bool:
    """All that is to be done before the futures goes first. Returns whether ``waiter`` is among
    that."""
    found = False
    engines = {waiter.engine}
    seen: set[Future] = set()
    ahead = [*futures]
    while ahead:
        item = ahead.pop()
        if item.done() or item in seen:
            continue
        seen.add(item)
        found = found or item is waiter
        if not isinstance(item, DependentFuture):
            continue
        ahead += item.needs
        if isinstance(item, _Job):
            ahead += [future for waits in [*item.waits] for future in waits]
            job = item
        elif isinstance(item.source, _Job):  # it is to begin for that, not to be done
            ahead += item.source.needs
            job = item.source
        else:
            continue
        job.engine._goes_first(job)
        engines.add(job.engine)
    for engine in engines:
        engine._start_jobs()
    return found


_ROUTING_CHECKED = False


class ThreadEngine(Engine):
    """Run jobs concurrently, gated on their dependency Futures. ``max_workers`` of them are at
    work at a time: a job that waits for another one is not (see :func:`waiting`). It goes on as
    soon as that one is done, without asking again, so for a moment there can be more."""

    parallel = True

    def __init__(self, max_workers: int = 8) -> None:
        if not is_integer(max_workers) or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        global _ROUTING_CHECKED
        if not _ROUTING_CHECKED:
            # Refuse parallel mode loudly if lazy promise resolution can't work on this interpreter.
            # Runs once for ANY parallel engine — including ones constructed directly or passed via
            # compile_program(engine=...) — not just shared_thread_engine().
            from .lang.compiler.environment import assert_kedienv_routing

            assert_kedienv_routing()
            _ROUTING_CHECKED = True
        self._max_workers = max_workers
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="kedi-llm")
        self._local = threading.local()
        self._lock = threading.Lock()
        self._closed = False
        self._running: set[_Job] = set()
        # The jobs that have all they need, in the order in which they got it, each with the code
        # that runs it. Those that a running job waits for are apart.
        self._ready: OrderedDict[_Job, Callable[[], None]] = OrderedDict()
        self._wanted: OrderedDict[_Job, Callable[[], None]] = OrderedDict()

    def schedule(self, deps: Sequence[Future], job: Job) -> Future:
        return self._schedule(deps, job, inline=self._on_worker())

    def schedule_control(self, job: Job, deps: Sequence[Future] = ()) -> Future:
        # A group dispatcher must register siblings before executing any arm,
        # including when the dispatcher is already running on this engine.
        return self._schedule(deps, job, inline=False)

    def _on_worker(self) -> bool:
        return getattr(self._local, "on_worker", False)

    def _schedule(self, deps: Sequence[Future], code: Job, *, inline: bool) -> Future:
        job = _Job(self, deps)
        context = contextvars.copy_context()

        def run() -> None:
            if not job.set_running_or_notify_cancel():
                return
            job.needs = ()
            before, self._local.on_worker = self._on_worker(), True
            try:
                job.set_result(context.run(code))
            except BaseException as exc:  # noqa: BLE001
                job.set_exception(exc)
            finally:
                self._local.on_worker = before

        # Re-entrant (a map's body on a worker issued this template): run inline ONLY when every
        # dep is already resolved. Otherwise schedule it as a continuation, never as a blocking
        # wait inside a worker, and never on the foreign thread that completed the last one.
        if inline and all(dep.done() for dep in deps):
            run()
        else:
            context.run(_running_job.set, job)
            when_all(deps, partial(self._is_ready, job, run))
        return job

    def _is_ready(self, job: _Job, run: Callable[[], None]) -> None:
        with self._lock:
            closed = self._closed
            if not closed:
                (self._wanted if job.wanted else self._ready)[job] = run
        if closed:
            _refuse(job, RuntimeError("cannot schedule new jobs after shutdown"))
        self._start_jobs()

    def _goes_first(self, job: _Job) -> None:
        with self._lock:
            job.wanted = True
            if job in self._ready:
                self._wanted[job] = self._ready.pop(job)

    def _waits(self, job: _Job, futures: tuple[Future, ...]) -> Callable[[], None]:
        """The job waits for ``futures`` from now on, until the returned function is called."""
        place = [futures]

        def goes_on() -> None:
            with self._lock:
                if place:
                    job.waits.remove(place.pop())

        with self._lock:
            job.waits.append(futures)
        return goes_on

    def _at_most(self) -> int:
        """How many jobs are at work at a time."""
        return self._max_workers

    def _next(self) -> tuple[_Job, Callable[[], None]] | None:
        """The next job that may start, if one may. It counts as running then. (Under the lock.)

        One that a running job waits for starts as soon as fewer than the limit are at work. The
        others start as long as fewer than that run at all, or else a map would open all its
        iterations just to have them wait for the same answer. And one starts when all jobs wait:
        for something that nobody knows to need it."""
        at_work = sum(not job.waits for job in self._running)
        if self._wanted and at_work < self._at_most():
            jobs = self._wanted
        elif self._ready and (len(self._running) < self._at_most() or not at_work):
            jobs = self._ready
        else:
            return None
        job, run = jobs.popitem(last=False)
        self._running.add(job)
        return job, run

    def _start_jobs(self) -> None:
        """Give a thread to each job that may start now."""
        while True:
            with self._lock:
                started = self._next()
                # The pool has a thread for as many as that. One more runs beside jobs that wait.
                in_pool = len(self._running) <= self._max_workers
            if started is None:
                return
            work = partial(self._work, *started)
            try:
                if in_pool:
                    self._pool.submit(work)
                else:
                    threading.Thread(target=work, name="kedi-llm-beside").start()
            except RuntimeError as error:  # the interpreter ends, or has no thread left to give
                job, _ = started
                with self._lock:
                    self._running.discard(job)
                _refuse(job, error)

    def _work(self, job: _Job, run: Callable[[], None]) -> None:
        try:
            run()
        finally:
            with self._lock:
                self._running.discard(job)
            self._start_jobs()

    def shutdown(self) -> None:
        """Take no more jobs, and wait for those that are there."""
        with self._lock:
            self._closed = True
            jobs = [*self._running, *self._wanted, *self._ready]
        wait(jobs)
        self._pool.shutdown(wait=True)


def _refuse(job: _Job, error: Exception) -> None:
    """A job that cannot run fails, so that nobody waits for it for ever."""
    if job.set_running_or_notify_cancel():
        job.set_exception(error)


# ---------------------------------------------------------------------------------------------
# Adaptive job-manager controller (for real, rate-limited LLM backends)
# ---------------------------------------------------------------------------------------------

# Substrings identifying retryable (transient / throttle) failures, matched against the
# exception's type name. Provider libraries aren't imported, so we classify structurally.
_RETRYABLE_NAME_HINTS = (
    "ratelimit",
    "timeout",
    "timederror",  # asyncio.TimeoutError / TimeoutError
    "connection",
    "serviceunavailable",
    "apiconnection",
    "internalserver",
    "overloaded",
    "toomanyrequests",
)
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class CircuitOpenError(RuntimeError):
    """Raised when the circuit breaker is open (too many consecutive failures)."""


class RetryPolicy:
    """Classifies failures and computes exponential backoff with full jitter."""

    def __init__(
        self,
        *,
        max_attempts: int = 6,
        base_delay: float = 0.5,
        max_delay: float = 60.0,
        deadline: float = 120.0,
    ) -> None:
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.deadline = deadline

    def is_retryable(self, exc: BaseException) -> bool:
        from .errors import KediExecutionError

        # Core wraps provider errors in KediExecutionError before the engine sees them; classify on
        # the ORIGINAL provider exception (kept on `.original`) so a 429/timeout still retries.
        if isinstance(exc, KediExecutionError) and isinstance(exc.original, BaseException):
            exc = exc.original
        if not isinstance(exc, Exception):
            return False
        # Our own validation / unsupported-feature errors are terminal — never retry them.
        if isinstance(exc, (KediExecutionError, ValueError, TypeError, KeyError)):
            return False
        # Only the standard HTTP ``status_code`` is treated as a status (not ``.code``, which many
        # non-HTTP exceptions use for unrelated values — e.g. socket/sqlite error numbers).
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and status in _RETRYABLE_STATUS:
            return True
        if isinstance(status, int):  # an explicit non-retryable HTTP status (e.g. 400/401/403)
            return False
        name = type(exc).__name__.lower()
        return any(hint in name for hint in _RETRYABLE_NAME_HINTS)

    def backoff(self, attempt: int, *, retry_after: float | None = None) -> float:
        """Full-jitter exponential backoff for ``attempt`` (0-based); honor ``Retry-After``."""
        if retry_after is not None and retry_after >= 0:
            return min(self.max_delay, retry_after)
        ceiling = min(self.max_delay, self.base_delay * (2**attempt))
        return random.uniform(0, ceiling)  # full jitter (random is fine in production code)

    @staticmethod
    def retry_after_of(exc: BaseException) -> float | None:
        from .errors import KediExecutionError

        if isinstance(exc, KediExecutionError) and isinstance(exc.original, BaseException):
            exc = exc.original
        value = getattr(exc, "retry_after", None)
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None


class AIMDLimiter:
    """Additive-increase / multiplicative-decrease concurrency limit.

    The number of calls that may be in flight rises by 1 on success and halves on a throttle
    signal, clamped to ``[1, max_concurrency]`` — self-tuning to the backend's real limit without
    knowing it. The engine admits jobs by it.
    """

    def __init__(
        self, *, max_concurrency: int = 8, initial: int | None = None, minimum: int = 1
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if minimum < 1:
            raise ValueError("minimum must be at least 1")
        if minimum > max_concurrency:
            raise ValueError("minimum must not exceed max_concurrency")
        if initial is None:
            initial = max(minimum, min(4, max_concurrency))
        if not minimum <= initial <= max_concurrency:
            raise ValueError("initial must be between minimum and max_concurrency")
        self.max_concurrency = max_concurrency
        self.minimum = minimum
        self._limit = float(initial)
        self._lock = threading.Lock()

    @property
    def limit(self) -> int:
        return int(self._limit)

    def on_success(self) -> None:
        with self._lock:
            self._limit = min(float(self.max_concurrency), self._limit + 1.0)

    def on_throttle(self) -> None:
        with self._lock:
            self._limit = max(float(self.minimum), self._limit * 0.5)


class CircuitBreaker:
    """Opens after ``threshold`` consecutive failures; any success resets it."""

    def __init__(self, threshold: int = 20) -> None:
        self.threshold = threshold
        self._consecutive = 0
        self._lock = threading.Lock()

    def record_success(self) -> None:
        with self._lock:
            self._consecutive = 0

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive += 1

    def check(self) -> None:
        with self._lock:
            if self._consecutive >= self.threshold:
                raise CircuitOpenError(
                    f"Circuit breaker open after {self._consecutive} consecutive failures; "
                    "backend appears unavailable. Aborting further template calls."
                )


class JobManagerEngine(ThreadEngine):
    """ThreadEngine + adaptive controller for real rate-limited backends.

    As many jobs are at work as the AIMD limiter allows. A produce job is retried on
    transient/throttle failures with exponential backoff + full jitter (honoring ``Retry-After``),
    bounded by ``max_attempts`` and a per-job wall-clock ``deadline``; a circuit breaker aborts the
    run if the backend looks dead. (Backoff currently sleeps on the worker; a delayed-retry queue
    that frees the slot during backoff is a future refinement.)
    """

    def __init__(
        self,
        max_workers: int = 8,
        *,
        max_attempts: int = 6,
        base_delay: float = 0.5,
        max_delay: float = 60.0,
        deadline: float = 120.0,
        breaker_threshold: int = 20,
        initial_concurrency: int | None = None,
        _clock: Callable[[], float] = time.monotonic,
        _sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(max_workers=max_workers)
        self.policy = RetryPolicy(
            max_attempts=max_attempts,
            base_delay=base_delay,
            max_delay=max_delay,
            deadline=deadline,
        )
        self.limiter = AIMDLimiter(max_concurrency=max_workers, initial=initial_concurrency)
        self.breaker = CircuitBreaker(breaker_threshold)
        self._clock = _clock
        self._sleep = _sleep

    def _at_most(self) -> int:
        return self.limiter.limit

    def schedule(self, deps: Sequence[Future], job: Job) -> Future:
        # A re-entrant job (a map's body on a worker issuing a template) is part of the one that
        # issues it. It runs bare: only that one goes through the controller.
        if self._on_worker():
            return super().schedule(deps, job)
        return super().schedule(deps, lambda: self._run_with_policy(job))

    def _run_with_policy(self, job: Job) -> Any:
        self.breaker.check()
        start = self._clock()
        attempt = 0
        while True:
            try:
                result = job()
                self.limiter.on_success()
                self.breaker.record_success()
                return result
            except BaseException as exc:  # noqa: BLE001
                retryable = self.policy.is_retryable(exc)
                if retryable:
                    self.breaker.record_failure()
                    self.limiter.on_throttle()
                attempt += 1
                elapsed = self._clock() - start
                if (
                    not retryable
                    or attempt >= self.policy.max_attempts
                    or elapsed >= self.policy.deadline
                ):
                    raise
                remaining = self.policy.deadline - elapsed
                self._sleep(
                    min(
                        remaining,
                        self.policy.backoff(
                            attempt - 1, retry_after=self.policy.retry_after_of(exc)
                        ),
                    )
                )
                # Do not admit another request after backoff consumed the budget.
                if self._clock() - start >= self.policy.deadline:
                    raise
