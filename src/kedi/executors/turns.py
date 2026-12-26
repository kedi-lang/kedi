"""Turns at a worker that has one Python stack, shared by the parallel lines of a program."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Generator
from concurrent.futures import Future
from contextlib import contextmanager

from ..engine import running_job, waiting
from ..promise import DependentFuture


class ProcedureWait:
    """Python in the worker that waits for a procedure Kedi runs for it."""

    def __init__(self, job: Future | None, depth: int) -> None:
        self.job = job
        self.depth = depth
        self.left: DependentFuture[None] = DependentFuture(() if job is None else (job,))
        """Settled when nothing of it is on the worker's stack any more."""
        self.abandoned = False
        self.lost: BaseException | None = None


class WorkerTurns:
    """One evaluation at a time has the worker, from the values it sends to those it writes back.

    While its Python waits for a procedure, others have their turn. The worker runs them on top of
    it, so it goes on only when they are done: what began to wait last goes on first. Whoever
    waits for that tells the engine, which lets other work go on meanwhile and refuses a wait that
    could never end.
    """

    def __init__(self, drop: Callable[[], None]) -> None:
        self._drop = drop
        """Ends the innermost wait in the worker, which nobody will answer."""
        self._changed = threading.Condition()
        self._holder: int | None = None
        self._depth = 0
        self._waits: list[ProcedureWait] = []

    @contextmanager
    def turn(self) -> Generator[None, None, None]:
        self._take()
        try:
            yield
        finally:
            self._give()

    def leave(self) -> ProcedureWait:
        """The Python of this turn waits for a procedure: the worker is free for others."""
        with self._changed:
            wait = ProcedureWait(running_job(), self._depth)
            self._waits.append(wait)
            self._holder = None
            self._changed.notify_all()
        return wait

    def resume(self, wait: ProcedureWait) -> None:
        """Take the turn again, once ``wait`` is the innermost one."""
        while True:
            with self._changed:
                while self._holder is not None:
                    self._changed.wait()
                if wait.lost is not None:
                    raise wait.lost
                above = self._waits[self._waits.index(wait) + 1 :]
                if not above:
                    self._waits.pop()
                    self._hold(wait.depth)
                    break
            with waiting(above[0].left):
                above[0].left.result()
        wait.left.set_result(None)

    def abandon(self, wait: ProcedureWait) -> None:
        """Take the turn again without an answer for ``wait``. The worker hears of it when it is
        the innermost one, at the end of a turn."""
        with self._changed:
            while self._holder is not None:
                self._changed.wait()
            wait.abandoned = True
            self._hold(wait.depth)

    def lose(self, error: BaseException) -> None:
        """The worker is gone, and so is all that waits in it."""
        with self._changed:
            waits, self._waits = self._waits, []
            for wait in waits:
                wait.lost = error
        for wait in waits:
            wait.left.set_result(None)

    def _take(self) -> None:
        with self._changed:
            if self._holder == threading.get_ident():
                self._depth += 1
                return
        while True:
            with self._changed:
                while self._holder is not None:
                    self._changed.wait()
                ahead = self._goes_ahead()
                if ahead is None:
                    self._hold(1)
                    return
            ahead.left.result()

    def _goes_ahead(self) -> ProcedureWait | None:
        """What the program's main line lets finish first.

        On top of a background job it could wait for that job's answer, which would wait for the
        main line to be done. The engine knows what jobs wait for, but nothing of the main line. A
        thread that runs an event loop never waits here: the procedure may need the loop.
        """
        if running_job() is not None or _on_event_loop():
            return None
        return next((wait for wait in self._waits if wait.job is not None), None)

    def _hold(self, depth: int) -> None:
        self._holder = threading.get_ident()
        self._depth = depth

    def _give(self) -> None:
        try:
            if self._depth == 1:
                self._end_abandoned()
        finally:
            with self._changed:
                self._depth -= 1
                if not self._depth:
                    self._holder = None
                    self._changed.notify_all()

    def _end_abandoned(self) -> None:
        while self._waits and self._waits[-1].abandoned:
            wait = self._waits.pop()
            try:
                self._drop()
            finally:
                wait.left.set_result(None)


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True
