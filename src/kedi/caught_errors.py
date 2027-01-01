"""The errors that a program's Python catches.

A request runs beside the program, and its error reaches the program where Python reads the
answer, or calls the procedure that made the request. Code that catches it there has dealt with
it, so the run does not raise it once more when it ends. An error that the code lets out goes on
to whatever ran the code, and one that no code was given ends the run.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kedi.core.runtime import KediRuntime

_given: ContextVar[list[BaseException] | None] = ContextVar("kedi_errors_given", default=None)
"""What the code that runs now was given so far (None outside the program's Python)."""


def in_python() -> bool:
    """Whether the program's Python runs here, and could catch an error."""
    return _given.get() is not None


@contextmanager
def given_to_python() -> Generator[None]:
    """An error that leaves here reaches the program's Python, if that is what runs."""
    try:
        yield
    except Exception as error:
        errors = _given.get()
        if errors is not None:
            errors.append(error)
        raise


@contextmanager
def python_runs(rt: KediRuntime) -> Generator[None]:
    """The program's Python runs here. What it was given and did not let out, it caught."""
    errors: list[BaseException] = []
    token = _given.set(errors)
    let_out: set[int] = set()
    try:
        yield
    except BaseException as error:
        let_out.update(map(id, causes(error)))
        raise
    finally:
        _given.reset(token)
        rt._caught([error for error in errors if id(error) not in let_out])


def is_caught(rt: KediRuntime, error: BaseException) -> bool:
    """Whether the program's Python was given the error of a request, and went on."""
    given = _given.get() or ()
    return any(error is cause for each in given for cause in causes(each)) or rt._is_caught(
        rt._outstanding_owner(), error
    )


def causes(error: BaseException | None) -> Iterator[BaseException]:
    """The error, and those it was raised from or while."""
    seen: set[int] = set()
    pending = [error]
    while pending:
        found = pending.pop()
        if found is not None and id(found) not in seen:
            seen.add(id(found))
            pending += [found.__cause__, found.__context__]
            yield found
