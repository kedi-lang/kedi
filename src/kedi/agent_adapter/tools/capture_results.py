"""The results an agent-mode model call's `@` captures bind (#172).

In agent mode the agent calls its tools as usual and their results return to the model; an
``[x @tool]`` capture then holds the result of the last call to that tool in the run. A model
call records the results of the procedures its captures name while it runs.
"""

from __future__ import annotations

from collections.abc import Collection, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import count
from typing import Any

from kedi.errors import KediExecutionError


@dataclass
class ToolResults:
    watched: frozenset[str]
    # Procedure name -> (call order, result) of its last finished call.
    last: dict[str, tuple[int, Any]] = field(default_factory=dict)
    _order: count[int] = field(default_factory=count)

    def note(self, procedure: str, result: Any) -> None:
        if procedure in self.watched:
            self.last[procedure] = (next(self._order), result)

    def result(self, capture: str, procedures: Sequence[str]) -> Any:
        """The result of the last call to any of ``procedures``; an error if none ran."""
        calls = [self.last[name] for name in procedures if name in self.last]
        if not calls:
            raise KediExecutionError(
                f"[{capture} {' | '.join('@' + name for name in procedures)}] has no value: the "
                "agent did not call "
                f"{' or '.join(procedures)} in this call"
            )
        return max(calls, key=lambda call: call[0])[1]


_RESULTS: ContextVar[ToolResults | None] = ContextVar("kedi_capture_results", default=None)


@contextmanager
def recording_tool_results(procedures: Collection[str]) -> Generator[ToolResults, None, None]:
    results = ToolResults(watched=frozenset(procedures))
    token = _RESULTS.set(results)
    try:
        yield results
    finally:
        _RESULTS.reset(token)


def note_tool_result(procedure: str, result: Any) -> None:
    """Called by a procedure tool after its body returns."""
    results = _RESULTS.get()
    if results is not None:
        results.note(procedure, result)
