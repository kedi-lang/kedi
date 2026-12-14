"""One row of an eval, test or optimization run (#409).

A row runs on the program's compiled runtime: its procedures, types, module initialization and
the host's configured limits are shared by every row. What model calls accumulate is not. Each
conversation of the program gets an empty copy for the row, with an empty artifact inventory,
and the row closes them, deleting any artifacts they stored on disk, when it ends:

- a runtime's own history (the root's, or an imported module's) is copied per runtime, so
  modules with their own history stay apart inside the row, as in an ordinary run;
- a conversation the host passed to the compiler is copied once and the copy is shared by the
  runtimes that share the original.

A row starts outside any session conversation of its caller, and leaves the caller's
conversations and artifacts as they were.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kedi.agent_adapter.conversation import ConversationState
    from kedi.artifacts import ArtifactManager


class EvaluationRow:
    """The conversations one row opened, by the conversation of the program they replace."""

    def __init__(self) -> None:
        self._lock = Lock()
        # Keyed by id(); the original is kept alive with its copy so the id stays its own.
        self._conversations: dict[int, tuple[object, ConversationState]] = {}

    def conversation(self, original: object, artifacts: ArtifactManager) -> ConversationState:
        """The row's empty copy of ``original``, whose artifacts are stored like ``artifacts``."""

        with self._lock:
            entry = self._conversations.get(id(original))
            if entry is None:
                from kedi.agent_adapter.conversation import ConversationState

                copy = ConversationState(artifacts=artifacts.empty_copy())
                entry = self._conversations[id(original)] = (original, copy)
            return entry[1]

    def close(self) -> None:
        """Close every conversation of the row, then its inventory, even when one close fails."""

        with self._lock:
            conversations = [state for _, state in self._conversations.values()]
            self._conversations.clear()
        with ExitStack() as closing:
            for state in conversations:
                # Callbacks run last-in first-out: each conversation closes before its inventory,
                # which deletes what it stored on disk: nothing can open a row's session again.
                closing.callback(state.artifacts.discard)
                closing.callback(state.close)


_ROW: ContextVar[EvaluationRow | None] = ContextVar("kedi_evaluation_row", default=None)


def current_row() -> EvaluationRow | None:
    """The row the calling code runs in, if any."""

    return _ROW.get()


@contextmanager
def evaluation_row() -> Generator[EvaluationRow, None, None]:
    """Run the enclosed calls as one row: empty conversations and artifacts, closed at the end."""

    from kedi.core.conversation import _SESSION_CONVERSATION

    row = EvaluationRow()
    row_token = _ROW.set(row)
    session_token = _SESSION_CONVERSATION.set(None)
    try:
        yield row
    finally:
        _SESSION_CONVERSATION.reset(session_token)
        _ROW.reset(row_token)
        row.close()
