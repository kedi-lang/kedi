"""Sandbox snapshots: CodeMode sandboxes that outlast the run that made them (#331).

With ``> codemode: snapshots: enabled`` every ``execute_code`` result names the sandbox it
ran in, and a later call continues that sandbox by passing the id back. The store keeps each
sandbox as Monty's dump of it, on the host: the model sees only the id. A store lives as long
as its owner, which is the conversation with ``> history: enabled`` and the call otherwise.

Monty does not authenticate a dump, so a state is loaded only from the store that saved it;
states are not written into conversation checkpoints.
"""

from __future__ import annotations

import secrets
import threading
from collections.abc import Hashable

from .errors import CodeModeExecutionError

MAX_SANDBOX_SNAPSHOTS = 8
# A dump is about 3.4 times the JSON of the rows it holds, so this is about 4.7 MB of rows.
MAX_SANDBOX_SNAPSHOT_BYTES = 16 * 1024 * 1024


class SandboxSnapshots:
    """One owner's sandbox snapshots: dumped sandboxes by id, the least recently used dropped."""

    def __init__(
        self,
        *,
        max_snapshots: int = MAX_SANDBOX_SNAPSHOTS,
        max_snapshot_bytes: int = MAX_SANDBOX_SNAPSHOT_BYTES,
    ) -> None:
        self.max_snapshots = max_snapshots
        self.max_snapshot_bytes = max_snapshot_bytes
        # Runs of one conversation may sit on different loops and threads.
        self._lock = threading.Lock()
        self._states: dict[str, tuple[bytes, Hashable]] = {}
        self._latest: str | None = None

    @property
    def latest(self) -> str | None:
        """The snapshot saved or continued last, if it is still held."""
        with self._lock:
            return self._latest if self._latest in self._states else None

    def new_id(self) -> str:
        return f"snap_{secrets.token_urlsafe(9)}"

    def holds(self, snapshot_id: str) -> bool:
        with self._lock:
            return snapshot_id in self._states

    def load(self, snapshot_id: str, limits: Hashable) -> bytes:
        """The saved state of ``snapshot_id``, for a sandbox that runs under ``limits``."""
        with self._lock:
            saved = self._states.get(snapshot_id)
            if saved is None:
                raise CodeModeExecutionError(
                    f"Unknown or expired snapshot_id {snapshot_id!r}. Call execute_code without "
                    "snapshot_id to start an empty sandbox."
                )
            state, saved_limits = saved
            if saved_limits != limits:
                # A restored sandbox keeps the limits it was saved under.
                del self._states[snapshot_id]
                raise CodeModeExecutionError(
                    f"Snapshot {snapshot_id!r} was saved under other sandbox limits and has "
                    "expired. Call execute_code without snapshot_id to start an empty sandbox."
                )
            self._touch(snapshot_id, saved)
            return state

    def save(self, snapshot_id: str, state: bytes, limits: Hashable) -> str | None:
        """Keep ``state`` as the snapshot's state. Returns why it was not kept, if it was not."""
        with self._lock:
            if len(state) > self.max_snapshot_bytes:
                self._states.pop(snapshot_id, None)
                return (
                    f"the sandbox's state is {len(state)} bytes, over the "
                    f"{self.max_snapshot_bytes} bytes a snapshot can hold"
                )
            self._touch(snapshot_id, (state, limits))
            while len(self._states) > self.max_snapshots:
                del self._states[next(iter(self._states))]
            return None

    def discard(self, snapshot_id: str) -> None:
        with self._lock:
            self._states.pop(snapshot_id, None)

    def _touch(self, snapshot_id: str, saved: tuple[bytes, Hashable]) -> None:
        self._states.pop(snapshot_id, None)
        self._states[snapshot_id] = saved
        self._latest = snapshot_id


__all__ = ["MAX_SANDBOX_SNAPSHOTS", "MAX_SANDBOX_SNAPSHOT_BYTES", "SandboxSnapshots"]
