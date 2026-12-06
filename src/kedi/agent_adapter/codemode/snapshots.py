"""Sandbox snapshots: CodeMode sandboxes that outlast the run that made them (#331).

With ``> codemode: snapshots: enabled`` every ``execute_code`` result names the sandbox it
ran in, and a later call continues that sandbox by passing the id back. The store keeps each
sandbox as Monty's dump of it, on the host: the model sees only the id. A store lives as long
as its owner, which is the conversation with ``> history: enabled`` and the call otherwise.

A conversation checkpoint holds the most recently used states that fit its budget, so a
restored conversation continues them; the rest expire. Monty does not authenticate a dump, so
a state is restored only from storage the application owns or from a file the caller trusts.
"""

from __future__ import annotations

import base64
import binascii
import secrets
import threading
from typing import Any

from .errors import CodeModeExecutionError

MAX_SANDBOX_SNAPSHOTS = 8
# A dump is about 3.4 times the JSON of the rows it holds, so this is about 4.7 MB of rows.
MAX_SANDBOX_SNAPSHOT_BYTES = 16 * 1024 * 1024
# What a checkpoint holds of them. Checkpoints are JSON under a 64 MiB cap, written often.
MAX_CHECKPOINT_SANDBOX_BYTES = 8 * 1024 * 1024
# The memory and time limits a sandbox was saved under: a restored one keeps them.
SandboxLimits = tuple[int, float]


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
        self._states: dict[str, tuple[bytes, SandboxLimits]] = {}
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

    def load(self, snapshot_id: str, limits: SandboxLimits) -> bytes:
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
                # A restored sandbox keeps the limits it was saved under; the snapshot stays for
                # a run under those limits.
                raise CodeModeExecutionError(
                    f"Snapshot {snapshot_id!r} was saved under other sandbox limits "
                    "(max_memory_bytes, max_feed_seconds), so this run cannot continue it. "
                    "Call execute_code without snapshot_id to start an empty sandbox."
                )
            self._touch(snapshot_id, saved)
            return state

    def save(self, snapshot_id: str, state: bytes, limits: SandboxLimits) -> str | None:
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

    def clear(self) -> None:
        """Free every saved state: its conversation closed."""
        with self._lock:
            self._states.clear()

    def export(self, max_bytes: int = MAX_CHECKPOINT_SANDBOX_BYTES) -> list[dict[str, Any]]:
        """The snapshots a checkpoint holds, as JSON: the most recently used whose states fit
        ``max_bytes`` together, least recently used first."""
        with self._lock:
            kept: list[dict[str, Any]] = []
            for snapshot_id, (state, limits) in reversed(self._states.items()):
                if len(state) > max_bytes:
                    continue
                max_bytes -= len(state)
                kept.append(
                    {
                        "id": snapshot_id,
                        "limits": list(limits),
                        "state": base64.b64encode(state).decode("ascii"),
                    }
                )
            return kept[::-1]

    def restore(self, exported: Any) -> None:
        """Take back what ``export`` gave. An entry that is not one is left out: its id is
        expired, and the conversation it came with is restored all the same."""
        for entry in exported if isinstance(exported, list) else ():
            try:
                memory, seconds = entry["limits"]
                limits = (int(memory), float(seconds))
                state = base64.b64decode(entry["state"], validate=True)
                snapshot_id = str(entry["id"])
            except (KeyError, TypeError, ValueError, binascii.Error):
                continue
            self.save(snapshot_id, state, limits)

    def _touch(self, snapshot_id: str, saved: tuple[bytes, SandboxLimits]) -> None:
        self._states.pop(snapshot_id, None)
        self._states[snapshot_id] = saved
        self._latest = snapshot_id


__all__ = [
    "MAX_CHECKPOINT_SANDBOX_BYTES",
    "MAX_SANDBOX_SNAPSHOTS",
    "MAX_SANDBOX_SNAPSHOT_BYTES",
    "SandboxLimits",
    "SandboxSnapshots",
]
