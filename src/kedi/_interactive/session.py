"""Process-local incremental execution for Kedi source fragments."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Callable, Literal

from kedi._interactive.state import (
    ExecutedFragment,
)
from kedi._interactive.state import (
    dump_session as _dump_session_state,
)
from kedi._interactive.state import (
    load_session as _load_session_state,
)
from kedi.agent_adapter.conversation import ConversationState
from kedi.agent_profile import AgentProfile
from kedi.lang.compiler.program_compiler import ProgramCompiler
from kedi.lang.parser import parse_program

if TYPE_CHECKING:
    from kedi.agent_adapter.meta import AgentAdapter
    from kedi.agent_adapter.subagents.limits import SubagentUsageLimits
    from kedi.decisions import DecisionInfo
    from kedi.executors.base import Executor


class InteractiveSession:
    """Execute complete Kedi fragments against one persistent process-local runtime."""

    def __init__(
        self,
        *,
        adapter: AgentAdapter[Any] | None = None,
        agent: AgentAdapter[Any] | None = None,
        executor: Executor | None = None,
        runtime_globals: dict[str, Any] | None = None,
        engine: Any | None = None,
        default_agent_profile: AgentProfile | None = None,
        cwd: str | Path | None = None,
        subagent_max_depth: int = 5,
        subagent_max_concurrency: int = 4,
        subagent_timeout_seconds: float | None = 120.0,
        subagent_usage_limits: SubagentUsageLimits | None = None,
        subagent_state_path: str | Path | None = None,
        conversation_state: ConversationState | None = None,
        close_conversation_state: bool = False,
        loop_iteration_limit: int = 10_000,
    ) -> None:
        self._cwd = Path.cwd() if cwd is None else Path(cwd)
        self._cwd = self._cwd.resolve()
        self._conversation_state = conversation_state
        self._close_conversation_state = close_conversation_state
        self._subagent_max_depth = subagent_max_depth
        self._subagent_max_concurrency = subagent_max_concurrency
        self._subagent_timeout_seconds = subagent_timeout_seconds
        self._subagent_usage_limits = subagent_usage_limits
        self._subagent_state_path = (
            None if subagent_state_path is None else Path(subagent_state_path).expanduser()
        )
        self._loop_iteration_limit = loop_iteration_limit
        self._compiler = ProgramCompiler(
            adapter,
            agent=agent,
            executor=executor,
            runtime_globals=runtime_globals,
            engine=engine,
            default_agent_profile=default_agent_profile,
            subagent_max_depth=subagent_max_depth,
            subagent_max_concurrency=subagent_max_concurrency,
            subagent_timeout_seconds=subagent_timeout_seconds,
            subagent_usage_limits=subagent_usage_limits,
            subagent_state_path=subagent_state_path,
            conversation_state=conversation_state,
            loop_iteration_limit=loop_iteration_limit,
        )
        self._env = self._compiler.initialize_fragments()
        self._top_level_state = self._compiler.new_top_level_state()
        self._execute_lock = Lock()
        self._lifecycle_lock = Lock()
        self._closed = False
        self._cell_number = 0
        self._source_names: set[str] = set()
        self._fragments: list[ExecutedFragment] = []
        self._persistence_blockers: list[str] = []
        self._snapshot_format: Literal["portable", "python"] = "portable"
        self._snapshot_cleanups: list[Callable[[], None]] = []

    def execute(self, source: str, *, source_name: str | None = None) -> object:
        """Parse and execute one complete fragment exactly once."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("InteractiveSession is closed")
            if not self._execute_lock.acquire(blocking=False):
                raise RuntimeError("InteractiveSession is already executing")
        try:
            self._cell_number += 1
            cell_number = self._cell_number
            resolved_name = source_name or f"<interactive:{cell_number}>"
            if resolved_name in self._source_names:
                raise ValueError(f"Interactive source name {resolved_name!r} was already used")

            program = parse_program(source, source_path=resolved_name)
            self._compiler.validate_fragment(program)
            # Only an accepted fragment claims the name and can mutate compiler state.
            self._source_names.add(resolved_name)
            try:
                # A procedure of this cell is defined after the earlier cells' directives.
                defined_under = self._top_level_state.active_profile
                prepared = self._compiler.prepare_fragment(
                    program,
                    import_source_path=self._import_source_path(resolved_name),
                    active_profile=defined_under,
                )
            except BaseException:
                self._persistence_blockers.append(
                    f"fragment {resolved_name!r} failed during preparation and may have "
                    "partially changed compiler state"
                )
                raise
            self._fragments.append(
                ExecutedFragment(
                    source, resolved_name, defined_under if program.procedures else None
                )
            )
            return self._compiler.execute_fragment(
                prepared,
                self._env,
                self._top_level_state,
            )
        finally:
            self._execute_lock.release()

    def dump(self, path: str | Path, *, format: Literal["portable", "python"] = "portable") -> Path:
        """Persist session state; Python mode requires trusted executable deserialization."""
        if format not in ("portable", "python"):
            raise ValueError("Snapshot format must be 'portable' or 'python'")
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("InteractiveSession is closed")
            if not self._execute_lock.acquire(blocking=False):
                raise RuntimeError("Cannot dump InteractiveSession while it is executing")
        try:
            if format == "python":
                from kedi._interactive.python_state import dump_session

                return dump_session(self, path)
            return _dump_session_state(self, path)
        finally:
            self._execute_lock.release()

    def value(self, name: str) -> Any:
        """The value of one top-level binding, as a fragment reads it.

        A capture whose model call is still running is waited for. A missing name raises
        ``KeyError``.
        """
        from kedi.lang.compiler.environment import lookup_value

        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("InteractiveSession is closed")
            if not self._execute_lock.acquire(blocking=False):
                raise RuntimeError("Cannot inspect InteractiveSession while it is executing")
        try:
            return lookup_value(self._compiler.rt, name, self._env)
        finally:
            self._execute_lock.release()

    def decision_info(self, name: str) -> DecisionInfo | None:
        """Inspect decision evidence attached to one top-level binding."""
        from kedi.decisions import decision_info_for_env

        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("InteractiveSession is closed")
            if not self._execute_lock.acquire(blocking=False):
                raise RuntimeError("Cannot inspect InteractiveSession while it is executing")
        try:
            return decision_info_for_env(self._env, name)
        finally:
            self._execute_lock.release()

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        adapter: AgentAdapter[Any] | None = None,
        agent: AgentAdapter[Any] | None = None,
        executor: Executor | None = None,
        engine: Any | None = None,
        conversation_state: ConversationState | None = None,
        close_conversation_state: bool | None = None,
        trusted: bool = False,
    ) -> InteractiveSession:
        """Restore a strict snapshot without replaying executable top-level fragments."""
        from kedi._interactive.bundle import is_python_snapshot

        if is_python_snapshot(path):
            from kedi._interactive.python_state import load_session

            return load_session(
                cls,
                path,
                adapter=adapter,
                agent=agent,
                executor=executor,
                engine=engine,
                conversation_state=conversation_state,
                close_conversation_state=close_conversation_state,
                trusted=trusted,
            )
        return _load_session_state(
            cls,
            path,
            adapter=adapter,
            agent=agent,
            executor=executor,
            engine=engine,
            conversation_state=conversation_state,
            close_conversation_state=close_conversation_state,
            trusted=trusted,
        )

    def _import_source_path(self, source_name: str) -> Path:
        if source_name.startswith("<") and source_name.endswith(">"):
            return self._cwd / ".kedi-interactive.kedi"
        path = Path(source_name)
        return path if path.is_absolute() else self._cwd / path

    def close(self) -> None:
        """Close resources owned by this session. Calling twice is harmless."""
        with self._lifecycle_lock:
            if self._closed:
                return
            if self._execute_lock.locked():
                raise RuntimeError("Cannot close InteractiveSession while it is executing")
            self._closed = True
        from kedi._interactive.resources import close_resources

        cleanups, self._snapshot_cleanups = self._snapshot_cleanups, []
        if self._close_conversation_state and self._conversation_state is not None:
            cleanups.insert(0, self._conversation_state.close)
        close_resources(cleanups)

    def __enter__(self) -> InteractiveSession:
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("InteractiveSession is closed")
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def dump_session(
    session: InteractiveSession,
    path: str | Path,
    *,
    format: Literal["portable", "python"] = "portable",
) -> Path:
    """Persist an interactive session through its instance API."""
    return session.dump(path, format=format)


def load_session(
    path: str | Path,
    *,
    session_type: type[InteractiveSession] = InteractiveSession,
    adapter: AgentAdapter[Any] | None = None,
    agent: AgentAdapter[Any] | None = None,
    executor: Executor | None = None,
    engine: Any | None = None,
    conversation_state: ConversationState | None = None,
    close_conversation_state: bool | None = None,
    trusted: bool = False,
) -> InteractiveSession:
    """Restore a session, optionally using an InteractiveSession subclass factory."""
    return session_type.load(
        path,
        adapter=adapter,
        agent=agent,
        executor=executor,
        engine=engine,
        conversation_state=conversation_state,
        close_conversation_state=close_conversation_state,
        trusted=trusted,
    )
