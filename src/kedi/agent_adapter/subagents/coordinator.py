from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextlib import AbstractContextManager, suppress
from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, cast

from kedi.agent_adapter.invocation import InvocationUsage
from kedi.agent_adapter.meta import adapter_supports, declared_capabilities
from kedi.agent_adapter.subagents import (
    DelegationResult,
    SubagentConversationContext,
    SubagentOutputState,
    SubagentTurn,
    SupportsSubagentExecution,
    new_subagent_run_id,
)
from kedi.agent_adapter.subagents import execution as _execution
from kedi.agent_adapter.subagents.attempts import bind_current_delegation_run
from kedi.agent_adapter.subagents.budget import (
    DelegationBudget,
    DelegationConcurrency,
    SubagentBudgetExceeded,
    SubagentConcurrencyExceeded,
)
from kedi.agent_adapter.subagents.communication import control_for_run
from kedi.agent_adapter.subagents.control import (
    INTERRUPT_CLEANUP_SECONDS,
    InputReceipt,
    LiveInput,
    current_live_input,
    sender_is_current,
)
from kedi.agent_adapter.subagents.limits import DefaultSubagentLimits, SubagentUsageLimits
from kedi.agent_adapter.subagents.persistence import StoredConversation, SubagentStateStore
from kedi.agent_adapter.subagents.runs import (
    SubagentEventLog,
    SubagentFailed,
    SubagentRunRegistry,
    SubagentRunStatus,
    SubagentStarted,
)
from kedi.agent_adapter.subagents.safety import SubagentSafetyCeiling
from kedi.engine import leave_job
from kedi.errors import KediExecutionError, KediTraceFrame
from kedi.telemetry import TelemetrySpan

DEFAULT_MAX_SUBAGENT_DEPTH = 5


HARD_MAX_SUBAGENT_DEPTH = 5


DEFAULT_MAX_SUBAGENT_CONCURRENCY = 4


DEFAULT_SUBAGENT_TIMEOUT_SECONDS = 120.0


MAX_SUBAGENT_TIMEOUT_SECONDS = 600.0


DEFAULT_MAX_RETAINED_SUBAGENT_RUNS = 1024


MAX_SUBAGENT_CONVERSATION_TURNS = 8


_BUDGET_SETTINGS = {"request": "request_limit", "tool call": "tool_attempt_limit"}


@dataclass(frozen=True, slots=True)
class SubagentCoordinatorDependencies:
    profile_registry: Callable[[], Mapping[str, Any]]
    evaluate_profile: Callable[[Any], Any]
    resolve_adapter: Callable[[Any], Any]
    assert_profile_override_supported: Callable[[Any, Any], None]
    resolve_tools: Callable[[Any, Any, bool], tuple[Any, ...]]
    instruction_parts_for_profile: Callable[[Any, Any], tuple[Any, ...]]
    trace_frame: Callable[[KediTraceFrame], AbstractContextManager[None]]
    active_stack: ContextVar[tuple[tuple[str, str], ...]]
    default_cwd: Callable[[], Path]


@dataclass(frozen=True, slots=True)
class _OwnedSubagentTask:
    """A child task together with the event loop that owns it."""

    task: asyncio.Task[DelegationResult]
    loop: asyncio.AbstractEventLoop


@dataclass(frozen=True, slots=True)
class SubagentHandle:
    run_id: str
    _coordinator: SubagentCoordinator

    @property
    def subagent(self) -> str:
        return self._coordinator.runs.get(self.run_id).profile_name

    @property
    def status(self) -> SubagentRunStatus:
        return self._coordinator.runs.get(self.run_id).status

    def as_tool_result(self) -> dict[str, str]:
        return {
            "run_id": self.run_id,
            "subagent": self.subagent,
            "status": self.status,
        }

    async def wait(self, *, timeout: float | None = None) -> DelegationResult:
        return await self._coordinator.wait(self.run_id, timeout=timeout)

    async def send(self, message: str, *, interrupt: bool = False) -> InputReceipt:
        control = self._coordinator._controls.get(self.run_id)
        return self._coordinator.send_input(
            self.run_id,
            message,
            interrupt=interrupt,
            sender=control.parent if control is not None else None,
        )

    def cancel(self) -> bool:
        return self._coordinator.cancel(self.run_id)


class SubagentCoordinator:
    """Coordinate one isolated child run without owning runtime state."""

    def __init__(
        self,
        dependencies: SubagentCoordinatorDependencies,
        *,
        runs: SubagentRunRegistry | None = None,
        max_depth: int = DEFAULT_MAX_SUBAGENT_DEPTH,
        max_concurrency: int = DEFAULT_MAX_SUBAGENT_CONCURRENCY,
        timeout_seconds: float | None = DEFAULT_SUBAGENT_TIMEOUT_SECONDS,
        usage_limits: SubagentUsageLimits | None = None,
        max_retained_runs: int = DEFAULT_MAX_RETAINED_SUBAGENT_RUNS,
        state_path: str | Path | None = None,
    ) -> None:
        if max_depth < 1:
            raise ValueError("Subagent max depth must be at least 1")
        self._deps = dependencies
        self.runs = runs or SubagentRunRegistry()
        self.max_depth = min(max_depth, HARD_MAX_SUBAGENT_DEPTH)
        self.max_concurrency = DelegationConcurrency.for_limit(max_concurrency).limit
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("Subagent timeout must be greater than zero")
        self.timeout_seconds = (
            None if timeout_seconds is None else min(timeout_seconds, MAX_SUBAGENT_TIMEOUT_SECONDS)
        )
        self.usage_limits = None if usage_limits is None else usage_limits.capped()
        if max_retained_runs < 1:
            raise ValueError("Subagent run retention must be at least 1")
        self.max_retained_runs = max_retained_runs
        self._coordination_lock = Lock()
        self._task_lock = Lock()
        self._state_lock = Lock()
        self._persistence_lock = Lock()
        self._active_runs = 0
        self._slot_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        self._closed = False
        self._budget_stack: ContextVar[tuple[DelegationBudget, ...]] = ContextVar(
            f"kedi_subagent_budget_stack_{id(self)}",
            default=(),
        )
        self._concurrency: ContextVar[DelegationConcurrency | None] = ContextVar(
            f"kedi_subagent_concurrency_{id(self)}",
            default=None,
        )
        self._safety_ceiling: ContextVar[SubagentSafetyCeiling | None] = ContextVar(
            f"kedi_subagent_safety_ceiling_{id(self)}",
            default=None,
        )
        self.events = SubagentEventLog(max_events=max_retained_runs * 2)
        self._tasks: dict[str, _OwnedSubagentTask] = {}
        self._controls: dict[str, LiveInput] = {}
        self._retained_native_runs: set[str] = set()
        self._timeout_handles: dict[str, asyncio.TimerHandle] = {}
        self._cancel_requested: set[str] = set()
        self._results: dict[str, DelegationResult] = {}
        self._conversations: dict[str, StoredConversation] = {}
        self._state_store = SubagentStateStore(state_path) if state_path is not None else None
        self._restore_state()

    def new_concurrency(self) -> DelegationConcurrency:
        return DelegationConcurrency.for_limit(self.max_concurrency)

    def send_input(
        self,
        run_id: str,
        message: str,
        *,
        interrupt: bool = False,
        sender: LiveInput | None = None,
    ) -> InputReceipt:
        from .communication import send_input

        return send_input(self, run_id, message, interrupt=interrupt, sender=sender)

    async def stop_descendants(self, run_id: str) -> None:
        from .communication import stop_descendants

        await stop_descendants(self, run_id)

    @property
    def active_runs(self) -> int:
        with self._coordination_lock:
            return self._active_runs

    async def delegate(
        self,
        *,
        allowed_subagents: tuple[str, ...],
        subagent: str,
        task: str,
        final_schema: dict[str, Any] | None,
        parent_profile: Any,
        parent_budget: DelegationBudget,
        parent_concurrency: DelegationConcurrency,
        subagent_definitions: Mapping[str, Any] | None = None,
    ) -> DelegationResult:
        handle = self.start(
            allowed_subagents=allowed_subagents,
            subagent=subagent,
            task=task,
            final_schema=final_schema,
            parent_profile=parent_profile,
            parent_budget=parent_budget,
            parent_concurrency=parent_concurrency,
            subagent_definitions=subagent_definitions,
        )
        return await self._wait_foreground(handle.run_id)

    async def _wait_foreground(self, run_id: str) -> DelegationResult:
        try:
            return await self.wait(run_id)
        except asyncio.CancelledError:
            self.cancel(run_id)
            cleanup = asyncio.create_task(self.wait(run_id, timeout=INTERRUPT_CLEANUP_SECONDS))
            try:
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        continue
            except Exception:  # noqa: BLE001 - only waits for cleanup to end; the task reports its failure
                pass
            with suppress(Exception, asyncio.CancelledError):
                cleanup.result()
            raise

    def start(
        self,
        *,
        allowed_subagents: tuple[str, ...],
        subagent: str,
        task: str,
        final_schema: dict[str, Any] | None,
        parent_profile: Any,
        parent_budget: DelegationBudget,
        parent_concurrency: DelegationConcurrency,
        subagent_definitions: Mapping[str, Any] | None = None,
        previous_run_id: str | None = None,
        conversation_id: str | None = None,
        root_run_id_override: str | None = None,
        evaluated_profile: Any | None = None,
        retain_for_native_owner: bool = False,
        output_state: SubagentOutputState | None = None,
    ) -> SubagentHandle:
        with self._coordination_lock:
            if self._closed:
                raise RuntimeError("SubagentCoordinator is closed")
        if subagent not in allowed_subagents:
            raise KediExecutionError(
                f"Subagent profile {subagent!r} is not allowed in the current profile"
            )
        definition = (
            subagent_definitions.get(subagent) if subagent_definitions is not None else None
        )
        if definition is None:
            definition = self._deps.profile_registry().get(subagent)
        if definition is None:
            raise KediExecutionError(f"Unknown subagent profile: {subagent!r}")
        if not task.strip():
            raise ValueError("Subagent task cannot be empty")

        stack = self._deps.active_stack.get()
        active_profiles = tuple(profile_name for _, profile_name in stack)
        budget_stack = self._budget_stack.get()
        parent_ceiling = self._safety_ceiling.get() or SubagentSafetyCeiling.from_parent(
            parent_profile,
            default_cwd=self._deps.default_cwd(),
        )
        if subagent in active_profiles:
            chain = " -> ".join((*active_profiles, subagent))
            raise KediExecutionError(f"Cyclic subagent invocation: {chain}")
        child_depth = len(stack) + 1
        if child_depth > self.max_depth:
            chain = " -> ".join(
                (
                    *(budget.owner_profile for budget in budget_stack),
                    parent_budget.owner_profile,
                    subagent,
                )
            )
            raise KediExecutionError(f"Subagent depth limit {self.max_depth} exceeded: {chain}")

        sender = current_live_input()
        if sender is not None and not sender_is_current(sender):
            raise KediExecutionError("A superseded agent attempt cannot start child tasks")
        budgets = (*budget_stack, parent_budget)
        concurrency = self._concurrency.get() or parent_concurrency
        self._reserve_start(budgets, concurrency)
        run_id = new_subagent_run_id()
        parent_run_id = stack[-1][0] if stack else None
        root_run_id = root_run_id_override or (stack[0][0] if stack else run_id)
        conversation_id = conversation_id or run_id
        owner_profile_name = parent_profile.name
        try:
            evaluated_profile = (
                evaluated_profile or self._deps.evaluate_profile(definition)
            ).called_by(parent_profile)
            child_adapter = self._deps.resolve_adapter(evaluated_profile)
            self._activate_conversation(
                conversation_id=conversation_id,
                profile_name=subagent,
                run_id=run_id,
                previous_run_id=previous_run_id,
            )
            self.runs.create(
                run_id=run_id,
                parent_run_id=parent_run_id,
                root_run_id=root_run_id,
                previous_run_id=previous_run_id,
                conversation_id=conversation_id,
                owner_profile_name=owner_profile_name,
                profile_name=subagent,
                profile_definition=definition,
                depth=child_depth,
            )
            bind_current_delegation_run(run_id)
            started = self.runs.transition(run_id, "running")
            self.events.append(SubagentStarted(started))
            control = control_for_run(
                self,
                run_id,
                declared_capabilities(child_adapter),
                report_to_parent=parent_profile.offers_control_tool("send_subagent_input"),
            )
            with self._task_lock:
                self._controls[run_id] = control
            if retain_for_native_owner:
                with self._task_lock:
                    self._retained_native_runs.add(run_id)
        except BaseException:
            self._deactivate_conversation(conversation_id, run_id)
            self._release_slot(concurrency)
            raise
        coroutine = self._execute_run(
            run_id=run_id,
            root_run_id=root_run_id,
            parent_run_id=parent_run_id,
            child_depth=child_depth,
            definition=definition,
            evaluated_profile=evaluated_profile,
            subagent=subagent,
            task=task,
            final_schema=final_schema,
            output_state=output_state,
            parent_profile=parent_profile,
            parent_ceiling=parent_ceiling,
            budgets=budgets,
            concurrency=concurrency,
            stack=stack,
            conversation_id=conversation_id,
        )
        try:
            task_context = copy_context()
            task_context.run(leave_job)
            task_handle = _create_subagent_task(
                coroutine,
                name=f"kedi-subagent-{subagent}-{run_id}",
                context=task_context,
            )
            owner_loop = task_handle.get_loop()
        except BaseException as exc:
            coroutine.close()
            with self._task_lock:
                self._retained_native_runs.discard(run_id)
            control.close()
            failed = self.runs.transition(run_id, "failed", error=exc)
            self.events.append(SubagentFailed(failed))
            self._deactivate_conversation(conversation_id, run_id)
            self._persist_state()
            self._release_slot(concurrency)
            raise
        with self._task_lock:
            owned_task = _OwnedSubagentTask(
                task=task_handle,
                loop=owner_loop,
            )
            self._tasks[run_id] = owned_task
            if self.timeout_seconds is not None and parent_run_id is None:
                self._timeout_handles[run_id] = owner_loop.call_later(
                    self.timeout_seconds,
                    self._timeout_run,
                    run_id,
                    owned_task,
                    self.timeout_seconds,
                )
        task_handle.add_done_callback(
            lambda completed, completed_run_id=run_id: self._task_finished(
                completed_run_id,
                completed,
            )
        )
        self._persist_state()
        return SubagentHandle(run_id=run_id, _coordinator=self)

    async def continue_run(
        self,
        *,
        run_id: str,
        allowed_subagents: tuple[str, ...],
        task: str,
        final_schema: dict[str, Any] | None,
        parent_profile: Any,
        parent_budget: DelegationBudget,
        parent_concurrency: DelegationConcurrency,
        subagent_definitions: Mapping[str, Any] | None = None,
    ) -> DelegationResult:
        handle = self.start_continuation(
            run_id=run_id,
            allowed_subagents=allowed_subagents,
            task=task,
            final_schema=final_schema,
            parent_profile=parent_profile,
            parent_budget=parent_budget,
            parent_concurrency=parent_concurrency,
            subagent_definitions=subagent_definitions,
        )
        return await self._wait_foreground(handle.run_id)

    def start_continuation(
        self,
        *,
        run_id: str,
        allowed_subagents: tuple[str, ...],
        task: str,
        final_schema: dict[str, Any] | None,
        parent_profile: Any,
        parent_budget: DelegationBudget,
        parent_concurrency: DelegationConcurrency,
        subagent_definitions: Mapping[str, Any] | None = None,
    ) -> SubagentHandle:
        previous = self._continuable_run(
            run_id,
            allowed_subagents=allowed_subagents,
            owner_profile_name=parent_profile.name,
        )
        return self.start(
            allowed_subagents=allowed_subagents,
            subagent=previous.profile_name,
            task=task,
            final_schema=final_schema,
            parent_profile=parent_profile,
            parent_budget=parent_budget,
            parent_concurrency=parent_concurrency,
            subagent_definitions=subagent_definitions,
            previous_run_id=previous.run_id,
            conversation_id=previous.conversation_id,
            root_run_id_override=previous.root_run_id,
        )

    async def wait(
        self,
        run_id: str,
        *,
        timeout: float | None = None,
    ) -> DelegationResult:
        owned_task = self._task_for(run_id, required=False)
        if owned_task is None:
            return self._terminal_result(run_id)
        awaited = self._bridge_task_wait(run_id, owned_task)
        # Waiting can end before the child; still retrieve the bridge's eventual error.
        awaited.add_done_callback(_consume_wait_exception)
        done, _ = await asyncio.wait((awaited,), timeout=timeout)
        if not done:
            raise TimeoutError
        return awaited.result()

    def cancel(self, run_id: str) -> bool:
        owned_task = self._task_for(run_id, required=False)
        if owned_task is None:
            self.status(run_id)
            return False
        with self._task_lock:
            current = self._tasks.get(run_id)
            if (
                current is not owned_task
                or owned_task.task.done()
                or run_id in self._cancel_requested
            ):
                return False
            self._cancel_requested.add(run_id)
        if owned_task.loop.is_closed():
            raise KediExecutionError(
                f"Subagent {run_id!r} cannot be cancelled because its owner event loop is closed"
            )
        if _running_loop() is owned_task.loop:
            owned_task.task.cancel()
        else:
            # ``call_soon_threadsafe(task.cancel)`` captures the caller's
            # ContextVar context. A foreign thread would then resume the child
            # coroutine with tokens created in a different context, so schedule
            # the callback with the child task's retained creation context.
            completed: Future[None] = Future()
            _schedule_owned_cancellation(owned_task, completed)
            try:
                completed.result(timeout=INTERRUPT_CLEANUP_SECONDS)
            except TimeoutError as exc:
                raise KediExecutionError(
                    f"Subagent {run_id!r} cancel did not complete within "
                    f"{INTERRUPT_CLEANUP_SECONDS} seconds"
                ) from exc
        return True

    def status(self, run_id: str) -> SubagentRunStatus:
        try:
            return self.runs.get(run_id).status
        except KeyError:
            raise KediExecutionError(f"Unknown subagent run ID: {run_id!r}") from None

    async def aclose(self) -> None:
        """Cancel active child tasks and wait for their terminal transitions."""

        with self._coordination_lock:
            self._closed = True
            self._wake_slot_waiters()
        with self._task_lock:
            active = tuple(
                (run_id, owned_task)
                for run_id, owned_task in self._tasks.items()
                if not owned_task.task.done()
            )
        for run_id, _ in active:
            try:
                self.cancel(run_id)
            except KediExecutionError:
                continue
        if active:
            await asyncio.gather(
                *(self._bridge_task_wait(run_id, owned_task) for run_id, owned_task in active),
                return_exceptions=True,
            )
        with self._task_lock:
            for timeout_handle in self._timeout_handles.values():
                timeout_handle.cancel()
            self._timeout_handles.clear()
            self._cancel_requested.clear()

    def _task_for(
        self,
        run_id: str,
        *,
        required: bool = True,
    ) -> _OwnedSubagentTask | None:
        with self._task_lock:
            task = self._tasks.get(run_id)
        if task is not None or not required:
            return task
        raise KediExecutionError(f"Unknown subagent run ID: {run_id!r}")

    def _task_finished(
        self,
        run_id: str,
        task: asyncio.Task[DelegationResult],
    ) -> None:
        if not task.cancelled():
            task.exception()

        with self._task_lock:
            timeout_handle = self._timeout_handles.pop(run_id, None)
            if timeout_handle is not None:
                timeout_handle.cancel()
            if self._tasks.get(run_id) is None or self._tasks[run_id].task is not task:
                return
            self._cancel_requested.discard(run_id)
            discarded = self._prune_finished_locked()
        self._discard_runs(discarded)

    def release_native_runs(self, run_ids: tuple[str, ...]) -> None:
        """Release terminal-record leases when their native owner closes."""
        with self._task_lock:
            self._retained_native_runs.difference_update(run_ids)
            discarded = self._prune_finished_locked()
        self._discard_runs(discarded)

    def _prune_finished_locked(self) -> list[str]:
        parents = {run.run_id: run.parent_run_id for run in self.runs.snapshot()}
        protected: set[str] = set()
        for run_id, owned in self._tasks.items():
            if not owned.task.done():
                ancestor = parents.get(run_id)
                while ancestor is not None and ancestor not in protected:
                    protected.add(ancestor)
                    ancestor = parents.get(ancestor)
        protected.update(self._retained_native_runs)
        discarded: list[str] = []
        for candidate_id, candidate in tuple(self._tasks.items()):
            if len(self._tasks) <= self.max_retained_runs:
                break
            if candidate_id not in protected and candidate.task.done():
                self._tasks.pop(candidate_id)
                self._controls.pop(candidate_id, None)
                self._cancel_requested.discard(candidate_id)
                discarded.append(candidate_id)
        return discarded

    def _discard_runs(self, discarded: list[str]) -> None:
        for candidate_id in discarded:
            conversation_id = self.runs.get(candidate_id).conversation_id
            self.runs.discard(candidate_id)
            with self._state_lock:
                self._results.pop(candidate_id, None)
                if not any(run.conversation_id == conversation_id for run in self.runs.snapshot()):
                    self._conversations.pop(conversation_id, None)
            self._persist_state()

    async def _wait_for_task(
        self,
        run_id: str,
        task: asyncio.Task[DelegationResult],
    ) -> DelegationResult:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            run = self.runs.get(run_id)
            if run.status != "timed_out":
                raise
            message = run.error_message or f"Subagent {run.profile_name!r} timed out"
            raise KediExecutionError(message) from TimeoutError()

    def _timeout_run(
        self,
        run_id: str,
        task: _OwnedSubagentTask | asyncio.Task[DelegationResult],
        timeout: float,
    ) -> None:
        owned_task = self._task_for(run_id, required=False)
        if owned_task is None or owned_task.task is not _unwrap_task(task):
            return
        if owned_task.task.done():
            return
        self._mark_timed_out(run_id, owned_task, timeout)

    def _mark_timed_out(
        self,
        run_id: str,
        task: _OwnedSubagentTask | asyncio.Task[DelegationResult],
        timeout: float,
    ) -> None:
        owned_task = self._task_for(run_id, required=False)
        if owned_task is None or owned_task.task is not _unwrap_task(task):
            return
        if _running_loop() is not owned_task.loop:
            if owned_task.loop.is_closed():
                return
            owned_task.loop.call_soon_threadsafe(
                self._mark_timed_out,
                run_id,
                owned_task,
                timeout,
            )
            return
        if owned_task.task.done() or self.runs.get(run_id).status != "running":
            return
        timeout_error = TimeoutError(
            f"Subagent {self.runs.get(run_id).profile_name!r} timed out after {timeout:g} seconds"
        )
        timed_out = self.runs.transition(run_id, "timed_out", error=timeout_error)
        self.events.append(SubagentFailed(timed_out))
        with self._task_lock:
            self._cancel_requested.add(run_id)
        _schedule_owned_cancellation(owned_task)

    def _bridge_task_wait(
        self,
        run_id: str,
        owned_task: _OwnedSubagentTask,
    ) -> asyncio.Future[DelegationResult] | asyncio.Task[DelegationResult]:
        if _running_loop() is owned_task.loop:
            return asyncio.create_task(self._wait_for_task(run_id, owned_task.task))
        if owned_task.loop.is_closed():
            raise KediExecutionError(
                f"Subagent {run_id!r} owner event loop is closed before completion"
            )
        bridge = asyncio.run_coroutine_threadsafe(
            self._wait_for_task(run_id, owned_task.task),
            owned_task.loop,
        )
        return asyncio.wrap_future(bridge)

    async def _execute_run(
        self,
        *,
        run_id: str,
        root_run_id: str,
        parent_run_id: str | None,
        child_depth: int,
        definition: Any,
        evaluated_profile: Any | None,
        subagent: str,
        task: str,
        final_schema: dict[str, Any] | None,
        parent_profile: Any,
        parent_ceiling: SubagentSafetyCeiling,
        budgets: tuple[DelegationBudget, ...],
        concurrency: DelegationConcurrency,
        stack: tuple[tuple[str, str], ...],
        conversation_id: str,
        output_state: SubagentOutputState | None = None,
    ) -> DelegationResult:
        return await _execution._execute_run(
            self,
            run_id=run_id,
            root_run_id=root_run_id,
            parent_run_id=parent_run_id,
            child_depth=child_depth,
            definition=definition,
            evaluated_profile=evaluated_profile,
            subagent=subagent,
            task=task,
            final_schema=final_schema,
            output_state=output_state,
            parent_profile=parent_profile,
            parent_ceiling=parent_ceiling,
            budgets=budgets,
            concurrency=concurrency,
            stack=stack,
            conversation_id=conversation_id,
        )

    def _record_usage(
        self,
        run_id: str,
        span: TelemetrySpan,
        usage: InvocationUsage,
    ) -> None:
        # A run's token counts are what the backend measured; an unmeasured report adds
        # none, and _assert_measured refuses one when a token limit depends on it.
        run = self.runs.add_usage(
            run_id,
            requests=usage.requests,
            tool_calls=usage.tool_calls,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            total_tokens=usage.total_tokens or 0,
        )
        if usage.input_tokens is not None:
            span.set_attribute("gen_ai.usage.input_tokens", run.input_tokens)
        if usage.output_tokens is not None:
            span.set_attribute("gen_ai.usage.output_tokens", run.output_tokens)
        span.set_attribute("kedi.subagent.requests", run.requests)
        span.set_attribute("kedi.subagent.tool_calls", run.tool_calls)

    def _record_and_assert_usage(
        self,
        run_id: str,
        span: TelemetrySpan,
        usage: InvocationUsage,
        limits: SubagentUsageLimits,
    ) -> None:
        self._assert_measured(usage, limits)
        self._record_usage(run_id, span, usage)
        self._assert_usage_limits(run_id, limits)

    def _assert_token_limits_supported(self, adapter: object, limits: SubagentUsageLimits) -> None:
        """Refuse token limits, before the child runs, on an adapter that cannot count them."""

        limited = limits.token_limit_names()
        if limited and not adapter_supports(adapter, "token_usage"):
            from kedi.agent_adapter.telemetry import adapter_shortname

            raise KediExecutionError(
                f"Adapter {adapter_shortname(adapter)!r} reports no "
                f"token usage, so the subagent {', '.join(limited)} cannot be enforced"
            )

    def _assert_measured(self, usage: InvocationUsage, limits: SubagentUsageLimits) -> None:
        """A token limit holds only if every report measures the tokens it counts."""

        for label, count, limit in (
            ("input token", usage.input_tokens, limits.input_tokens_limit),
            ("output token", usage.output_tokens, limits.output_tokens_limit),
            ("total token", usage.total_tokens, limits.total_tokens_limit),
        ):
            if limit is not None and count is None:
                raise KediExecutionError(
                    f"Subagent {label} limit {limit} cannot be enforced: "
                    f"the backend did not report {label}s"
                )

    def _assert_usage_limits(self, run_id: str, limits: SubagentUsageLimits) -> None:
        run = self.runs.get(run_id)
        checks = (
            ("request", run.requests, limits.request_limit),
            ("tool call", run.tool_calls, limits.tool_calls_limit),
            ("input token", run.input_tokens, limits.input_tokens_limit),
            ("output token", run.output_tokens, limits.output_tokens_limit),
            ("total token", run.total_tokens, limits.total_tokens_limit),
        )
        for label, actual, limit in checks:
            if limit is not None and actual > limit:
                message = f"Subagent {label} limit {limit} exceeded: observed {actual}"
                if isinstance(limits, DefaultSubagentLimits):
                    message += (
                        f". `{_BUDGET_SETTINGS[label]}` in `> budget:` sets another limit, on an "
                        "adapter that keeps budgets"
                    )
                raise KediExecutionError(message)

    def _reserve_start(
        self,
        budgets: tuple[DelegationBudget, ...],
        concurrency: DelegationConcurrency,
    ) -> None:
        unique = tuple({id(budget): budget for budget in budgets}.values())
        with self._coordination_lock:
            if self._closed:
                raise RuntimeError("SubagentCoordinator is closed")
            exhausted = next(
                (budget for budget in unique if budget.started >= budget.limit),
                None,
            )
            if exhausted is not None:
                raise SubagentBudgetExceeded(
                    f"Subagent invocation limit {exhausted.limit} reached for profile "
                    f"{exhausted.owner_profile!r}"
                )
            if concurrency.active >= concurrency.limit or self._active_runs >= self.max_concurrency:
                raise SubagentConcurrencyExceeded(
                    f"Subagent concurrency limit {concurrency.limit} reached"
                )
            for budget in unique:
                budget.started += 1
            concurrency.active += 1
            self._active_runs += 1

    def _release_slot(self, concurrency: DelegationConcurrency) -> None:
        with self._coordination_lock:
            if concurrency.active < 1 or self._active_runs < 1:
                raise RuntimeError("Subagent concurrency slot underflow")
            concurrency.active -= 1
            self._active_runs -= 1
            self._wake_slot_waiters()

    async def wait_for_start_slot(self, parent_concurrency: DelegationConcurrency) -> None:
        """Wait until a child start would fit the concurrency limit, for `> task`, which has no
        model to report a rejection to. Model-driven and Python starts are still rejected at once."""

        loop = asyncio.get_running_loop()
        while True:
            with self._coordination_lock:
                concurrency = self._concurrency.get() or parent_concurrency
                if (
                    self._closed
                    or concurrency.active < concurrency.limit
                    and self._active_runs < self.max_concurrency
                ):
                    return
                released: asyncio.Future[None] = loop.create_future()
                self._slot_waiters.append((loop, released))
            await released

    def _wake_slot_waiters(self) -> None:
        """Called with the coordination lock held; waiters re-check the limit themselves."""

        waiters, self._slot_waiters = self._slot_waiters, []
        for loop, released in waiters:
            if not loop.is_closed():
                loop.call_soon_threadsafe(_resolve_slot_waiter, released)

    async def _run_child(
        self,
        *,
        run_id: str,
        subagent: str,
        task: str,
        final_schema: dict[str, Any] | None,
        adapter: SupportsSubagentExecution,
        profile: Any,
        tools: tuple[Any, ...],
        instructions: str | None,
        instruction_parts: tuple[Any, ...],
        approval_ceiling: tuple[Any, ...],
        conversation: SubagentConversationContext,
        limits: SubagentUsageLimits,
        output_state: SubagentOutputState | None = None,
    ) -> DelegationResult:
        return await _execution._run_child(
            self,
            run_id=run_id,
            subagent=subagent,
            task=task,
            final_schema=final_schema,
            output_state=output_state,
            adapter=adapter,
            profile=profile,
            tools=tools,
            instructions=instructions,
            instruction_parts=instruction_parts,
            approval_ceiling=approval_ceiling,
            conversation=conversation,
            limits=limits,
        )

    def _activate_conversation(
        self,
        *,
        conversation_id: str,
        profile_name: str,
        run_id: str,
        previous_run_id: str | None,
    ) -> None:
        with self._state_lock:
            conversation = self._conversations.get(conversation_id)
            if conversation is None:
                if previous_run_id is not None:
                    raise KediExecutionError(f"Unknown subagent conversation: {conversation_id!r}")
                self._conversations[conversation_id] = StoredConversation(
                    conversation_id=conversation_id,
                    profile_name=profile_name,
                    active_run_id=run_id,
                    turns=[],
                    adapter_state={},
                )
                return
            if conversation.profile_name != profile_name:
                raise KediExecutionError("A subagent conversation cannot change child profiles")
            if conversation.active_run_id is not None:
                raise KediExecutionError(
                    f"Subagent conversation {conversation_id!r} already has an active run"
                )
            if not conversation.turns or conversation.turns[-1].run_id != previous_run_id:
                raise KediExecutionError("Only the latest completed subagent run can be continued")
            if len(conversation.turns) >= MAX_SUBAGENT_CONVERSATION_TURNS:
                raise KediExecutionError(
                    f"Subagent conversation turn limit {MAX_SUBAGENT_CONVERSATION_TURNS} reached"
                )
            conversation.active_run_id = run_id

    def _deactivate_conversation(self, conversation_id: str, run_id: str) -> None:
        with self._state_lock:
            conversation = self._conversations.get(conversation_id)
            if conversation is not None and conversation.active_run_id == run_id:
                conversation.active_run_id = None

    def _conversation_context(self, conversation_id: str) -> SubagentConversationContext:
        with self._state_lock:
            conversation = self._conversations[conversation_id]
            return SubagentConversationContext(
                conversation_id=conversation_id,
                turns=tuple(conversation.turns),
                resume_state=dict(conversation.adapter_state),
            )

    def _record_success(
        self,
        *,
        conversation_id: str,
        run_id: str,
        task: str,
        result: DelegationResult,
        adapter_state: dict[str, Any],
    ) -> None:
        with self._state_lock:
            conversation = self._conversations[conversation_id]
            conversation.turns.append(
                SubagentTurn(
                    run_id=run_id,
                    task=task,
                    task_summary=result.task_summary,
                    final_result=result.final_result,
                )
            )
            conversation.active_run_id = None
            conversation.adapter_state = dict(adapter_state)
            self._results[run_id] = result

    def _continuable_run(
        self,
        run_id: str,
        *,
        allowed_subagents: tuple[str, ...],
        owner_profile_name: str,
    ) -> Any:
        try:
            run = self.runs.get(run_id)
        except KeyError:
            raise KediExecutionError(f"Unknown subagent run ID: {run_id!r}") from None
        if run.status != "completed":
            raise KediExecutionError("Only completed subagent runs can be continued")
        if (
            run.profile_name not in allowed_subagents
            or run.owner_profile_name != owner_profile_name
        ):
            raise KediExecutionError("The current profile does not own this subagent conversation")
        with self._state_lock:
            conversation = self._conversations.get(run.conversation_id)
            if conversation is None:
                raise KediExecutionError(f"Unknown subagent conversation: {run.conversation_id!r}")
            if conversation.active_run_id is not None:
                raise KediExecutionError("The subagent conversation is already running")
            if not conversation.turns or conversation.turns[-1].run_id != run_id:
                raise KediExecutionError("Only the latest completed subagent run can be continued")
        return run

    def _terminal_result(self, run_id: str) -> DelegationResult:
        try:
            run = self.runs.get(run_id)
        except KeyError:
            raise KediExecutionError(f"Unknown subagent run ID: {run_id!r}") from None
        if run.status == "completed":
            with self._state_lock:
                result = self._results.get(run_id)
            if result is None:
                raise KediExecutionError(f"Completed subagent run {run_id!r} has no result")
            return result
        if run.status in {"failed", "cancelled", "timed_out"}:
            message = run.error_message or f"Subagent {run.profile_name!r} {run.status}"
            raise KediExecutionError(message)
        raise KediExecutionError(f"Subagent run {run_id!r} is still {run.status}")

    def _restore_state(self) -> None:
        if self._state_store is None:
            return
        loaded = self._state_store.load()
        for run in loaded.runs:
            self.runs.restore(run)
        self._results.update(loaded.results)
        self._conversations.update(loaded.conversations)
        for conversation in self._conversations.values():
            conversation.active_run_id = None
        if any(run.error_type == "InterruptedError" for run in loaded.runs):
            self._persist_state()

    def _persist_state(self) -> None:
        if self._state_store is None:
            return
        with self._persistence_lock:
            with self._state_lock:
                results = dict(self._results)
                conversations = {
                    key: StoredConversation(
                        conversation_id=value.conversation_id,
                        profile_name=value.profile_name,
                        active_run_id=value.active_run_id,
                        turns=list(value.turns),
                        adapter_state=dict(value.adapter_state),
                    )
                    for key, value in self._conversations.items()
                }
            self._state_store.save(
                runs=self.runs.snapshot(),
                results=results,
                conversations=conversations,
            )


def _consume_wait_exception(waiter: asyncio.Future[DelegationResult]) -> None:
    if not waiter.cancelled():
        waiter.exception()


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _unwrap_task(
    owned_task: _OwnedSubagentTask | asyncio.Task[DelegationResult],
) -> asyncio.Task[DelegationResult]:
    if isinstance(owned_task, _OwnedSubagentTask):
        return owned_task.task
    return owned_task


def _create_subagent_task(
    coroutine: Any,
    *,
    name: str,
    context: Context,
) -> asyncio.Task[DelegationResult]:
    """Create a task in an explicitly retained ContextVar context."""

    # Create inside the retained context while keeping ownership in the current loop.
    return cast(
        asyncio.Task[DelegationResult],
        context.run(asyncio.create_task, coroutine, name=name),
    )


def _schedule_owned_cancellation(
    owned_task: _OwnedSubagentTask,
    completed: Future[None] | None = None,
) -> None:
    """Request cancellation in the child task's owner loop."""

    def cancel() -> None:
        try:
            owned_task.task.cancel()
        except BaseException as exc:  # noqa: BLE001 - handed to the waiting future
            if completed is not None and not completed.done():
                completed.set_exception(exc)
            return
        if completed is not None and not completed.done():
            completed.set_result(None)

    owned_task.loop.call_soon_threadsafe(cancel)


def _resolve_slot_waiter(released: asyncio.Future[None]) -> None:
    if not released.done():
        released.set_result(None)
