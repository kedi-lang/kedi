"""Deterministic runtime helpers for native Kedi control flow."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from functools import partial
from time import perf_counter
from typing import Any

from kedi import _durability
from kedi.realtime.streams import named_session, named_stream

from ...core import KediRuntime
from ...engine import waiting
from ...errors import KediTraceFrame, LoopIterationLimitError
from ...groups import form_fingerprint, group_member, group_scope
from ..ast import (
    ActiveForm,
    ConditionalLoopStmt,
    GroupStmt,
    IfStmt,
    LoopStmt,
    ProcDefStmt,
    Stmt,
    TemplateBlock,
    TypeDefStmt,
)
from .environment import ScopeFrame, assert_not_cli_args_identifier
from .evaluation import evaluate_python_inline, render_prompt_parts


def evaluate_condition(
    rt: KediRuntime,
    stmt: IfStmt | ConditionalLoopStmt,
    env: dict[str, Any],
) -> bool:
    """Evaluate one deterministic or model-classified control condition."""
    label = "loop condition" if isinstance(stmt, ConditionalLoopStmt) else "if condition"
    with rt.trace_frame(
        KediTraceFrame(
            kind="condition",
            label=label,
            span=stmt.condition_loc or stmt.loc,
        )
    ):
        if stmt.condition_segments is not None:
            claim = render_prompt_parts(rt, stmt.condition_segments, env)
            with group_member(stmt):
                return rt._evaluate_claim(claim)
        result = evaluate_python_inline(
            rt,
            stmt.condition_code,
            env,
            span=stmt.condition_loc or stmt.loc,
        )
        if type(result) is not bool:
            raise TypeError(
                "Kedi control-flow condition must return an exact bool; "
                f"received {type(result).__name__}"
            )
        return result


def evaluate_iterable(
    rt: KediRuntime,
    stmt: LoopStmt,
    env: dict[str, Any],
) -> Iterator[Any]:
    """Evaluate one loop header and return its iterator without materializing it.

    A loop over a stream runs once per chunk, as each one arrives.
    """
    # A stream is a promise, so it is never tested for truth.
    stream = named_stream(rt, stmt.iterable_code, env)
    if stream is not None:
        return stream.chunks()
    session = named_session(rt, stmt.iterable_code, env)
    if session is not None:
        return session.chunks()
    evaluated = evaluate_python_inline(
        rt,
        stmt.iterable_code,
        env,
        span=stmt.iterable_loc or stmt.loc,
    )
    if not hasattr(evaluated, "__iter__") or not callable(getattr(evaluated, "__iter__", None)):
        raise TypeError(
            f"Kedi loop expression must return an Iterable; received {type(evaluated).__name__}"
        )
    try:
        return iter(evaluated)
    except TypeError as exc:
        raise TypeError(
            "Kedi loop expression returned an invalid Iterable; "
            f"received {type(evaluated).__name__}"
        ) from exc


@contextmanager
def managed_loop_iterator(values: Iterator[Any]) -> Generator[Iterator[Any], None, None]:
    """Close a loop iterator when traversal finishes or its body fails."""
    try:
        yield values
    finally:
        close = getattr(values, "close", None)
        if callable(close):
            close()


@contextmanager
def group_trace(
    rt: KediRuntime, stmt: GroupStmt, procedure: str | None
) -> Generator[list[Stmt], None, None]:
    """Run a group's active form under its trace frame and its source-independent identity.

    Yields the body to execute. Without a supplied form, an optimizer result runs as the
    optimizer's form: its prompt prefix ahead of the span it was derived from.
    """
    qualified = stmt.name if procedure is None else f"{procedure}.{stmt.name}"
    form = stmt.form or _source_form(stmt)
    with (
        rt.trace_frame(
            KediTraceFrame(kind="group", label=f"{stmt.kind} {qualified}", span=stmt.loc)
        ),
        group_scope(
            module=rt.module_name,
            qualified_name=qualified,
            kind=stmt.kind,
            body=form.body,
            canonical=form.canonical,
            producer=form.producer,
            parent=form.parent,
            note=form.note,
        ),
    ):
        yield form.body


def _source_form(stmt: GroupStmt) -> ActiveForm:
    # An optimize span's body is one template block, which the optimizer prefixes.
    block = stmt.body[0] if stmt.kind == "optimize" else None
    prefix = block.lines[0].optimized_prompt_prefix if isinstance(block, TemplateBlock) else None
    if prefix is None:
        return ActiveForm(stmt.body, stmt.canonical, "source")
    return ActiveForm(
        stmt.body,
        f"{prefix}\n\n{stmt.canonical}",
        "optimizer",
        parent=form_fingerprint(stmt.canonical),
    )


@contextmanager
def branch_trace(
    rt: KediRuntime, stmt: IfStmt, *, alternative: bool
) -> Generator[None, None, None]:
    """Add the selected branch to Kedi's source-mapped traceback stack."""
    with rt.trace_frame(
        KediTraceFrame(
            kind="if",
            label="else branch" if alternative else "if branch",
            span=stmt.loc,
        )
    ):
        yield


@contextmanager
def loop_trace(
    rt: KediRuntime, stmt: LoopStmt | ConditionalLoopStmt
) -> Generator[None, None, None]:
    """Cover iterable evaluation and traversal with one loop trace frame."""
    with rt.trace_frame(KediTraceFrame(kind="loop", label="loop", span=stmt.loc)):
        yield


@contextmanager
def iteration_trace(rt: KediRuntime, index: int) -> Generator[None, None, None]:
    """Name one loop iteration in the trace. Its requests and Python then have a call path of
    their own, whatever order the iterations run in (#119)."""
    with rt.trace_frame(
        KediTraceFrame(kind="iteration", label=f"iteration {index + 1}", iteration=index)
    ):
        yield


def assert_conditional_loop_capacity(rt: KediRuntime, completed_iterations: int) -> None:
    """Permit exactly the configured count and reject the next true iteration."""
    if completed_iterations >= rt.loop_iteration_limit:
        raise LoopIterationLimitError(
            f"Kedi conditional loop exceeded its iteration limit ({rt.loop_iteration_limit})"
        )


@contextmanager
def child_scope(rt: KediRuntime, parent: dict[str, Any]) -> Generator[ScopeFrame, None, None]:
    """Activate one lexical child frame and restore the previous frame afterward."""
    frame = ScopeFrame(parent=parent)
    token = rt._current_env.set(frame)
    try:
        yield frame
    finally:
        rt._current_env.reset(token)


@contextmanager
def loop_binding(
    rt: KediRuntime,
    env: dict[str, Any],
    name: str,
    value: Any,
) -> Generator[ScopeFrame, None, None]:
    """Create one isolated iteration frame containing its synthetic binder."""
    assert_not_cli_args_identifier(name)
    with child_scope(rt, env) as frame:
        frame.declare_synthetic(name, value)
        yield frame


def frame_promise_dependencies(frame: ScopeFrame) -> list[Any]:
    """Return unique futures produced inside one iteration frame."""
    from ...promise import KediPromise

    dependencies: list[Any] = []
    seen: set[int] = set()
    for value in dict.values(frame):
        if not isinstance(value, KediPromise):
            continue
        identity = id(value._future)
        if identity in seen:
            continue
        seen.add(identity)
        dependencies.append(value._future)
    return dependencies


@contextmanager
def active_scope(rt: KediRuntime, frame: ScopeFrame) -> Generator[None, None, None]:
    """Reactivate a retained frame for its deferred map continuation."""
    token = rt._current_env.set(frame)
    try:
        yield
    finally:
        rt._current_env.reset(token)


def await_map_futures(futures: list[Any]) -> None:
    """Drain every map continuation and then surface the first failure."""
    first_error: BaseException | None = None
    with waiting(*futures):
        for future in futures:
            try:
                future.result()
            except BaseException as exc:  # noqa: BLE001 - preserve scheduler failure semantics
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error


def run_map_continuations(
    rt: KediRuntime,
    stmt: LoopStmt,
    frames: list[ScopeFrame],
    continuation: Any,
) -> None:
    """Schedule one continuation per retained iteration frame and join the stage."""
    if not frames or stmt.map_body is None:
        return

    from ...telemetry import add_counter, record_histogram, runtime_span

    attributes = {"kedi.map.iteration_count": len(frames)}
    with rt.trace_frame(KediTraceFrame(kind="map", label="map stage", span=stmt.map_loc)):
        with runtime_span(
            "map stage",
            "map_stage",
            attributes=attributes,
            metric_attributes={},
        ):
            add_counter(
                "runtime",
                "kedi.map.iterations",
                len(frames),
                attributes={"state": "scheduled"},
            )
            futures: list[Any] = []
            # A durable run replays what continuations change in shared values in the order they
            # made the changes, so it says when each of them starts (#119).
            bodies = _durability._bodies()
            serialized = bodies is None and defines_scoped_names(stmt.map_body)

            def execute(index: int, frame: ScopeFrame) -> None:
                add_counter(
                    "runtime",
                    "kedi.map.iterations",
                    attributes={"state": "started"},
                )
                try:
                    with iteration_trace(rt, index):
                        continuation(index, frame)
                except BaseException:  # noqa: BLE001 - retain the original map failure
                    add_counter(
                        "runtime",
                        "kedi.map.iterations",
                        attributes={"state": "failed"},
                    )
                    raise
                add_counter(
                    "runtime",
                    "kedi.map.iterations",
                    attributes={"state": "completed"},
                )

            for index, frame in enumerate(frames):
                dependencies = frame_promise_dependencies(frame)
                body = partial(execute, index, frame)
                if bodies is not None:
                    futures.append(bodies.starts(index, rt._engine, dependencies, body))
                    continue
                future = rt._engine.schedule(dependencies, body)
                futures.append(future)
                if serialized:
                    # Definitions belong to the enclosing invocation, not each worker.
                    # Keep their publication ordered, but still drain later iterations
                    # if an earlier one fails.
                    try:
                        rt._engine.wait(future)
                    except BaseException:  # noqa: BLE001 - surfaced after draining the stage
                        pass
            wait_started_at = perf_counter()
            try:
                await_map_futures(futures)
            finally:
                record_histogram(
                    "runtime",
                    "kedi.map.wait.duration",
                    max(0.0, perf_counter() - wait_started_at),
                    unit="s",
                )


def defines_scoped_names(statements: list[Stmt]) -> bool:
    """Find declarations that mutate the enclosing procedure/type environment."""
    for statement in statements:
        if isinstance(statement, (ProcDefStmt, TypeDefStmt)):
            return True
        if isinstance(statement, GroupStmt):
            body = statement.form.body if statement.form is not None else statement.body
            if defines_scoped_names(body):
                return True
        elif isinstance(statement, IfStmt):
            if defines_scoped_names(statement.body) or defines_scoped_names(
                statement.else_body or []
            ):
                return True
        elif isinstance(statement, LoopStmt):
            if defines_scoped_names(statement.body) or defines_scoped_names(
                statement.map_body or []
            ):
                return True
        elif isinstance(statement, ConditionalLoopStmt) and defines_scoped_names(statement.body):
            return True
    return False
