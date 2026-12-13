"""Service for creating metric functions that evaluate procedures."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
from functools import cache
from typing import Any

from ...agent_adapter.conversation import ConversationState
from ...agent_adapter.execution import run_sync
from ...lang import compile_program, parse_program
from ...lang.ast import EvalMetric, ProcedureDef
from ...lang.compiler import _eval_python_inline, _execute_python_block
from ...lang.compiler.environment import KediRuntime
from ...lang.compiler.module_loader import _program_source_path
from ..utils import normalize_metric_result

# A Python metric may wrap several calls to the same Kedi metric. Reuse the
# compilation across those calls, and release the whole program at row exit.
_EXAMPLE_RUNTIME: ContextVar[Callable[[KediRuntime], KediRuntime] | None] = ContextVar(
    "kedi_metric_runtime", default=None
)


@contextmanager
def metric_example() -> Generator[None]:
    """Run Kedi metrics in disposable compilations of their original sources."""
    with ExitStack() as stack:

        @cache
        def compile_example(source: KediRuntime) -> KediRuntime:
            assert source._program is not None and source._source_text is not None
            path = _program_source_path(source._program)
            program = parse_program(
                source._source_text,
                source_path=str(path) if path is not None else None,
                source_map=source._source_map,
            )
            state = None
            if source.conversation_state is not None:
                state = stack.enter_context(closing(ConversationState()))
            runtime = compile_program(
                program,
                agent=source.adapter if source.default_mode == "agent" else None,
                adapter=source.adapter if source.default_mode == "direct" else None,
                runtime_globals=source._initial_globals_env,
                default_agent_profile=source.default_agent_profile,
                executor=source.executor,
                engine=source._engine,
                conversation_state=state,
                loop_iteration_limit=source.loop_iteration_limit,
                run_budget=source.run_budget,
            )
            stack.callback(lambda: run_sync(runtime.aclose()))
            return runtime

        token = _EXAMPLE_RUNTIME.set(compile_example)
        try:
            yield
        finally:
            _EXAMPLE_RUNTIME.reset(token)


class MetricFactory:
    """Service for creating metric closures that call procedures.

    Metrics are Python code blocks that receive dataset values and call
    the procedure, then compare results to expected outputs.
    """

    def __init__(self, runtime: KediRuntime):
        """Initialize metric factory.

        Args:
            runtime: Compiled Kedi runtime with access to procedures
        """
        self.runtime = runtime

    def create_metric(
        self,
        metric_def: EvalMetric,
        procedure: ProcedureDef,
        dataset_name: str,
    ) -> Callable[[Any, Any], tuple[float, str | None]]:
        """Create metric function that calls procedure.

        The metric function:
        - Receives (input_val, expected_output) from optimizer
        - Executes metric code with dataset variable bound
        - Metric code internally calls procedure and compares results
        - Returns (score, feedback) tuple

        Args:
            metric_def: Metric definition from eval suite
            procedure: Procedure being optimized
            dataset_name: Name of dataset variable in metric code

        Returns:
            Metric function: (input, expected_output) -> (score, feedback)
        """

        def metric_fn(input_val: Any, expected_output: Any) -> tuple[float, str | None]:
            """Metric function called by optimizer.

            Args:
                input_val: Input value(s) - single value or tuple for multi-param
                expected_output: Expected output for comparison

            Returns:
                (score, feedback) tuple
            """
            try:
                # Prepare metric environment with dataset variable
                # Dataset can be either input_val or (input_val, expected_output) tuple
                metric_env = {dataset_name: input_val}

                # Also provide expected_output as a separate variable
                metric_env["expected"] = expected_output

                # If single param, also bind directly to param name for convenience
                if len(procedure.params) == 1:
                    metric_env[procedure.params[0]] = input_val
                else:
                    # Multi-param: unpack tuple into individual params
                    if isinstance(input_val, tuple):
                        for param_name, arg_val in zip(procedure.params, input_val):
                            metric_env[param_name] = arg_val

                # Execute metric code (which internally calls procedure)
                # Set _current_env before execution so rt.m() calls work
                example = _EXAMPLE_RUNTIME.get()
                runtime = example(self.runtime) if example else self.runtime
                token = runtime._current_env.set(metric_env)
                try:
                    if metric_def.is_block:
                        val = _execute_python_block(metric_def.code, runtime, metric_env)
                    else:
                        val = _eval_python_inline(runtime, metric_def.code, metric_env)
                finally:
                    runtime._current_env.reset(token)

                # Process result - must return (float, str | None)
                return normalize_metric_result(val)

            except Exception as e:
                # Metric execution failed - return 0.0 score with error
                return (0.0, f"error: {e}")

        return metric_fn
