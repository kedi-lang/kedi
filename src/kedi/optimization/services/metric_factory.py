"""Service for creating metric functions that evaluate procedures."""

from __future__ import annotations

from typing import Any

from ...core.rows import evaluation_row
from ...lang.ast import EvalMetric, ProcedureDef
from ...lang.compiler import _eval_python_inline, _execute_python_block
from ...lang.compiler.environment import KediRuntime
from ..utils import normalize_metric_result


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
    ) -> ProcedureMetric:
        """Create the metric that runs ``metric_def`` over one dataset row of ``procedure``."""
        return ProcedureMetric(self.runtime, metric_def, procedure, dataset_name)


class ProcedureMetric:
    """A metric over one procedure: ``(input, expected_output) -> (score, feedback)``.

    Metric code that raises scores 0.0 with the error as its feedback; ``errors`` counts those
    calls and ``last_error`` names the latest, so an optimizer can tell them from real zeros.
    """

    def __init__(
        self,
        runtime: KediRuntime,
        metric_def: EvalMetric,
        procedure: ProcedureDef,
        dataset_name: str,
    ) -> None:
        self.runtime = runtime
        self.metric_def = metric_def
        self.procedure = procedure
        self.dataset_name = dataset_name
        self.errors = 0
        self.last_error: str | None = None

    def __call__(self, input_val: Any, expected_output: Any) -> tuple[float, str | None]:
        try:
            # The dataset variable holds the row's input; `expected` its expected output.
            metric_env = {self.dataset_name: input_val, "expected": expected_output}
            params = self.procedure.params
            if len(params) == 1:
                metric_env[params[0]] = input_val
            elif isinstance(input_val, tuple):
                # Multi-param: unpack the tuple into the parameter names.
                metric_env.update(zip(params, input_val))

            # The metric code calls the procedure; _current_env lets its model calls resolve.
            token = self.runtime._current_env.set(metric_env)
            try:
                # Each example is one row: it starts from empty history and artifacts (#409).
                with evaluation_row():
                    if self.metric_def.is_block:
                        val = _execute_python_block(self.metric_def.code, self.runtime, metric_env)
                    else:
                        val = _eval_python_inline(self.runtime, self.metric_def.code, metric_env)
                    return normalize_metric_result(val)
            finally:
                self.runtime._current_env.reset(token)

        except Exception as e:  # noqa: BLE001 - user metric: a failure scores 0.0
            self.errors += 1
            # One line: a Kedi error carries its stack trace, and its end names the cause.
            self.last_error = " ".join(f"{type(e).__name__}: {e}".split())[-300:]
            return (0.0, f"error: {e}")
