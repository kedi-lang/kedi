"""Service for formatting training data as DSPy Examples."""

from __future__ import annotations

from typing import Any

import dspy

from ...lang.ast import OptimizeSpan
from ...lang.compiler.environment import KediRuntime
from ...promise import force
from ...reporter import NullReporter, Reporter


class DSPyExampleFormatter:
    """Service for formatting training data as DSPy Examples.

    Converts (input, expected_output) tuples into dspy.Example objects
    with proper input field specification. When a span is provided,
    computes span-level inputs from procedure parameters.
    """

    def __init__(self, runtime: KediRuntime, *, reporter: Reporter | None = None):
        """Initialize formatter with runtime for span input computation.

        Args:
            runtime: Kedi runtime for executing procedures to get span inputs
        """
        self.runtime = runtime
        self._reporter = reporter or NullReporter()

    def format_examples(
        self,
        data: list[tuple[Any, Any]],
        proc_params: list[str],
        span: OptimizeSpan | None = None,
        proc_name: str | None = None,
    ) -> list[dspy.Example]:
        """Format training data as DSPy Examples.

        Args:
            data: List of (input, expected_output) tuples
            proc_params: List of procedure parameter names
            span: Optional span to compute span-level inputs from
            proc_name: Optional procedure name for span input computation

        Returns:
            List of dspy.Example objects with span input fields (if span provided)
            or procedure parameter fields (fallback)
        """
        examples = []
        total = len(data)

        for idx, (input_val, expected_output) in enumerate(data, 1):
            # Build input dict from input_val (procedure parameters)
            proc_input_dict = {}
            if len(proc_params) == 1:
                proc_input_dict[proc_params[0]] = input_val
            else:
                # Multi-param: input_val should be tuple
                if isinstance(input_val, tuple):
                    for param, val in zip(proc_params, input_val):
                        proc_input_dict[param] = val
                else:
                    # Assume single value maps to first param
                    proc_input_dict[proc_params[0]] = input_val

            # If span provided, compute span inputs from procedure parameters
            if span and proc_name:
                span_inputs = self._compute_span_inputs(span, proc_name, proc_input_dict)
                if idx == 1 or idx % 5 == 0 or idx == total:
                    self._reporter.emit(f"   Formatting example {idx}/{total}...", flush=True)
                input_fields = list(span_inputs.keys())
            else:
                # Fallback: use procedure parameters
                span_inputs = proc_input_dict
                input_fields = proc_params

            # Create Example with span input fields
            example_dict = {
                "_expected": expected_output,  # Metadata for metric
                "_proc_inputs": proc_input_dict,  # Store original proc inputs for metric
            }
            example_dict.update(span_inputs)  # Add span input values

            # Mark the span inputs as DSPy input fields
            example = dspy.Example(**example_dict).with_inputs(*input_fields)
            examples.append(example)

        return examples

    def _compute_span_inputs(
        self,
        span: OptimizeSpan,
        proc_name: str,
        proc_inputs: dict[str, Any],
    ) -> dict[str, str]:
        """Compute span input values from procedure parameters.

        Executes the procedure up to the span to get the actual span input values
        (e.g., prettified_architecture from architecture parameter).

        Args:
            span: Optimize span
            proc_name: Procedure name
            proc_inputs: Dict of procedure parameter name -> value

        Returns:
            Dict of span input name -> computed string value
        """
        from ..utils import extract_input_fields

        span_input_names = extract_input_fields(span)

        if not span_input_names:
            return {}

        # Fast path: if all span inputs are direct procedure parameters, skip the
        # expensive procedure call (which would trigger LLM calls).
        if all(name in proc_inputs for name in span_input_names):
            return {name: str(proc_inputs[name]) for name in span_input_names}

        # Slow path: the span reads values the procedure computes, so run it and capture them.
        from kedi.errors import KediExecutionError

        proc = self.runtime._procedures[proc_name]
        original_env = self.runtime._current_env.get()
        captured_env: dict[str, Any] = {}

        def capture_environment(env: dict[str, Any]) -> None:
            nonlocal captured_env
            if any(name in env for name in span_input_names):
                captured_env = env

        capture_token = self.runtime._procedure_env_observer.set(capture_environment)
        try:
            self.runtime._invoke_procedure(proc, list(proc_inputs.values()))
            # force(): in parallel mode a template output is a KediPromise; a failed one raises.
            found = {
                name: str(force(captured_env[name]))
                for name in span_input_names
                if name in captured_env
            }
        except Exception as exc:
            # Optimizing against the procedure's own arguments instead would score every
            # candidate on the wrong inputs, so the run that fails is reported.
            raise KediExecutionError(
                f"GEPA ran {proc_name!r} to compute the inputs of its span, and the run failed: "
                f"{exc}"
            ) from exc
        finally:
            self.runtime._procedure_env_observer.reset(capture_token)
            if self.runtime._current_env.get() is not original_env:
                self.runtime._current_env.set(original_env)

        missing = [name for name in span_input_names if name not in found]
        if missing:
            # The procedure's own arguments in their place would optimize the span blind.
            raise KediExecutionError(
                f"GEPA ran {proc_name!r} to compute the inputs of span {span.name!r}, but "
                f"{', '.join(missing)} never reached the procedure's own scope. A span inside a "
                "loop or another nested block cannot be optimized: its inputs exist only in "
                "that block."
            )
        return found
