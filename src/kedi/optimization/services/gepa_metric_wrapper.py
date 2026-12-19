"""Service for wrapping Kedi metrics for GEPA optimization."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, Optional

import dspy
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

from ...reporter import CliReporter, Reporter
from ..dspy_introspection import (
    extract_signature_instructions,
    find_primary_predictor,
    is_non_default_instruction,
)
from ..utils import normalize_optimized_prompt_prefix


class GEPAMetricWrapper:
    """Service for wrapping Kedi metrics to work with GEPA.

    GEPA metrics receive (gold: Example, pred: Prediction, ...) but
    Kedi metrics expect (input, expected_output). This service bridges
    the gap by extracting inputs from DSPy examples and calling the Kedi
    metric directly. The metric calls the procedure normally, which uses
    the optimized prompt injected into the span's template.

    Note on concurrency: applying overrides/prefix mutates ``TemplateLine``
    fields on the shared span AST. DSPy's evaluator runs metric callbacks
    on a ``ThreadPoolExecutor`` (default ``dspy.settings.num_threads == 8``),
    so two concurrent callbacks can interleave apply/restore and leak the
    wrong override into the next callback (or the post-compile scoring
    pass). We serialize the entire apply→evaluate→restore region with
    ``_span_lock`` to keep the mutation atomic; the lock is fast because
    the heavy lifting (LM calls) already happened before ``gepa_metric``
    runs.
    """

    def __init__(self, *, reporter: Reporter | None = None) -> None:
        self._reporter = reporter or CliReporter()
        # Results by prediction identity: DSPy calls the metric again for a prediction it has
        # scored. Equal predictions of different rows must not share a result, and
        # `dspy.Prediction` compares and hashes by content. Keeping the prediction stops its
        # id from being reused by a new object.
        self._prediction_cache: dict[int, tuple[Any, tuple[float, Optional[str]]]] = {}
        # Serializes apply/restore of span.template_lines mutations across
        # concurrent metric callbacks. See class docstring.
        self._span_lock = threading.Lock()

    def wrap_metric(
        self,
        kedi_metric: Callable[[Any, Any], tuple[float, str | None]],
        proc_params: list[str],
        *,
        span: Any = None,
        module_ref: Any = None,
    ) -> Callable:
        """Wrap Kedi metric for GEPA.

        Args:
            kedi_metric: Kedi metric function (input, expected) -> (score, feedback)
            proc_params: Procedure parameter names
            span: Optimize span whose template receives prompt/output overrides
            module_ref: Reference to GEPA's module (for extracting current instructions)
        Returns:
            GEPA-compatible metric function
        """
        progress: dict[str, Any] = {
            "count": 0,
            # Evaluations (cache hits aside) that produced a score, and those that raised.
            "scored": 0,
            "errors": 0,
            "first_error": None,
            "total_score": 0.0,
            "best_score": float("-inf"),
            "start_time": time.monotonic(),
        }

        def gepa_metric(
            gold: dspy.Example,
            pred: dspy.Prediction,
            trace=None,
            pred_name=None,
            pred_trace=None,
            **context: Any,
        ):
            """GEPA metric function."""
            with self._span_lock:
                progress["count"] += 1
                cnt = progress["count"]
            # Not compared to max_metric_calls: GEPA's budget counts internal eval units;
            # DSPy may invoke this callback more often than that.
            self._reporter.emit(f"   [metric callback {cnt}] starting...", flush=True)

            try:
                example_obj = context.get("module_inputs", gold)
                prediction_obj = context.get("module_outputs", pred)
                # The apply/restore region must be atomic with the kedi_metric
                # call (which reads the just-applied prefix/override); otherwise
                # parallel DSPy evaluator threads race and leak overrides past
                # their own restore. See class docstring.
                with self._span_lock:
                    cached = self._lookup_cached_feedback(
                        prediction_obj
                    ) or self._lookup_cached_feedback(pred)
                    if cached is not None:
                        cached_score, cached_feedback = cached
                        payload = ScoreWithFeedback(
                            score=cached_score,
                            feedback=cached_feedback or "",
                        )
                        report_message = f"   [metric callback {cnt}] cache hit"
                    else:
                        input_val = self._extract_input(example_obj, proc_params)
                        expected_output = getattr(example_obj, "_expected", None)
                        prompt_handle = None
                        output_override_handle = None
                        try:
                            # Extract outputs from DSPy prediction and inject them into the span.
                            # This ensures the Kedi procedure uses the DSPy-generated outputs.
                            if span and prediction_obj:
                                output_override = self._extract_prediction_outputs(
                                    prediction_obj,
                                    span,
                                )
                                if output_override:
                                    output_override_handle = self._apply_output_override(
                                        span,
                                        output_override,
                                    )

                            if module_ref:
                                optimized_prompt = self._extract_current_instructions(module_ref)
                                prompt_handle = self._apply_prompt_prefix(span, optimized_prompt)

                            raised_before = getattr(kedi_metric, "errors", 0)
                            score, feedback = kedi_metric(input_val, expected_output)
                            if getattr(kedi_metric, "errors", 0) > raised_before:
                                progress["errors"] += 1
                                progress["first_error"] = progress["first_error"] or getattr(
                                    kedi_metric, "last_error", None
                                )
                            else:
                                progress["scored"] += 1
                            score_float = float(score)
                            feedback_text = self._stringify_feedback(feedback)

                            progress["total_score"] += score_float
                            avg = progress["total_score"] / cnt
                            elapsed = time.monotonic() - progress["start_time"]
                            if score_float > progress["best_score"]:
                                progress["best_score"] = score_float
                            report_message = (
                                f"   [metric callback {cnt}] score={score_float:.3f}  "
                                f"avg={avg:.3f}  best={progress['best_score']:.3f}  "
                                f"({elapsed:.0f}s)"
                            )
                            payload = ScoreWithFeedback(
                                score=score_float,
                                feedback=feedback_text or "",
                            )
                            self._store_cached_feedback(prediction_obj, score_float, feedback_text)
                            self._store_cached_feedback(pred, score_float, feedback_text)
                        finally:
                            self._restore_prompt_prefix(prompt_handle)
                            self._restore_output_override(output_override_handle)
                self._reporter.emit(report_message, flush=True)
                return payload
            except Exception:  # noqa: BLE001 - user metric: a failure scores 0.0 with its traceback
                import traceback

                error_msg = traceback.format_exc()
                with self._span_lock:
                    progress["errors"] += 1
                    progress["first_error"] = (
                        progress["first_error"] or error_msg.strip().splitlines()[-1][:300]
                    )
                    avg = progress["total_score"] / cnt
                    elapsed = time.monotonic() - progress["start_time"]
                    payload = ScoreWithFeedback(
                        score=0.0,
                        feedback=f"GEPA metric error: {error_msg}",
                    )
                    self._store_cached_feedback(pred, 0.0, payload.feedback)
                    report_message = (
                        f"   [metric callback {cnt}] score=0.000 (error)  "
                        f"avg={avg:.3f}  best={progress['best_score']:.3f}  "
                        f"({elapsed:.0f}s)"
                    )
                self._reporter.emit(report_message, flush=True)
                return payload

        setattr(gepa_metric, "_progress", progress)
        return gepa_metric

    def _extract_input(self, gold: dspy.Example, proc_params: list[str]) -> Any:
        """Extract input value from gold example.

        Prefers _proc_inputs if available (original procedure parameters),
        otherwise falls back to extracting from proc_params fields.
        """
        if gold is None:
            raise ValueError("Metric requires module inputs to be available")

        # Check if we have stored procedure inputs (from span-aware formatting)
        if hasattr(gold, "_proc_inputs"):
            proc_inputs = gold._proc_inputs
            if len(proc_params) == 1:
                return proc_inputs[proc_params[0]]
            return tuple(proc_inputs[param] for param in proc_params)

        # Fallback: extract from proc_params fields directly
        if len(proc_params) == 1:
            return getattr(gold, proc_params[0])
        return tuple(getattr(gold, param) for param in proc_params)

    def _apply_prompt_prefix(self, span: Any, instructions: str | None):
        """Temporarily apply optimized instructions to the span's first line."""
        if instructions is None or not span or not getattr(span, "template_lines", None):
            return None
        first_line = span.template_lines[0]
        original = first_line.optimized_prompt_prefix
        first_line.optimized_prompt_prefix = (
            normalize_optimized_prompt_prefix(span, instructions) or None
        )
        return first_line, original

    def _restore_prompt_prefix(self, handle: Any) -> None:
        if not handle:
            return
        line, original = handle
        line.optimized_prompt_prefix = original

    def _extract_prediction_outputs(
        self,
        prediction: Any,
        span: Any,
    ) -> dict[str, Any] | None:
        """Extract output values from DSPy prediction that match the span's outputs."""
        if not prediction or not span:
            return None

        from ..utils import extract_output_fields

        output_fields = extract_output_fields(span)

        if not output_fields:
            return None

        # Extract values from prediction
        outputs = {}
        for field_name, _ in output_fields:
            if hasattr(prediction, field_name):
                outputs[field_name] = getattr(prediction, field_name)

        return outputs if outputs else None

    def _apply_output_override(self, span: Any, outputs: dict[str, Any]) -> Any:
        """Apply output override to ALL template lines in the span."""
        if not span or not outputs:
            return None
        if not hasattr(span, "template_lines") or not span.template_lines:
            return None

        # Store original values for all lines and set override on all of them
        # This is necessary because a span can have multiple template lines
        originals = []
        for line in span.template_lines:
            originals.append((line, line.optimized_output_override))
            line.optimized_output_override = outputs

        return originals

    def _restore_output_override(self, handle: Any) -> None:
        """Restore original output override for all lines."""
        if not handle:
            return
        # Handle is now a list of (line, original) tuples
        for line, original in handle:
            line.optimized_output_override = original

    # Removed prediction-based output override; metric evaluates Kedi directly

    def _stringify_feedback(self, feedback: Any) -> Optional[str]:
        """Convert arbitrary feedback into a printable string."""
        if feedback is None:
            return None
        if isinstance(feedback, str):
            return feedback
        if isinstance(feedback, dspy.Prediction):
            # Avoid recursive nesting; extract textual portion
            text = getattr(feedback, "feedback", None)
            return str(text) if text is not None else str(getattr(feedback, "score", ""))
        return str(feedback)

    def _lookup_cached_feedback(
        self,
        prediction: Any,
    ) -> Optional[tuple[float, Optional[str]]]:
        """The (score, feedback) recorded for this very prediction object, if any."""
        entry = self._prediction_cache.get(id(prediction))
        return entry[1] if entry is not None and entry[0] is prediction else None

    def _store_cached_feedback(
        self,
        prediction: Any,
        score: float,
        feedback: Optional[str],
    ) -> None:
        """Record (score, feedback) for this prediction object."""
        if prediction is not None:
            self._prediction_cache[id(prediction)] = (prediction, (score, feedback))

    def _extract_current_instructions(self, module: dspy.Module) -> str | None:
        """Extract current optimized instructions from GEPA's module."""
        if not module:
            return None
        try:
            predictor = find_primary_predictor(module)
            if predictor is None:
                predictor = getattr(module, "predictor", None)
            if predictor is None and hasattr(module, "named_predictors"):
                named = module.named_predictors()
                if named:
                    first = named[0]
                    predictor = first[1] if isinstance(first, tuple) else first
            instructions = extract_signature_instructions(predictor)
            if instructions and is_non_default_instruction(instructions):
                return instructions
            return None
        except Exception:  # noqa: BLE001 - a module without a predictor surface has none
            return None
