"""GEPA's batch boundary. Only the metric runs the program."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from gepa.core.adapter import EvaluationBatch, GEPAAdapter

from kedi.candidates import SpanCall, candidate_scope, span_trace
from kedi.core.conversation import session_conversation
from kedi.lang.ast import OptimizeSpan
from kedi.reporter import Reporter

from .config import OptimizerConfig
from .services.metric_factory import metric_example
from .utils import normalize_optimized_prompt_prefix

Example = tuple[Any, Any]
Metric = Callable[[Any, Any], tuple[float, str | None]]
Calls = list[SpanCall]
Summary = dict[str, int]


@dataclass(frozen=True)
class Trajectory:
    calls: Calls
    feedback: str | None


@dataclass
class KediGEPAAdapter(GEPAAdapter[Example, Trajectory, Summary]):
    span: OptimizeSpan
    locator: str
    accepted: dict[str, str]
    metric: Metric
    config: OptimizerConfig
    reporter: Reporter
    evaluations: int = 0

    def evaluate(
        self, batch: list[Example], candidate: dict[str, str], capture_traces: bool = False
    ) -> EvaluationBatch[Trajectory, Summary]:
        prefix = normalize_optimized_prompt_prefix(self.span, candidate[self.locator])
        prefixes = {**self.accepted, self.locator: prefix}
        outputs: list[Summary] = []
        scores: list[float] = []
        trajectories: list[Trajectory] | None = [] if capture_traces else None
        for value, expected in batch:
            with (
                session_conversation(None),
                metric_example(),
                candidate_scope(prefixes),
                span_trace(
                    self.locator,
                    model=self.config.optimizer_model,
                    max_tokens=self.config.optimizer_model_max_tokens,
                ) as trace,
            ):
                try:
                    score, feedback = self.metric(value, expected)
                    score = float(score)
                    if not math.isfinite(score):
                        raise ValueError(f"Non-finite metric score: {score}")
                except Exception as exc:
                    score, feedback = 0.0, f"{type(exc).__name__}: {exc}"
            # GEPA persists seed outputs even with best-output tracking disabled.
            # Detailed calls belong only to the in-memory reflection trajectory.
            outputs.append(
                {"calls": len(trace.calls), "errors": sum(c.error is not None for c in trace.calls)}
            )
            scores.append(score)
            if trajectories is not None:
                trajectories.append(Trajectory(trace.calls, feedback))
            self.evaluations += 1
            self.reporter.emit(f"   [metric {self.evaluations}] score={score:.3f}", flush=True)
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[Trajectory, Summary],
        components_to_update: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        records = []
        for step, score in zip(eval_batch.trajectories or [], eval_batch.scores, strict=True):
            records.append(
                {
                    "Inputs": [
                        {
                            "Prompt": call.prompt,
                            "Media": [
                                {
                                    "name": m.name,
                                    "kind": m.kind,
                                    "media_type": m.media_type,
                                    "source": m.source,
                                    "bytes": m.size,
                                }
                                for m in call.media
                            ],
                        }
                        for call in step.calls
                    ],
                    "Generated Outputs": [call.error or str(call.output) for call in step.calls]
                    or ["Target span was not reached"],
                    "Feedback": f"Score: {score}\n{step.feedback or ''}",
                }
            )
        return {key: records for key in components_to_update}
