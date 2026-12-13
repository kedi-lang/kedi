"""GEPA optimizer for prompt optimization using native Kedi evaluation."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from ..groups import group_locator
from ..lang.ast import OptimizeSpan
from ..lang.compiler.environment import KediRuntime
from ..reporter import CliReporter, Reporter
from ..resolved_types import ResolvedKediType
from .config import OptimizerConfig
from .gepa_adapter import KediGEPAAdapter
from .gepa_session import GEPASession
from .interfaces import OptimizerAdapter
from .reflection import build_reflection_lm
from .utils import extract_output_fields


def _saved_prefixes(module: str, procedure: str, spans: list[OptimizeSpan]) -> dict[str, str]:
    return {
        group_locator(module, f"{procedure}.{span.name}"): prefix
        for span in spans
        if span.template_lines and (prefix := span.template_lines[0].optimized_prompt_prefix)
    }


class GEPAOptimizer(OptimizerAdapter):
    """Optimize one template at a time, carrying earlier winners forward."""

    def __init__(
        self,
        config: OptimizerConfig,
        runtime: KediRuntime | None = None,
        source_path: Path | None = None,
        reporter: Reporter | None = None,
    ):
        """Initialize GEPA optimizer.

        Args:
            config: Optimizer configuration with model and token settings
            runtime: Optional Kedi runtime for structured type handling
            source_path: Path to source .kedi file for saving optimized prompts
        """
        self.config = config
        self.runtime = runtime
        self.source_path = source_path
        self._reporter = reporter or CliReporter()
        # One optimizer covers the CLI's procedure loop. Even a procedure we
        # haven't reached yet may already have a prefix from the results file.
        self._accepted: dict[str, str] = {}
        if runtime is not None and runtime._program is not None:
            for proc in runtime._program.procedures:
                self._accepted.update(
                    _saved_prefixes(runtime.module_name, proc.name, proc.optimize_spans)
                )

        if source_path:
            from .services import OptimizationResultWriter

            self.result_writer = OptimizationResultWriter(source_path)
        else:
            self.result_writer = None

    def _gepa_log_dir(self, proc_name: str, span_name: str) -> Path | None:
        """Per-span directory for GEPA ``run_dir`` (``gepa_state.bin`` resume)."""
        if not self.source_path:
            return None
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in f"{proc_name}__{span_name}")
        return self.source_path.parent / f"{self.source_path.name}.gepa" / safe

    def optimize_procedure(
        self,
        proc_name: str,
        proc_params: list[str],
        param_types: dict[str, ResolvedKediType],
        spans: list[OptimizeSpan],
        train_data: Iterable[tuple[Any, Any]],
        test_data: Iterable[tuple[Any, Any]] | None,
        metric: Callable[[Any, Any], tuple[float, str | None]],
    ) -> tuple[dict[str, str], float]:
        """Optimize procedure spans using GEPA."""
        if not spans:
            return {}, 0.0

        train_list = list(train_data)
        if not train_list:
            raise ValueError(f"No training data provided for '{proc_name}'")

        validation = (
            list(test_data)[: self.config.max_validation_examples]
            if test_data is not None
            else (train_list[: len(train_list) // 4] if len(train_list) >= 4 else train_list)
        )
        module = self.runtime.module_name if self.runtime else "main"
        reflection = build_reflection_lm(
            self.runtime.adapter if self.runtime else None, self.config, self._reporter
        )
        session = GEPASession(train_list, validation, reflection, self._reporter)
        optimized: dict[str, str] = {}
        accepted = self._accepted
        accepted.update(_saved_prefixes(module, proc_name, spans))
        scores = []
        for index, span in enumerate(spans, 1):
            self._reporter.emit(f"GEPA Optimization: Span {index}/{len(spans)} - '{span.name}'")
            if not extract_output_fields(span):
                raise ValueError(f"Optimize span '{span.name}' must have at least one output field")
            locator = group_locator(module, f"{proc_name}.{span.name}")
            others = {key: value for key, value in accepted.items() if key != locator}
            adapter = KediGEPAAdapter(span, locator, others, metric, self.config, self._reporter)
            prefix = session.optimize_single_span(adapter, self._gepa_log_dir(proc_name, span.name))
            if prefix is None:
                continue
            optimized[span.name] = accepted[locator] = prefix
            self._save_prompts_immediately(proc_name, optimized)

            # Preserve the historical score: first ten training rows per accepted span.
            sample = adapter.evaluate(train_list[:10], {locator: prefix})
            score = sum(min(1.0, max(0.0, s)) for s in sample.scores) / len(sample.scores)
            scores.append(score)
            self._reporter.emit(f"   Training score: {score:.4f}")
        return optimized, sum(scores) / len(scores) if scores else 0.0

    def _save_prompts_immediately(
        self,
        proc_name: str,
        optimized_prompts: dict[str, str],
    ) -> None:
        """Save optimized prompts immediately after extraction."""
        if not self.result_writer:
            return

        try:
            assert self.source_path is not None
            optimized_path = self.source_path.with_suffix(
                self.source_path.suffix + ".optimized.json"
            )
            existing_prompts: dict[str, dict[str, str]] = {}

            if optimized_path.exists():
                try:
                    with open(optimized_path, encoding="utf-8") as f:
                        existing_prompts = json.load(f)
                except (json.JSONDecodeError, OSError):
                    existing_prompts = {}

            existing_prompts.setdefault(proc_name, {}).update(optimized_prompts)
            self.result_writer.write_optimized_prompts(existing_prompts)
            self._reporter.emit(f"   💾 Saved optimized prompts to {optimized_path.name}")
        except Exception as e:
            self._reporter.emit(f"   ⚠️  Failed to save prompts: {e}")
