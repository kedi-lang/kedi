"""Search one Kedi component with GEPA and resume its per-span checkpoint."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from gepa.api import optimize
from gepa.core.state import GEPAState

from kedi.reporter import Reporter

from .gepa_adapter import Example, KediGEPAAdapter
from .reflection import KEDI_PREFIX_TEMPLATE, Reflection
from .utils import normalize_optimized_prompt_prefix, span_to_instruction


def _check_checkpoint(directory: Path, locator: str, context: str) -> None:
    # GEPA evaluates the seed before loading its checkpoint. Reject legacy state
    # before that first model call, including when the old dependency is installed.
    message = f"Incompatible GEPA checkpoint in {directory} (possibly DSPy). Restart with --optimizer-fresh."
    try:
        state = GEPAState.load(str(directory))
    except ImportError as exc:
        raise ValueError(message) from exc
    if any(set(candidate) != {locator} for candidate in state.program_candidates):
        raise ValueError(message)
    metadata = directory / "other_prefixes.json"
    if not metadata.is_file() or metadata.read_text(encoding="utf-8") != context:
        raise ValueError(f"Other span prefixes changed or are unknown. {message}")


@dataclass
class GEPASession:
    train: list[Example]
    validation: list[Example]
    reflection: Reflection
    reporter: Reporter

    def log(self, message: str) -> None:
        self.reporter.emit(message, flush=True)

    def optimize_single_span(self, adapter: KediGEPAAdapter, directory: Path | None) -> str | None:
        locator = adapter.locator
        config = adapter.config
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            context = json.dumps({k: v for k, v in adapter.accepted.items() if v}, sort_keys=True)
            if (directory / "gepa_state.bin").exists():
                _check_checkpoint(directory, locator, context)
                self.log(
                    f"Resuming from {directory}. Increase --optimizer-max-metric-calls to extend the search."
                )
            else:
                (directory / "other_prefixes.json").write_text(context, encoding="utf-8")
        seed = span_to_instruction(adapter.span)
        self.log(
            f"Training examples: {len(self.train)}, validation examples: {len(self.validation)}, budget: {config.max_metric_calls}"
        )
        result = optimize(
            seed_candidate={locator: seed},
            trainset=self.train,
            valset=self.validation,
            adapter=adapter,
            reflection_lm=self.reflection,
            reflection_prompt_template=KEDI_PREFIX_TEMPLATE,
            max_metric_calls=config.max_metric_calls,
            reflection_minibatch_size=config.reflection_minibatch_size,
            run_dir=str(directory) if directory else None,
            logger=self,
            # Native outputs can include dynamically defined types and media.
            # Only the component texts and search state need to persist.
            track_best_outputs=False,
        )
        best = cast(dict[str, str], result.best_candidate)
        if locator not in best:
            warnings.warn(f"No optimized prompt found for {locator}", UserWarning)
            return None
        prefix = normalize_optimized_prompt_prefix(adapter.span, best[locator])
        if prefix == normalize_optimized_prompt_prefix(adapter.span, seed):
            warnings.warn(
                f"Optimized prompt for '{adapter.span.name}' appears unchanged.", UserWarning
            )
        return prefix
