from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from kedi.core import KediRuntime
from kedi.optimization.config import OptimizerConfig
from kedi.optimization.gepa import GEPAOptimizer
from tests.optimization_helpers import make_optimize_span


def test_gepa_optimizer_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import kedi.optimization.gepa as gepa_module

    optimizer = gepa_module.GEPAOptimizer(
        OptimizerConfig(), KediRuntime(), tmp_path / "source.kedi"
    )
    assert optimizer._gepa_log_dir("proc name", "span/name") == (
        tmp_path / "source.kedi.gepa" / "proc_name__span_name"
    )

    assert optimizer.optimize_procedure(
        "p", ["x"], {}, [], [("x", "y")], None, lambda *_: (1, None)
    ) == (
        {},
        0.0,
    )
    with pytest.raises(ValueError, match="No training data"):
        optimizer.optimize_procedure(
            "p", ["x"], {}, [make_optimize_span()], [], None, lambda *_: (1, None)
        )

    runtime = KediRuntime()
    optimizer = GEPAOptimizer(OptimizerConfig(), runtime, tmp_path / "source.kedi")

    source_path = cast(Path, optimizer.source_path)
    optimized_path = source_path.with_suffix(source_path.suffix + ".optimized.json")
    optimized_path.write_text("{bad json", encoding="utf-8")
    optimizer._save_prompts_immediately("p", {"s": "prompt"})
    assert "prompt" in optimized_path.read_text(encoding="utf-8")

    optimizer.result_writer = None
    optimizer._save_prompts_immediately("p", {"s": "prompt"})

    cast(Any, optimizer).result_writer = SimpleNamespace(
        write_optimized_prompts=lambda prompts: (_ for _ in ()).throw(RuntimeError("disk"))
    )
    optimizer._save_prompts_immediately("p", {"s": "prompt"})
