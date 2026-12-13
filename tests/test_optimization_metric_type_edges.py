from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from kedi.lang import compile_program, parse_program
from kedi.lang.ast import ProcedureDef
from kedi.optimization.services.metric_factory import MetricFactory


def test_metric_factory_inline_error_and_normalization_edges() -> None:
    rt = compile_program(parse_program("@p(a, b):\n  = ok\n"), adapter=None)
    factory = MetricFactory(rt)
    proc = ProcedureDef("p", ["a", "b"])

    inline_metric = factory.create_metric(
        cast(Any, SimpleNamespace(code="0.25", is_block=False)),
        proc,
        "case",
    )
    assert inline_metric("single", "expected") == (0.25, None)

    broken_metric = factory.create_metric(
        cast(Any, SimpleNamespace(code="1 / 0", is_block=False)),
        ProcedureDef("p", ["x"]),
        "case",
    )
    assert broken_metric("input", "expected")[0] == 0.0

    from kedi.optimization.utils import normalize_metric_result

    with pytest.raises(TypeError, match="Metric tuple result"):
        normalize_metric_result((1, 2, 3))
    assert normalize_metric_result("0.5") == (0.5, None)
    assert normalize_metric_result(True) == (1.0, None)


@pytest.mark.asyncio
async def test_gepa_native_types_and_type_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai.models.test import TestModel

    from kedi.agent_adapter import PydanticAdapter
    from kedi.optimization.config import OptimizerConfig
    from kedi.optimization.gepa_adapter import KediGEPAAdapter
    from kedi.reporter import NullReporter

    program = parse_program("""@p(query):
  > optimize: s:
    >> For <query> return [plain], [count: int], [items: list[int]]
  = `str((plain, count, items))`
@eval: p:
  > data: rows:
    = `[]`
  > metric: match(rows):
    = `p(rows) == expected`
""")
    output = {"plain": "ok", "count": 2, "items": [1, 2]}
    runtime = compile_program(
        program, adapter=PydanticAdapter(TestModel(custom_output_args=output))
    )
    proc = program.procedures[0]
    key = "kedi:group:main:p.s"
    metric = MetricFactory(runtime).create_metric(program.evals[0].metrics[0], proc, "rows")
    adapter = KediGEPAAdapter(
        proc.optimize_spans[0], key, {}, metric, OptimizerConfig(), NullReporter()
    )
    rows = [("hello", str(tuple(output.values())))]
    try:
        batch = adapter.evaluate(rows, {key: ""}, capture_traces=True)
        assert batch.scores == [1]
        assert batch.trajectories[0].calls[0].output == str(output)

        def fail_resolve(*args, **kwargs):
            raise RuntimeError("bad type")

        monkeypatch.setattr("kedi.lang.compiler.type_system.KediType.resolve", fail_resolve)
        failed = adapter.evaluate(rows, {key: ""}, True)
        assert failed.scores == [0]
        assert "bad type" in failed.trajectories[0].feedback
    finally:
        await runtime.aclose()
