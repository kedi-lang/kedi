from __future__ import annotations

import gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any, cast

import dspy
import pytest

from kedi.core import KediRuntime
from kedi.lang.ast import OutputSegment
from kedi.optimization.config import OptimizerConfig
from kedi.optimization.gepa import GEPAOptimizer
from kedi.optimization.services.gepa_metric_wrapper import GEPAMetricWrapper
from tests.optimization_helpers import make_optimize_span


def test_dspy_introspection_finds_student_predictor() -> None:
    from kedi.optimization.dspy_introspection import find_primary_predictor

    class StudentModule:
        student = SimpleNamespace(predictor=dspy.Predict("a -> b"))

    assert find_primary_predictor(StudentModule()) is not None


def test_gepa_metric_wrapper_id_cache_survives_id_reuse() -> None:
    # 5.7: a non-weakref-able prediction cached by id() must not hand its
    # score to a different object that reuses the id after it is deleted.
    class SlotPrediction:
        __slots__ = ()

    wrapper = GEPAMetricWrapper()
    prediction = SlotPrediction()
    wrapper._store_cached_feedback(prediction, 0.25, "feedback-one")
    freed_id = id(prediction)
    del prediction
    gc.collect()
    # Allocate many same-sized objects; on the unfixed code the freed id is
    # recycled quickly and the new object reads the dead score. With the fix
    # the cache holds the prediction alive, so its id can never be recycled —
    # either way no fresh object may ever hit the dead entry. (Whether the
    # allocator recycled the id on this run is not asserted: on fixed code
    # it cannot happen by design.)
    holders: list[object] = []
    for _ in range(200_000):
        candidate = SlotPrediction()
        holders.append(candidate)
        assert wrapper._lookup_cached_feedback(candidate) is None
        if id(candidate) == freed_id:
            break


def test_gepa_metric_wrapper_id_cache_rejects_stale_identity() -> None:
    # 5.7: an id-cache entry whose stored object is not the looked-up one
    # is stale and must not hit, even if the entry was planted directly.
    class SlotPrediction:
        __slots__ = ()

    wrapper = GEPAMetricWrapper()
    stored = SlotPrediction()
    other = SlotPrediction()
    wrapper._prediction_id_cache[id(other)] = (stored, (0.25, "stale"))
    assert wrapper._lookup_cached_feedback(other) is None


def test_gepa_metric_wrapper_helper_edges() -> None:
    wrapper = GEPAMetricWrapper()
    span = make_optimize_span("s", [OutputSegment(name="answer")])

    with pytest.raises(ValueError):
        wrapper._extract_input(cast(Any, None), ["x"])
    assert wrapper._extract_input(cast(Any, SimpleNamespace(_proc_inputs={"x": 1})), ["x"]) == 1
    assert wrapper._extract_input(
        cast(Any, SimpleNamespace(_proc_inputs={"x": 1, "y": 2})), ["x", "y"]
    ) == (
        1,
        2,
    )
    assert wrapper._extract_input(cast(Any, SimpleNamespace(x=1, y=2)), ["x", "y"]) == (
        1,
        2,
    )

    assert wrapper._extract_prediction_outputs(None, span) is None
    assert wrapper._extract_prediction_outputs(SimpleNamespace(answer=1), None) is None
    assert wrapper._extract_prediction_outputs(SimpleNamespace(answer=1), span) == {"answer": 1}
    assert wrapper._extract_prediction_outputs(SimpleNamespace(other=1), span) is None
    assert (
        wrapper._extract_prediction_outputs(
            SimpleNamespace(answer=1), make_optimize_span("no_outputs", [])
        )
        is None
    )
    x_span = make_optimize_span("x_out", [OutputSegment(name="x")])
    assert wrapper._extract_prediction_outputs(SimpleNamespace(x=1), x_span) == {"x": 1}

    assert wrapper._stringify_feedback(None) is None
    assert wrapper._stringify_feedback("ok") == "ok"
    assert wrapper._stringify_feedback(dspy.Prediction(score=0.5)) == "0.5"
    assert wrapper._stringify_feedback(123) == "123"

    prediction = object()
    assert wrapper._lookup_cached_feedback(prediction) is None
    wrapper._prediction_id_cache = cast(
        Any, SimpleNamespace(get=lambda _: (_ for _ in ()).throw(RuntimeError("bad")))
    )
    assert wrapper._lookup_cached_feedback(prediction) is None
    wrapper._prediction_id_cache = {}
    wrapper._store_cached_feedback(prediction, 0.25, "cached")
    assert wrapper._lookup_cached_feedback(prediction) == (0.25, "cached")

    class AttrPrediction:
        pass

    attr_prediction = AttrPrediction()
    wrapper._store_cached_feedback(attr_prediction, 0.75, None)
    assert wrapper._lookup_cached_feedback(attr_prediction) == (0.75, None)

    assert wrapper._extract_current_instructions(None) is None
    assert (
        wrapper._extract_current_instructions(SimpleNamespace(named_predictors=lambda: [])) is None
    )
    assert (
        wrapper._extract_current_instructions(
            SimpleNamespace(named_predictors=lambda: [(None, SimpleNamespace(signature=None))])
        )
        is None
    )
    assert (
        wrapper._extract_current_instructions(
            SimpleNamespace(
                named_predictors=lambda: [
                    SimpleNamespace(signature=SimpleNamespace(instructions="Given the fields"))
                ]
            )
        )
        is None
    )

    class BrokenModule:
        def named_predictors(self) -> object:
            raise RuntimeError("bad")

    assert wrapper._extract_current_instructions(BrokenModule()) is None

    long_default = "Given the fields " + ("x" * 80)
    assert (
        wrapper._extract_current_instructions(
            SimpleNamespace(
                predictor=SimpleNamespace(signature=SimpleNamespace(instructions=long_default))
            )
        )
        == long_default
    )
    named_only = SimpleNamespace(
        named_predictors=lambda: [
            (
                "main",
                SimpleNamespace(signature=SimpleNamespace(instructions="Optimized " + ("y" * 80))),
            )
        ]
    )
    assert wrapper._extract_current_instructions(named_only) == "Optimized " + ("y" * 80)

    student_instructions = "Student optimized " + ("z" * 80)
    student_predictor = dspy.Predict("x -> y")
    student_predictor.signature.instructions = student_instructions

    class StudentBackedModule:
        student = SimpleNamespace(predictor=student_predictor)

    assert wrapper._extract_current_instructions(StudentBackedModule()) == student_instructions
    assert (
        wrapper._extract_current_instructions(
            SimpleNamespace(predictor=SimpleNamespace(signature=SimpleNamespace(instructions="")))
        )
        is None
    )


def test_gepa_metric_wrapper_wrap_metric_success_error_and_cache() -> None:
    wrapper = GEPAMetricWrapper()
    span = make_optimize_span("s", [OutputSegment(name="answer")])

    calls: list[tuple[Any, Any]] = []

    def metric(input_val: Any, expected: Any) -> tuple[float, str]:
        calls.append((input_val, expected))
        return (0.8, "good")

    gepa_metric = wrapper.wrap_metric(metric, ["x"], span=span, module_ref=None)
    gold = dspy.Example(x=1, _expected=2).with_inputs("x")
    pred = dspy.Prediction(answer="ok")
    result = gepa_metric(gold, pred)
    assert result.score == 0.8
    assert result.feedback == "good"
    assert calls == [(1, 2)]
    assert gepa_metric(gold, pred).score == 0.8

    def broken_metric(_: Any, __: Any) -> tuple[float, str | None]:
        raise RuntimeError("bad")

    broken = wrapper.wrap_metric(broken_metric, ["x"])
    broken_result = broken(gold, dspy.Prediction())
    assert broken_result.score == 0.0
    assert "GEPA metric error" in broken_result.feedback

    module_ref = SimpleNamespace(
        predictor=SimpleNamespace(signature=SimpleNamespace(instructions="Use module."))
    )
    no_override = wrapper.wrap_metric(metric, ["x"], span=span, module_ref=module_ref)
    assert no_override(gold, dspy.Prediction(other="ignored")).score == 0.8


def test_gepa_metric_wrapper_coalesces_parallel_prediction_callbacks() -> None:
    class BarrierReporter:
        def emit(self, message: str, *, flush: bool = False, end: str = "\n") -> None:
            del flush, end
            if message.endswith("starting..."):
                rendezvous.wait(timeout=2)

        def progress_char(self, char: str = ".") -> None:
            del char

    rendezvous = Barrier(2)
    wrapper = GEPAMetricWrapper(reporter=cast(Any, BarrierReporter()))
    calls: list[tuple[Any, Any]] = []

    def metric(input_value: Any, expected: Any) -> tuple[float, str]:
        calls.append((input_value, expected))
        return 1.0, "ok"

    wrapped = wrapper.wrap_metric(metric, ["value"])
    gold = dspy.Example(value="input", _expected="expected").with_inputs("value")
    prediction = dspy.Prediction(answer="same")

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: wrapped(gold, prediction), range(2)))

    assert [result.score for result in results] == [1.0, 1.0]
    assert calls == [("input", "expected")]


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


def test_dspy_metric_scopes_prefix_without_mutating_the_span():
    from kedi.candidates import candidate_prefix
    from kedi.optimization.utils import span_to_instruction

    key = "kedi:group:main:p.s"
    span = make_optimize_span("s")
    line = span.template_lines[0]
    line.optimized_prompt_prefix = "saved"
    module = SimpleNamespace(predictor=SimpleNamespace(signature=SimpleNamespace()))
    observed = []

    def metric(value, expected):
        observed.append(candidate_prefix(key, line.optimized_prompt_prefix))
        assert line.optimized_prompt_prefix == "saved"
        return value, None

    wrapped = GEPAMetricWrapper().wrap_metric(
        metric, ["x"], span=span, module_ref=module, locator=key
    )
    assert wrapped(dspy.Example(x=1), None).score == 1
    base = span_to_instruction(span, include_optimized_prefix=False)
    module.predictor.signature.instructions = f"candidate\n{base}"
    assert wrapped(dspy.Example(x=0), None).score == 0
    assert observed == ["saved", "candidate"]
    assert candidate_prefix(key, line.optimized_prompt_prefix) == "saved"


def test_distinct_predictions_serialize_nested_procedures():
    from threading import Event

    from kedi.lang import compile_program, parse_program
    from kedi.optimization.services import MetricFactory

    entered, other, released = Event(), Event(), Event()

    def pause(row):
        if row == "a":
            entered.set()
            other.wait(0.5)
        else:
            other.set()
            released.wait(3)

    program = parse_program("""@solve(x):
  > optimize: t:
    >> Say <x> [answer]
  @inner():
    = <answer>
  `pause(x)`
  = <inner()>
@eval: solve:
  > data: rows:
    = `[]`
  > metric: exact(rows):
    = `solve(rows) == expected`
""")
    runtime = compile_program(program, adapter=None, runtime_globals={"pause": pause})
    proc = program.procedures[0]
    metric = MetricFactory(runtime).create_metric(program.evals[0].metrics[0], proc, "rows")
    wrapped = GEPAMetricWrapper().wrap_metric(
        metric, ["x"], span=proc.optimize_spans[0], locator="kedi:group:main:solve.t"
    )

    def run(row):
        return wrapped(dspy.Example(x=row, _expected=row), dspy.Prediction(answer=row)).score

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run, "a")
        assert entered.wait(3)
        second = pool.submit(run, "b")
        try:
            assert first.result(timeout=3) == 1
        finally:
            released.set()
        assert second.result(timeout=3) == 1
