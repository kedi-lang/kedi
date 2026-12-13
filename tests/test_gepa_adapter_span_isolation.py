"""Only rendered inputs and target output fields reach the native adapter."""

from __future__ import annotations

import warnings

import pytest

from kedi.lang import compile_program, parse_program
from kedi.lang.ast import ProgramWithValidation
from kedi.optimization.config import OptimizerConfig
from kedi.optimization.gepa import GEPAOptimizer
from kedi.optimization.services import MetricFactory, TypeResolver
from tests.gepa_fakes import RangeAwareAdapter, Recorder, install_reflector


@pytest.fixture(autouse=True)
def _isolated_gepa_cwd(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _prepare(src: str):
    prog = parse_program(src)
    assert isinstance(prog, ProgramWithValidation)
    rt = compile_program(prog, agent=RangeAwareAdapter())
    proc = prog.procedures[0]
    resolver = TypeResolver(rt)
    param_types = resolver.resolve_param_types(proc)
    eval_suite = prog.evals[0]
    metric_def = eval_suite.metrics[0]
    dataset_name = metric_def.dataset_name or next(iter(eval_suite.datasets.keys()))
    metric = MetricFactory(rt).create_metric(metric_def, proc, dataset_name)
    return prog, rt, proc, param_types, eval_suite, metric


def _run_optimization(monkeypatch, src, train_data, max_calls=10):
    install_reflector(monkeypatch)
    Recorder.reset()
    prog, rt, proc, param_types, _, metric = _prepare(src)
    optimizer = GEPAOptimizer(
        config=OptimizerConfig(
            max_metric_calls=max_calls,
            reflection_model="mock/reflection",
        ),
        runtime=rt,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*appears unchanged.*")
        optimized, score = optimizer.optimize_procedure(
            proc_name=proc.name,
            proc_params=proc.params,
            param_types=param_types,
            spans=proc.optimize_spans,
            train_data=train_data,
            test_data=None,
            metric=metric,
        )
    return optimized, score, proc


# ── Span inputs are span-level, not procedure-level ──────────────────


def test_span_inputs_keys_are_span_level(monkeypatch: pytest.MonkeyPatch):
    ">> Procedure (a, b, c) with [p] = pre-<a>-<b> and span using <p>.\n    >> Predict kwargs keys must be {'p'}, never {'a','b','c'}."
    src = """
@proc(a: int, b: int, c: int) -> int:
  [p] = pre-<a>-<b>
  > optimize: only_span:
    >> Using <p> produce [y: int]
  = `y`

@eval: proc:
  > data: cases:
    = ```
    return [(((1,2,3)), None)]
    ```
  > metric: noop(cases):
    = ```
    _ = proc(*cases)
    return (1.0, None)
    ```
"""
    _run_optimization(monkeypatch, src, [(((1, 2, 3)), None)])

    assert Recorder.calls, "Target adapter should be called"
    for call in Recorder.calls:
        assert "pre-1-2" in call.prompt and "3" not in call.prompt


def test_span_input_values_are_computed_correctly(monkeypatch: pytest.MonkeyPatch):
    ">> Same setup as above, but also verify the VALUE of the span input 'p'.\n    >> Given a=1, b=2, [p] = pre-<a>-<b> should produce p = 'pre-1-2'."
    src = """
@proc(a: int, b: int, c: int) -> int:
  [p] = pre-<a>-<b>
  > optimize: value_span:
    >> Using <p> produce [y: int]
  = `y`

@eval: proc:
  > data: cases:
    = ```
    return [(((1,2,3)), None)]
    ```
  > metric: noop(cases):
    = ```
    _ = proc(*cases)
    return (1.0, None)
    ```
"""
    _run_optimization(monkeypatch, src, [(((1, 2, 3)), None)])

    assert Recorder.calls, "Target adapter should be called"
    assert "Using pre-1-2 produce" in Recorder.calls[0].prompt


def test_span_input_from_template_resolved_under_parallel(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("KEDI_PARALLEL", "1")
    src = """
@proc(a: int, b: int, c: int) -> int:
  >> Using <a> and <b> produce [p]
  > optimize: value_span:
    >> Using <p> produce [y: int]
  = `y`

@eval: proc:
  > data: cases:
    = ```
    return [(((1,2,3)), None)]
    ```
  > metric: noop(cases):
    = ```
    _ = proc(*cases)
    return (1.0, None)
    ```
"""
    _run_optimization(monkeypatch, src, [(((1, 2, 3)), None)])

    assert Recorder.calls, "Target adapter should be called"
    assert "Using -75.0 produce" in Recorder.calls[0].prompt


def test_all_training_examples_use_span_inputs(monkeypatch: pytest.MonkeyPatch):
    """With multiple training examples, EVERY Predict call should use
    span-level inputs, not just the first one."""
    src = """
@proc(a: int, b: int) -> int:
  [tag] = val-<a>
  > optimize: tagged:
    >> Given <tag> produce [y: int]
  = `y`

@eval: proc:
  > data: cases:
    = ```
    return [((10, 20), None), ((30, 40), None), ((50, 60), None)]
    ```
  > metric: noop(cases):
    = ```
    _ = proc(*cases)
    return (1.0, None)
    ```
"""
    _run_optimization(
        monkeypatch,
        src,
        [((10, 20), None), ((30, 40), None), ((50, 60), None)],
        max_calls=20,
    )

    assert len(Recorder.calls) >= 3, (
        f"Expected at least 3 Predict calls (one per training example), got {len(Recorder.calls)}"
    )
    for value in (10, 30, 50):
        assert any(f"Given val-{value} produce" in call.prompt for call in Recorder.calls)
    assert all("val-" in call.prompt for call in Recorder.calls)


def test_span_uses_direct_param_still_isolated(monkeypatch: pytest.MonkeyPatch):
    """If a span references a procedure parameter directly via <param>,
    only that specific parameter should appear as a span input,
    not all procedure parameters."""
    src = """
@proc(question: str, context: str, mode: str) -> str:
  > optimize: answer_span:
    >> Given the question: <question>
    The answer is [answer: str]
  = `answer`

@eval: proc:
  > data: cases:
    = ```
    return [(("What is 2+2?", "math", "simple"), None)]
    ```
  > metric: noop(cases):
    = ```
    _ = proc(*cases)
    return (1.0, None)
    ```
"""
    _run_optimization(
        monkeypatch,
        src,
        [(("What is 2+2?", "math", "simple"), None)],
    )

    assert Recorder.calls, "Target adapter should be called"
    for call in Recorder.calls:
        assert "What is 2+2?" in call.prompt
        assert "math" not in call.prompt and "simple" not in call.prompt


def test_span_outputs_listed_in_instructions(monkeypatch: pytest.MonkeyPatch):
    ">> A span with output [x: float] and [label: str] inside a procedure\n    >> that returns int. The span's instructions should reference the span's\n    output fields, not the procedure's return type."
    src = """
@proc(seed: str) -> int:
  > optimize: detailed_span:
    >> Produce a value [x: float] and a label [label: str]
  [result: int] = `int(x)`
  = `result`

@eval: proc:
  > data: cases:
    = ```
    return [("alpha", None)]
    ```
  > metric: noop(cases):
    = ```
    _ = proc(cases)
    return (1.0, None)
    ```
"""
    _run_optimization(monkeypatch, src, [("alpha", None)])

    assert Recorder.calls, "Target adapter should be called"
    assert Recorder.calls[0].schema == {"x": float, "label": str}


def test_a_failing_run_for_span_inputs_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    # An adapter that cannot make direct requests fails the run that computes <p>; GEPA says
    # so instead of optimizing against the procedure's arguments (#359).

    src = """
@proc(a: int, b: int, c: int) -> int:
  [p] = pre-<a>-<b>
  > optimize: only_span:
    >> Using <p> produce [y: int]
  = `y`

@eval: proc:
  > data: cases:
    = ```
    return [(((1,2,3)), None)]
    ```
  > metric: noop(cases):
    = ```
    _ = proc(*cases)
    return (1.0, None)
    ```
"""
    agent_only = compile_program

    def direct(prog, agent=None, **kwargs):
        return agent_only(prog, adapter=agent, **kwargs)

    monkeypatch.setitem(globals(), "compile_program", direct)
    _, score, _ = _run_optimization(monkeypatch, src, [((1, 2, 3), None)])
    assert score == 0
    assert "direct" in Recorder.reflections[0]
    assert not Recorder.calls
