"""Comprehensive tests for optimization services."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from kedi.lang import compile_program, parse_program
from kedi.lang.ast import EvalSuite, OptimizeSpan, ProcedureDef, Program
from kedi.optimization.services import (
    MetricFactory,
    OptimizationDataLoader,
    OptimizationResultWriter,
    OptimizedPromptLoader,
    TypeResolver,
)
from kedi.optimization.services.program_loader import (
    load_program_with_optimized_prompts,
)
from kedi.optimization.utils import extract_output_fields
from tests.optimization_helpers import parse_validation_program

# ==================== OptimizationDataLoader Tests ====================


def test_data_loader_single_param():
    """Test loading data with single parameter."""
    src = """
@test(x: int) -> int:
  = `x * 2`

@eval: test:
  > data: cases:
    = ```
    return [(1, 2), (2, 4), (3, 6)]
    ```
"""
    prog = parse_validation_program(src)
    rt = compile_program(prog, adapter=None)

    loader = OptimizationDataLoader(rt)
    eval_suite = prog.evals[0]
    train_data = loader.load_training_data(eval_suite, "cases")

    assert len(train_data) == 3
    assert train_data[0] == (1, 2)
    assert train_data[1] == (2, 4)
    assert train_data[2] == (3, 6)


def test_data_loader_multi_param():
    """Test loading data with multiple parameters."""
    src = """
@add(a: int, b: int) -> int:
  = `a + b`

@eval: add:
  > data: cases:
    = ```
    return [((1, 2), 3), ((2, 3), 5), ((3, 4), 7)]
    ```
"""
    prog = parse_validation_program(src)
    rt = compile_program(prog, adapter=None)

    loader = OptimizationDataLoader(rt)
    eval_suite = prog.evals[0]
    train_data = loader.load_training_data(eval_suite, "cases")

    assert len(train_data) == 3
    assert train_data[0] == ((1, 2), 3)


def test_data_loader_test_data():
    """Test loading test data separately."""
    src = """
@test(x: int) -> int:
  = `x * 2`

@eval: test:
  > data: cases:
    = ```
    return [(1, 2)]
    ```
  > test_data: test_cases:
    = ```
    return [(4, 8), (5, 10)]
    ```
"""
    prog = parse_validation_program(src)
    rt = compile_program(prog, adapter=None)

    loader = OptimizationDataLoader(rt)
    eval_suite = prog.evals[0]

    train_data = loader.load_training_data(eval_suite, "cases")
    test_data = loader.load_test_data(eval_suite, "cases")

    assert len(train_data) == 1
    assert test_data is None  # test_data uses different name

    test_data = loader.load_test_data(eval_suite, "test_cases")
    assert test_data is not None
    assert len(test_data) == 2


def test_data_loader_dict_format():
    """Test loading data from dictionary."""
    src = """
@test(x: int) -> int:
  = `x * 2`

@eval: test:
  > data: cases:
    = ```
    return {"a": 2, "b": 4, "c": 6}
    ```
"""
    prog = parse_validation_program(src)
    rt = compile_program(prog, adapter=None)

    loader = OptimizationDataLoader(rt)
    eval_suite = prog.evals[0]
    train_data = loader.load_training_data(eval_suite, "cases")

    assert len(train_data) == 3
    assert all(isinstance(item, tuple) for item in train_data)


def test_data_loader_errors_inline_data_and_tuple_normalization():
    src = """
@test(x: int) -> int:
  = `x`

@eval: test:
  > data: inline_cases:
    = `[(1, 2), (3, 4, 5), 6]`
  > data: broken:
    = `1 / 0`
  > test_data: inline_tests:
    = `[(7, 8)]`
  > test_data: broken_tests:
    = `1 / 0`
"""
    prog = parse_validation_program(src)
    rt = compile_program(prog, adapter=None)
    loader = OptimizationDataLoader(rt)
    eval_suite = prog.evals[0]

    assert loader.load_training_data(eval_suite, "inline_cases") == [
        (1, 2),
        (3, None),
        (6, None),
    ]
    assert loader.load_training_data(eval_suite) == [(1, 2), (3, None), (6, None)]
    assert loader.load_test_data(eval_suite, "inline_tests") == [(7, 8)]
    assert loader.load_test_data(EvalSuite("test"), "missing") is None

    with pytest.raises(ValueError, match="No training datasets"):
        loader.load_training_data(EvalSuite("test"))
    with pytest.raises(ValueError, match="Dataset 'missing' not found"):
        loader.load_training_data(eval_suite, "missing")
    with pytest.raises(RuntimeError, match="Error loading training data 'broken'"):
        loader.load_training_data(eval_suite, "broken")
    with pytest.raises(RuntimeError, match="Error loading test data 'broken_tests'"):
        loader.load_test_data(eval_suite, "broken_tests")
    with pytest.raises(ValueError, match="must return an iterable"):
        loader._convert_to_list("abc", "letters")
    with pytest.raises(ValueError, match="must return an iterable"):
        loader._convert_to_list(123, "number")


def test_data_loader_empty_tuple_raises_clear_error():
    # B13: an empty-tuple row must surface a clear ValueError, not a raw IndexError from item[0].
    rt = compile_program(parse_program("= ok\n"), adapter=None)
    loader = OptimizationDataLoader(rt)
    with pytest.raises(ValueError, match="empty tuple"):
        loader._format_data_as_tuples([()])
    # The lenient 3+ tuple normalization is unchanged (intentional, test-locked behavior).
    assert loader._format_data_as_tuples([(1, 2), (3, 4, 5), 6]) == [
        (1, 2),
        (3, None),
        (6, None),
    ]


# ==================== MetricFactory Tests ====================


def test_metric_factory_simple_metric():
    """Test creating a simple metric function."""
    src = """
@test(x: int) -> int:
  = `x * 2`

@eval: test:
  > data: cases:
    = ```
    return [(1, 2)]
    ```
  > metric: check(cases):
    = ```
    # cases is the input value, expected is available separately
    result = test(cases)
    return (1.0 if result == expected else 0.0, None)
    ```
"""
    prog = parse_validation_program(src)
    rt = compile_program(prog, adapter=None)

    factory = MetricFactory(rt)
    eval_suite = prog.evals[0]
    proc = prog.procedures[0]
    metric_def = eval_suite.metrics[0]

    metric_fn = factory.create_metric(metric_def, proc, "cases")

    # Test metric function - pass the input value and expected output
    score, feedback = metric_fn(1, 2)
    assert score == 1.0
    assert feedback is None

    score, feedback = metric_fn(1, 3)
    assert score == 0.0


def test_metric_factory_with_feedback():
    """Test metric that returns feedback."""
    src = """
@test(x: int) -> int:
  = `x * 2`

@eval: test:
  > data: cases:
    = ```
    return [(1, 2)]
    ```
  > metric: check(cases):
    = ```
    result = test(cases)
    if result == expected:
        return (1.0, None)
    else:
        return (0.0, f"Expected {expected}, got {result}")
    ```
"""
    prog = parse_validation_program(src)
    rt = compile_program(prog, adapter=None)

    factory = MetricFactory(rt)
    eval_suite = prog.evals[0]
    proc = prog.procedures[0]
    metric_def = eval_suite.metrics[0]

    metric_fn = factory.create_metric(metric_def, proc, "cases")

    score, feedback = metric_fn(1, 3)
    assert score == 0.0
    assert feedback == "Expected 3, got 2"


def test_metric_factory_bool_return():
    """Test metric that returns boolean."""
    src = """
@test(x: int) -> int:
  = `x * 2`

@eval: test:
  > data: cases:
    = ```
    return [(1, 2)]
    ```
  > metric: check(cases):
    = ```
    result = test(cases)
    return result == expected
    ```
"""
    prog = parse_validation_program(src)
    rt = compile_program(prog, adapter=None)

    factory = MetricFactory(rt)
    eval_suite = prog.evals[0]
    proc = prog.procedures[0]
    metric_def = eval_suite.metrics[0]

    metric_fn = factory.create_metric(metric_def, proc, "cases")

    score, feedback = metric_fn(1, 2)
    assert score == 1.0

    score, feedback = metric_fn(1, 3)
    assert score == 0.0


# ==================== TypeResolver Tests ====================


def test_type_resolver_basic_types():
    """Test resolving basic Python types."""
    src = """
@test(x: int, y: str) -> float:
  = `float(x) + len(y)`
"""
    prog = parse_program(src)
    rt = compile_program(prog, adapter=None)

    resolver = TypeResolver(rt)
    proc = prog.procedures[0]
    param_types = resolver.resolve_param_types(proc)

    assert "x" in param_types
    assert param_types["x"] is int


def test_type_resolver_reads_structured_param_type_exprs():
    src = """
@test(items: list[str]) -> str:
  = ok
"""
    prog = parse_program(src)
    rt = compile_program(prog, adapter=None)

    resolver = TypeResolver(rt)
    proc = prog.procedures[0]
    param_types = resolver.resolve_param_types(proc)

    assert "items" in param_types
    assert getattr(param_types["items"], "__origin__", None) is list
    assert getattr(param_types["items"], "__args__", ()) == (str,)


def test_type_resolver_no_annotations():
    """Test resolver handles missing type annotations."""
    src = """
@test(x, y) -> float:
  = `float(x) + len(y)`
"""
    prog = parse_program(src)
    rt = compile_program(prog, adapter=None)

    resolver = TypeResolver(rt)
    proc = prog.procedures[0]
    param_types = resolver.resolve_param_types(proc)

    # Should return empty dict if no annotations
    assert param_types == {}


def test_type_resolver_outputs_defaults_typing_constructs_and_failures():
    # No-annotation params/outputs keep their defaults; resolvable annotations
    # resolve. A written-but-unresolvable annotation (``MissingType``) now
    # raises instead of silently being omitted/downgraded.
    src = """
@test(items: list[int], raw) -> str:
  = ok
"""
    prog = parse_program(src)
    rt = compile_program(prog, adapter=None)
    resolver = TypeResolver(rt)
    proc = prog.procedures[0]

    param_types = resolver.resolve_param_types(proc)
    assert "items" in param_types
    assert "raw" not in param_types

    assert resolver.resolve_output_types([]) == {}
    outputs = resolver.resolve_output_types(
        [
            ("plain", None),
            ("count", "int"),
            ("items", "list[int]"),
        ]
    )
    assert outputs["plain"] is str
    assert outputs["count"] is int
    assert getattr(outputs["items"], "__origin__", None) is list

    # Unresolvable param/output annotations fail loud.
    bad_proc = parse_program("@bad(missing: MissingType) -> str:\n  = ok\n").procedures[0]
    with pytest.raises(TypeError, match="Unknown type annotation MissingType"):
        resolver.resolve_param_types(bad_proc)
    with pytest.raises(TypeError, match="Unknown type annotation MissingType"):
        resolver.resolve_output_types([("unknown", "MissingType")])


def test_type_resolver_unresolvable_annotations_raise(monkeypatch):
    rt = compile_program(parse_program("= ok"), adapter=None)
    resolver = TypeResolver(rt)

    # No annotations -> omitted.
    assert resolver.resolve_param_types(ProcedureDef("plain", ["x"])) == {}

    # A resolution that returns None for a written annotation now raises
    # rather than silently omitting/downgrading.
    monkeypatch.setattr(
        "kedi.optimization.services.type_resolver.KediType.resolve",
        lambda self, runtime, env, metadata=False: None,
    )
    proc = ProcedureDef("broken", ["x"], param_type_annotations={"x": "int"})
    with pytest.raises(TypeError, match="Unknown type annotation"):
        resolver.resolve_param_types(proc)
    with pytest.raises(TypeError, match="Unknown type annotation"):
        resolver.resolve_output_types([("value", "int")])

    # A resolution that raises propagates.
    def fail_resolve(self: Any, runtime: Any, env: Any, metadata: bool = False) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr("kedi.optimization.services.type_resolver.KediType.resolve", fail_resolve)
    with pytest.raises(RuntimeError, match="boom"):
        resolver.resolve_output_types([("value", "int")])

    # A resolution returning a non-type value falls back to str (output path).
    def resolve_to_value(self: Any, runtime: Any, env: Any, metadata: bool = False) -> object:
        return object()

    monkeypatch.setattr(
        "kedi.optimization.services.type_resolver.KediType.resolve",
        resolve_to_value,
    )
    assert resolver.resolve_output_types([("value", "int")]) == {"value": str}


# ==================== OptimizationResultWriter Tests ====================


def test_result_writer_create_files():
    """Test writing optimized prompts and scores."""
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "test.kedi"
        source_path.write_text("# Test file")

        writer = OptimizationResultWriter(source_path)

        # Write optimized prompts
        optimized_prompts = {
            "procedure1": {
                "span1": "Optimized prompt 1",
                "span2": "Optimized prompt 2",
            }
        }
        optimized_path = writer.write_optimized_prompts(optimized_prompts)

        assert optimized_path.exists()
        content = optimized_path.read_text()
        assert "Optimized prompt 1" in content

        # Write scores
        train_scores = {"procedure1": 0.95}
        writer.write_training_scores(train_scores)

        scores_path = source_path.with_suffix(source_path.suffix + ".optimized_scores.json")
        assert scores_path.exists()


def test_result_writer_merges_scores_and_recovers_from_invalid_json():
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "test.kedi"
        source_path.write_text("# Test")
        scores_path = source_path.with_suffix(source_path.suffix + ".optimized_scores.json")
        scores_path.write_text("{bad json", encoding="utf-8")

        writer = OptimizationResultWriter(source_path)
        writer.write_training_scores({"fresh": 0.5})

        assert json.loads(scores_path.read_text(encoding="utf-8")) == {"fresh": 0.5}

        writer.write_training_scores({"other": 0.75})

        assert json.loads(scores_path.read_text(encoding="utf-8")) == {
            "fresh": 0.5,
            "other": 0.75,
        }


def test_result_writer_format_display():
    """Test formatting prompts for display."""
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "test.kedi"
        source_path.write_text("# Test")

        writer = OptimizationResultWriter(source_path)

        optimized_prompts = {"proc1": {"span1": "Prompt 1\nLine 2"}}

        formatted = writer.format_prompts_for_display(
            optimized_prompts,
            source_path.with_suffix(source_path.suffix + ".optimized.json"),
        )

        assert "proc1" in formatted
        assert "Prompt 1" in formatted


def test_result_writer_delete_existing():
    """Test deleting existing optimized files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "test.kedi"
        source_path.write_text("# Test")

        writer = OptimizationResultWriter(source_path)

        # Create existing files with new JSON format
        opt_path = source_path.with_suffix(source_path.suffix + ".optimized.json")
        scores_path = source_path.with_suffix(source_path.suffix + ".optimized_scores.json")
        opt_path.write_text("{}")
        scores_path.write_text("{}")

        assert opt_path.exists()
        assert scores_path.exists()

        writer.delete_existing_optimized_files()

        assert not opt_path.exists()
        assert not scores_path.exists()

        writer.delete_existing_optimized_files()


def test_program_loader_preserves_output_fields_with_optimized_prefix():
    """Loading optimized prompts must not drop later template lines.

    Multi-line optimize spans often put output placeholders on later lines.
    Those placeholders must survive prompt injection so Kedi can validate each typed output.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "test.kedi"
        source_path.write_text(
            """
@solve(x: str) -> int:
  > optimize: solver:
    >> Input: <x>
    Reasoning: [reasoning: str]
    Answer: [answer: int]
  = `answer`
""".strip()
        )

        optimized_path = source_path.with_suffix(source_path.suffix + ".optimized.json")
        optimized_path.write_text(
            """
{
  "solve": {
    "solver": "Use careful reasoning before answering."
  }
}
""".strip()
        )

        program = load_program_with_optimized_prompts(source_path)
        proc = next(p for p in program.procedures if p.name == "solve")
        span = proc.optimize_spans[0]

        assert len(span.template_lines) == 3
        assert (
            span.template_lines[0].optimized_prompt_prefix
            == "Use careful reasoning before answering."
        )

        outputs = extract_output_fields(span)
        assert outputs == [("reasoning", "str"), ("answer", "int")]


def test_program_loader_normalizes_polluted_optimized_prompt():
    """Historical full-instruction saves should be normalized back to prefix form."""
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "test.kedi"
        source_path.write_text(
            """
@solve(x: str) -> int:
  > optimize: solver:
    >> Input: <x>
    Reasoning: [reasoning: str]
    Answer: [answer: int]
  = `answer`
""".strip()
        )

        base = "Input: <x>\nReasoning: [reasoning: str]\nAnswer: [answer: int]"
        polluted = "Use exact IDs only.\n" + base + "\n" + base

        optimized_path = source_path.with_suffix(source_path.suffix + ".optimized.json")
        optimized_path.write_text(
            json.dumps({"solve": {"solver": polluted}}),
            encoding="utf-8",
        )

        program = load_program_with_optimized_prompts(source_path)
        proc = next(p for p in program.procedures if p.name == "solve")
        span = proc.optimize_spans[0]

        assert span.template_lines[0].optimized_prompt_prefix == "Use exact IDs only."


def test_program_loader_debug_output_shows_before_and_after_injection() -> None:
    from kedi.reporter import BufferReporter

    reporter = BufferReporter()
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "test.kedi"
        source_path.write_text(
            """
@solve(x: str) -> int:
  > optimize: solver:
    >> Input: <x>
    Answer: [answer: int]
  = `answer`
""".strip()
        )
        optimized_path = source_path.with_suffix(source_path.suffix + ".optimized.json")
        optimized_path.write_text(
            json.dumps({"solve": {"solver": "Use a direct numeric answer."}}),
            encoding="utf-8",
        )

        program = load_program_with_optimized_prompts(source_path, debug=True, reporter=reporter)

        output = reporter.getvalue()
        assert "[DEBUG] Checking for optimized prompts: True" in output
        assert "[DEBUG] BEFORE injection - solve::solver:" in output
        assert "[DEBUG] AFTER injection - solve::solver:" in output
        assert program.procedures[0].optimize_spans[0].template_lines[
            0
        ].optimized_prompt_prefix == ("Use a direct numeric answer.")


def test_program_loader_debug_output_without_optimized_prompts() -> None:
    from kedi.reporter import BufferReporter

    reporter = BufferReporter()
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "test.kedi"
        source_path.write_text(
            """
@solve(x: str) -> str:
  = <x>
""".strip()
        )

        load_program_with_optimized_prompts(source_path, debug=True, reporter=reporter)

        output = reporter.getvalue()
        assert "[DEBUG] Checking for optimized prompts: False" in output
        assert "BEFORE injection" not in output
        assert "AFTER injection" not in output


def test_program_loader_debug_output_with_stale_optimized_prompts() -> None:
    from kedi.reporter import BufferReporter

    reporter = BufferReporter()
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "test.kedi"
        source_path.write_text(
            """
@solve(x: str) -> str:
  = <x>
""".strip()
        )
        optimized_path = source_path.with_suffix(source_path.suffix + ".optimized.json")
        optimized_path.write_text(
            json.dumps({"solve": {"old_span": "Use stale prompt."}}),
            encoding="utf-8",
        )

        load_program_with_optimized_prompts(source_path, debug=True, reporter=reporter)

        output = reporter.getvalue()
        assert "[DEBUG] Checking for optimized prompts: True" in output
        assert "[DEBUG] Optimized path:" in output
        assert "BEFORE injection" not in output
        assert "AFTER injection" not in output


def test_prompt_loader_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "sample.kedi"
    source.write_text("@p():\n  = ok\n", encoding="utf-8")
    loader = OptimizedPromptLoader(source)

    assert loader.load_optimized_prompts() == {}
    # Invalid optimized JSON must fail loud, not silently degrade to {}.
    loader.optimized_path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid optimized prompt file"):
        loader.load_optimized_prompts()
    with pytest.raises(ValueError, match="Invalid optimized prompt file"):
        loader.inject_optimized_prompts(Program(procedures=[ProcedureDef("p", [])]))

    loader.optimized_path.write_text('{"other": {"s": "optimized"}}', encoding="utf-8")
    program = Program(procedures=[ProcedureDef("p", [])])
    loader.inject_optimized_prompts(program)

    span = OptimizeSpan("s", [])
    program = Program(procedures=[ProcedureDef("p", [], optimize_spans=[span])])
    loader.optimized_path.write_text(json_text := '{"p": {"other": "optimized"}}', encoding="utf-8")
    assert json_text
    loader.inject_optimized_prompts(program)
    assert span.template_lines == []

    loader.optimized_path.write_text('{"p": {"s": "optimized"}}', encoding="utf-8")
    loader.inject_optimized_prompts(program)
    assert span.template_lines[0].optimized_prompt_prefix == "optimized"

    class FakePath:
        suffix = ".kedi"

        def __init__(self, value: object, parent: Path | None = None) -> None:
            self._parent = parent or Path("/source")

        def resolve(self) -> "FakePath":
            return self

        @property
        def parent(self) -> Path:
            return self._parent

        def with_suffix(self, suffix: str) -> "FakePath":
            assert suffix == ".kedi.optimized.json"
            return FakePath("optimized", Path("/different"))

    monkeypatch.setattr("kedi.optimization.services.prompt_loader.Path", FakePath)
    with pytest.raises(RuntimeError, match="Path resolution"):
        OptimizedPromptLoader(source)


def test_prefix_normalization_strips_repeated_seed_suffix():
    from kedi.optimization.utils import normalize_optimized_prompt_prefix, span_to_instruction
    from tests.optimization_helpers import make_optimize_span

    span = make_optimize_span()
    seed = span_to_instruction(span)
    assert normalize_optimized_prompt_prefix(span, f"Do better.\n{seed}\n{seed}") == "Do better."
    assert normalize_optimized_prompt_prefix(span, seed) == ""
