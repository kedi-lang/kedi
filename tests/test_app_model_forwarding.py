from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kedi import app
from kedi.codegen.runner import CodegenResult
from kedi.lang.ast import (
    EvalDataset,
    EvalMetric,
    EvalSuite,
    OptimizeSpan,
    ProcedureDef,
    ProgramWithValidation,
)
from kedi.lang.parser.diagnostics import KediParseError
from kedi.tests_runner import EvalMetricResult, EvalRunResult
from kedi.tests_runner import TestCaseResult as CaseResult
from kedi.tests_runner import TestRunResult as RunResult


def test_run_evals_cli_forwards_selected_adapter_model(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "prog.kedi"
    src.write_text("= ok\n", encoding="utf-8")

    sentinel = object()
    seen: dict[str, object] = {}

    def fake_codegen(*args, **kwargs):
        return True, None

    def fake_build(adapter: str, model: str | None):
        seen["adapter"] = adapter
        seen["model"] = model
        return sentinel

    def fake_run_evals(src_main: str, *, adapter=None, agent=None, forms=None):
        seen["run_adapter"] = adapter
        return [
            EvalRunResult(
                procedure="solve",
                metrics=[EvalMetricResult(name="score", score=1.0, feedback=None)],
            )
        ]

    monkeypatch.setattr(app, "maybe_run_codegen", fake_codegen)
    monkeypatch.setattr(app, "_build_runtime_adapter", fake_build)
    monkeypatch.setattr(app, "run_evals", fake_run_evals)

    code, out = app.run_evals_cli(
        str(src),
        adapter="pydantic",
        adapter_model="openrouter/google/gemini-3-flash-preview",
    )

    assert code == 0
    assert "Evals:" in out
    assert seen["adapter"] == "pydantic"
    assert seen["model"] == "openrouter/google/gemini-3-flash-preview"
    assert seen["run_adapter"] is sentinel


def test_run_tests_cli_forwards_selected_adapter_model(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "prog.kedi"
    src.write_text("= ok\n", encoding="utf-8")

    class Sentinel:
        def produce_sync(self) -> None:
            seen["invoked"] = True

    sentinel = Sentinel()
    seen: dict[str, object] = {}

    def fake_codegen(*args, **kwargs):
        return True, None

    def fake_build(adapter: str, model: str | None):
        seen["adapter"] = adapter
        seen["model"] = model
        return sentinel

    def fake_run_tests(src_main: str, *, adapter=None, agent=None, forms=None):
        seen["run_adapter"] = adapter
        adapter.produce_sync()
        return [RunResult(procedure="solve", cases=[CaseResult(name="basic", success=True)])]

    monkeypatch.setattr(app, "maybe_run_codegen", fake_codegen)
    monkeypatch.setattr(app, "_build_runtime_adapter", fake_build)
    monkeypatch.setattr(app, "run_tests", fake_run_tests)

    code, out = app.run_tests_cli(
        str(src),
        adapter="langchain",
        model="openrouter/google/gemini-3-flash-preview",
    )

    assert code == 0
    assert "Tests:" in out
    assert seen["adapter"] == "langchain"
    assert seen["model"] == "openrouter/google/gemini-3-flash-preview"
    assert isinstance(seen["run_adapter"], app.LazyAdapter)
    assert seen["invoked"] is True


def test_build_runtime_adapter_paths(monkeypatch: Any) -> None:
    seen: list[tuple[str, str]] = []

    class FakePydanticAdapter:
        def __init__(self, *, model: str, defer_model_check: bool) -> None:
            assert defer_model_check is True
            seen.append(("pydantic", model))

        def produce_sync(self) -> None:
            return None

    class FakeLangChainAdapter:
        def __init__(self, *, model: str) -> None:
            seen.append(("langchain", model))

        def produce_sync(self) -> None:
            return None

    monkeypatch.setattr(app, "PydanticAdapter", FakePydanticAdapter)
    monkeypatch.setattr(app, "LangChainAdapter", FakeLangChainAdapter)

    app._build_runtime_adapter("pydantic", None)
    app._build_runtime_adapter("langchain", None)

    assert seen == [
        ("pydantic", "openai/gpt-6-luna"),
        ("langchain", "openai/gpt-6-luna"),
    ]


def test_run_tests_and_evals_cli_codegen_failure_and_optimize_paths(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    source = tmp_path / "prog.kedi"
    source.write_text("= ok\n", encoding="utf-8")

    monkeypatch.setattr(app, "maybe_run_codegen", lambda *args, **kwargs: (False, None))
    assert app.run_tests_cli(str(source)) == (1, "Code generation failed")
    assert app.run_evals_cli(str(source)) == (1, "Code generation failed")

    monkeypatch.setattr(app, "run_optimization_cli", lambda *args, **kwargs: (7, "bad opt"))
    assert app.run_evals_cli(str(source), optimize=True) == (7, "bad opt")

    monkeypatch.setattr(app, "run_optimization_cli", lambda *args, **kwargs: (0, "ok opt"))
    monkeypatch.setattr(app, "maybe_run_codegen", lambda *args, **kwargs: (False, "bad codegen"))
    assert app.run_evals_cli(str(source), optimize=True) == (1, "bad codegen")


def _optimized_program() -> ProgramWithValidation:
    proc = ProcedureDef(
        name="solve",
        params=["question"],
        optimize_spans=[OptimizeSpan(name="prompt")],
    )
    suite = EvalSuite(
        procedure_name="solve",
        datasets={"train": EvalDataset(name="train", code="[]")},
        metrics=[EvalMetric(name="score", code="return 1.0")],
    )
    return ProgramWithValidation(procedures=[proc], evals=[suite])


def _patch_optimizer_services(
    monkeypatch: Any,
    *,
    program: ProgramWithValidation | None = None,
    train_error: Exception | None = None,
    test_error: Exception | None = None,
    optimizer_error: Exception | None = None,
    optimized: Any = "better prompt",
) -> dict[str, Any]:
    import kedi.optimization as optimization_module
    import kedi.optimization.services as services_module
    from kedi.optimization.config import OptimizerConfig

    state: dict[str, Any] = {"deleted": False, "configured": []}
    program = program or _optimized_program()

    monkeypatch.setattr(
        app,
        "load_kedi_source_bundle",
        lambda source_path: SimpleNamespace(text="source", source_map=None),
    )
    monkeypatch.setattr(app, "parse_program", lambda *args, **kwargs: program)
    monkeypatch.setattr(app, "compile_program", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        app, "PydanticAdapter", lambda *, model, defer_model_check: ("pydantic", model)
    )
    monkeypatch.setattr(
        OptimizerConfig,
        "from_cli_options",
        classmethod(lambda cls, **kwargs: cls(**kwargs)),
    )

    class FakeDataLoader:
        def __init__(self, rt: object) -> None:
            self.rt = rt

        def load_training_data(self, suite: EvalSuite, dataset_name: str) -> list[str]:
            if train_error is not None:
                raise train_error
            return ["train"]

        def load_test_data(self, suite: EvalSuite, dataset_name: str) -> list[str]:
            if test_error is not None:
                raise test_error
            return ["test"]

    class FakeTypeResolver:
        def __init__(self, rt: object) -> None:
            self.rt = rt

        def resolve_param_types(self, proc: ProcedureDef) -> dict[str, type[str]]:
            return {"question": str}

    class FakeMetricFactory:
        def __init__(self, rt: object) -> None:
            self.rt = rt

        def create_metric(
            self,
            metric: EvalMetric,
            proc: ProcedureDef,
            dataset_name: str,
        ) -> object:
            state["metric_dataset"] = dataset_name
            return lambda *args, **kwargs: 1.0

    class FakeResultWriter:
        def __init__(self, source_path: Path) -> None:
            self.source_path = source_path

        def delete_existing_optimized_files(self) -> None:
            state["deleted"] = True

        def write_optimized_prompts(self, optimized_dict: dict[str, object]) -> Path:
            state["optimized_dict"] = optimized_dict
            return self.source_path.with_suffix(".optimized.kedi")

        def write_training_scores(self, train_scores: dict[str, float]) -> None:
            state["train_scores"] = train_scores

        def format_prompts_for_display(
            self,
            optimized_dict: dict[str, object],
            optimized_path: Path,
        ) -> str:
            return f"wrote {optimized_path.name}: {optimized_dict}"

    class FakePromptLoader:
        def __init__(self, source_path: Path) -> None:
            self.source_path = source_path

        def has_optimized_prompts(self) -> bool:
            return True

        def inject_optimized_prompts(self, prog: ProgramWithValidation) -> None:
            state["prompt_loader_injected"] = prog

    class FakeOptimizer:
        def optimize_procedure(self, **kwargs: Any) -> tuple[Any, float]:
            state["optimizer_kwargs"] = kwargs
            if optimizer_error is not None:
                raise optimizer_error
            return optimized, 0.5

    monkeypatch.setattr(services_module, "OptimizationDataLoader", FakeDataLoader)
    monkeypatch.setattr(services_module, "TypeResolver", FakeTypeResolver)
    monkeypatch.setattr(services_module, "MetricFactory", FakeMetricFactory)
    monkeypatch.setattr(services_module, "OptimizationResultWriter", FakeResultWriter)
    monkeypatch.setattr(optimization_module, "get_optimizer", lambda name: FakeOptimizer())

    import kedi.optimization.services.prompt_loader as prompt_loader_module

    monkeypatch.setattr(prompt_loader_module, "OptimizedPromptLoader", FakePromptLoader)
    return state


def test_run_optimization_cli_success_and_service_error_paths(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    source = tmp_path / "prog.kedi"
    source.write_text("= ok\n", encoding="utf-8")

    state = _patch_optimizer_services(monkeypatch)
    code, msg = app.run_optimization_cli(str(source), optimizer="mock")

    assert code == 0
    assert "wrote prog.optimized.kedi" in msg
    assert state["prompt_loader_injected"] is not None
    assert state["metric_dataset"] == "train"
    assert state["optimized_dict"] == {"solve": "better prompt"}
    assert state["train_scores"] == {"solve": 0.5}

    _patch_optimizer_services(monkeypatch, train_error=RuntimeError("bad train"))
    assert app.run_optimization_cli(str(source), optimizer="mock") == (1, "bad train")

    _patch_optimizer_services(monkeypatch, optimizer_error=RuntimeError("bad optimizer"))
    assert app.run_optimization_cli(str(source), optimizer="mock") == (
        1,
        "Optimization error for 'solve': bad optimizer",
    )


def test_run_optimization_cli_validation_adapter_and_fresh_paths(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    import kedi.optimization as optimization_module
    import kedi.optimization.services.dspy_config as dspy_config_module

    source = tmp_path / "prog.kedi"
    source.write_text("= ok\n", encoding="utf-8")

    monkeypatch.setattr(
        app,
        "load_kedi_source_bundle",
        lambda source_path: SimpleNamespace(text="source", source_map=None),
    )
    monkeypatch.setattr(
        app,
        "parse_program",
        lambda *args, **kwargs: ProgramWithValidation(procedures=[], evals=[]),
    )
    assert app.run_optimization_cli(str(source)) == (
        0,
        "No procedures with optimize spans found",
    )

    missing_eval = ProgramWithValidation(
        procedures=[
            ProcedureDef(name="solve", params=[], optimize_spans=[OptimizeSpan(name="prompt")])
        ],
        evals=[],
    )
    monkeypatch.setattr(app, "parse_program", lambda *args, **kwargs: missing_eval)
    assert app.run_optimization_cli(str(source))[1] == "Procedure 'solve' needs @eval: solve suite"

    missing_data = ProgramWithValidation(
        procedures=[
            ProcedureDef(name="solve", params=[], optimize_spans=[OptimizeSpan(name="prompt")])
        ],
        evals=[EvalSuite(procedure_name="solve", datasets={})],
    )
    monkeypatch.setattr(app, "parse_program", lambda *args, **kwargs: missing_data)
    assert "needs training data" in app.run_optimization_cli(str(source))[1]

    no_metrics = _optimized_program()
    no_metrics.evals[0].metrics = []
    _patch_optimizer_services(monkeypatch, program=no_metrics)
    assert app.run_optimization_cli(str(source))[1] == (
        "Procedure 'solve' needs at least one metric in eval suite"
    )

    bad_metric_dataset = _optimized_program()
    bad_metric_dataset.evals[0].metrics[0].dataset_name = "missing"
    _patch_optimizer_services(monkeypatch, program=bad_metric_dataset)
    assert "references dataset 'missing'" in app.run_optimization_cli(str(source))[1]

    monkeypatch.setattr(optimization_module, "get_optimizer", lambda name: None)
    _patch_optimizer_services(monkeypatch)
    monkeypatch.setattr(optimization_module, "get_optimizer", lambda name: None)
    assert app.run_optimization_cli(str(source), optimizer="unknown") == (
        1,
        "Unknown optimizer: unknown",
    )

    class RaisingDSPyConfigurationService:
        def __init__(self, config: object) -> None:
            raise ImportError("missing dspy")

    _patch_optimizer_services(monkeypatch)
    monkeypatch.setattr(
        dspy_config_module, "DSPyConfigurationService", RaisingDSPyConfigurationService
    )
    assert (
        "DSPy is required for GEPA optimizer"
        in app.run_optimization_cli(
            str(source),
            optimizer="gepa",
        )[1]
    )

    state = _patch_optimizer_services(monkeypatch)
    checkpoint = app._gepa_checkpoint_root(source)
    checkpoint.mkdir()
    code, _ = app.run_optimization_cli(str(source), optimizer_fresh=True)
    assert code == 0
    assert state["deleted"] is True
    assert not checkpoint.exists()

    state = _patch_optimizer_services(monkeypatch)
    code, _ = app.run_optimization_cli(str(source), optimizer_fresh=True)
    assert code == 0
    assert state["deleted"] is True

    class FalsePromptLoader:
        def __init__(self, source_path: Path) -> None:
            self.source_path = source_path

        def has_optimized_prompts(self) -> bool:
            return False

        def inject_optimized_prompts(self, prog: ProgramWithValidation) -> None:
            raise AssertionError("should not inject")

    import kedi.optimization.services.prompt_loader as prompt_loader_module

    state = _patch_optimizer_services(monkeypatch)
    monkeypatch.setattr(prompt_loader_module, "OptimizedPromptLoader", FalsePromptLoader)
    code, _ = app.run_optimization_cli(str(source))
    assert code == 0
    assert "prompt_loader_injected" not in state

    metric_dataset = _optimized_program()
    metric_dataset.evals[0].metrics[0].dataset_name = "train"
    _patch_optimizer_services(monkeypatch, program=metric_dataset)
    assert app.run_optimization_cli(str(source))[0] == 0


def test_gepa_reports_missing_dspy_dependency(tmp_path: Path, monkeypatch: Any) -> None:
    source = tmp_path / "prog.kedi"
    source.write_text("= ok\n", encoding="utf-8")

    class MissingDSPyConfigurationService:
        def __init__(self, config: object) -> None:
            raise ImportError("dspy unavailable")

    import kedi.optimization.services.dspy_config as dspy_config_module

    _patch_optimizer_services(monkeypatch)
    monkeypatch.setattr(
        dspy_config_module, "DSPyConfigurationService", MissingDSPyConfigurationService
    )
    assert (
        "DSPy is required for GEPA optimizer"
        in app.run_optimization_cli(str(source), optimizer="gepa")[1]
    )


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
def test_gepa_preserves_optimizer_lm_and_uses_selected_runtime(
    tmp_path: Path, monkeypatch: Any, backend: str
) -> None:
    from pydantic_ai.models.test import TestModel

    import kedi.optimization.services.dspy_config as dspy_config_module
    from kedi.agent_adapter import PydanticAdapter

    source = tmp_path / "prog.kedi"
    source.write_text("= ok\n", encoding="utf-8")
    selected_runtime = PydanticAdapter(TestModel())
    built = []
    configured = []
    compiled = []
    original_compile = app.compile_program

    def build_runtime(adapter, model):
        built.append((adapter, model))
        return selected_runtime

    def compile_runtime(program, *, adapter, **kwargs):
        compiled.append(adapter)
        return original_compile(program, adapter=adapter, **kwargs)

    class FakeDSPyConfigurationService:
        def __init__(self, config):
            self.config = config

        def configure_main_lm(self, model):
            configured.append(model)

    class FakeGEPAOptimizer:
        def __init__(self, *, config, runtime, source_path, reporter=None):
            assert config.optimizer_model == "openai/gpt-6.1-sol"

        def optimize_procedure(self, **kwargs):
            return "gepa prompt", 0.75

    _patch_optimizer_services(monkeypatch)
    monkeypatch.setattr(app, "_build_runtime_adapter", build_runtime)
    monkeypatch.setattr(app, "compile_program", compile_runtime)
    monkeypatch.setattr(
        dspy_config_module, "DSPyConfigurationService", FakeDSPyConfigurationService
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "kedi.optimization.gepa",
        SimpleNamespace(GEPAOptimizer=FakeGEPAOptimizer),
    )
    code, message = app.run_optimization_cli(
        str(source),
        optimizer="gepa",
        adapter=backend,
        adapter_model="openai/gpt-6-luna",
        optimizer_model="openai/gpt-6.1-sol",
    )
    assert code == 0
    assert "gepa prompt" in message
    assert configured == ["openai/gpt-6.1-sol"]
    assert built == [(backend, "openai/gpt-6-luna")]
    assert compiled == [selected_runtime]


def test_run_optimization_cli_missing_dataset_after_truthy_validation(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    source = tmp_path / "prog.kedi"
    source.write_text("= ok\n", encoding="utf-8")

    class TruthyEmptyDatasets(dict[str, EvalDataset]):
        def __bool__(self) -> bool:
            return True

    program = _optimized_program()
    program.evals[0].datasets = TruthyEmptyDatasets()
    _patch_optimizer_services(monkeypatch, program=program)

    assert app.run_optimization_cli(str(source)) == (
        1,
        "Procedure 'solve' needs training data",
    )


def test_maybe_codegen_and_run_program_cli_paths(tmp_path: Path, monkeypatch: Any) -> None:
    source = tmp_path / "prog.kedi"
    source.write_text("= ok\n", encoding="utf-8")

    monkeypatch.setattr(
        app,
        "load_kedi_source_bundle",
        lambda source_path: SimpleNamespace(text="source", source_map=None),
    )
    monkeypatch.setattr(
        app,
        "parse_program",
        lambda *args, **kwargs: ProgramWithValidation(procedures=[], evals=[]),
    )
    assert app.maybe_run_codegen(str(source)) == (True, None)

    needs_codegen = ProgramWithValidation(
        procedures=[ProcedureDef(name="generated", params=[], ai_prompt="build it")],
    )
    monkeypatch.setattr(app, "parse_program", lambda *args, **kwargs: needs_codegen)
    failed = CodegenResult(
        ok=False, failures=("generated: generation failed; the last failure: x",)
    )
    monkeypatch.setattr(app, "run_codegen", lambda *args, **kwargs: failed)
    assert app.maybe_run_codegen(str(source)) == (
        False,
        "Code generation failed to produce passing tests.\n"
        "generated: generation failed; the last failure: x",
    )
    monkeypatch.setattr(app, "run_codegen", lambda *args, **kwargs: CodegenResult(ok=True))
    assert app.maybe_run_codegen(str(source), agent="mock", retries=1, use_cache=False) == (
        True,
        None,
    )

    monkeypatch.setattr(
        app,
        "load_kedi_source_bundle",
        lambda source_path: (_ for _ in ()).throw(RuntimeError("bad load")),
    )
    assert app.maybe_run_codegen(str(source)) == (False, "bad load")
    monkeypatch.setattr(
        app,
        "load_kedi_source_bundle",
        lambda source_path: SimpleNamespace(text="source", source_map=None),
    )
    monkeypatch.setattr(
        app,
        "parse_program",
        lambda *args, **kwargs: (_ for _ in ()).throw(KediParseError([])),
    )
    try:
        app.maybe_run_codegen(str(source))
    except KediParseError:
        pass
    else:
        raise AssertionError("KediParseError should be re-raised")

    import kedi.optimization.services.program_loader as program_loader_module

    class FakeRuntime:
        def __init__(self, outputs: list[Any]) -> None:
            self.outputs = outputs
            self.initial_globals: dict[str, Any] | None = None

        def set_initial_globals(self, values: dict[str, Any]) -> None:
            self.initial_globals = values

        def run_main(self) -> Any:
            value = self.outputs.pop(0)
            if isinstance(value, BaseException):
                raise value
            return value

    # run_program_cli runs the program exactly once with a lazily-built adapter.
    runtimes = [
        FakeRuntime([None]),
        FakeRuntime(["with adapter"]),
    ]
    monkeypatch.setattr(
        program_loader_module,
        "load_program_with_optimized_prompts",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(app, "compile_program", lambda *args, **kwargs: runtimes.pop(0))
    monkeypatch.setattr(app, "_build_runtime_adapter", lambda adapter, model: object())
    monkeypatch.setenv("KEDI_DEBUG_OPTIMIZED", "1")

    assert app.run_program_cli(str(source), adapter="pydantic", model=None) == (0, "")
    assert app.run_program_cli(str(source), adapter="pydantic", model=None) == (
        0,
        "with adapter",
    )

    monkeypatch.setenv("KEDI_DEBUG_OPTIMIZED", "0")
    runtimes = [FakeRuntime([RuntimeError("boom")])]
    try:
        app.run_program_cli(str(source), adapter="pydantic", model=None)
    except RuntimeError as exc:
        assert str(exc) == "boom"
    else:
        raise AssertionError("run_main errors should propagate")


def test_a_program_run_from_the_command_line_keeps_a_large_tool_result_as_an_artifact(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Agent mode has artifacts on by default: a tool result over the default threshold (100 KB)
    reaches the model as a reference, and the artifact tools stand beside the program's own. The
    command line's default profile carried no artifact policy, so a program with no
    ``> artifacts:`` block sent the result whole, and offered no artifact tool."""
    import json

    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter.adapters.pydantic import PydanticAdapter
    from kedi.agent_profile import AgentProfile

    offered: list[list[str]] = []
    returned: list[str] = []

    def model(messages: Any, info: Any) -> ModelResponse:
        results = [p for m in messages for p in m.parts if p.part_kind == "tool-return"]
        if not results:
            offered.append(sorted(tool.name for tool in info.function_tools))
            return ModelResponse(parts=[ToolCallPart("report", {})])
        returned.append(str(results[-1].content))
        if info.output_tools:
            tool = info.output_tools[0]
            key = "response" if "response" in json.dumps(tool.parameters_json_schema) else "value"
            return ModelResponse(parts=[ToolCallPart(tool.name, {key: "read"})])
        return ModelResponse(parts=[TextPart("read")])

    monkeypatch.setattr(
        app, "_build_runtime_adapter", lambda adapter, name: PydanticAdapter(FunctionModel(model))
    )
    source = tmp_path / "long.kedi"
    source.write_text(
        "```\ndef report() -> str:\n    '''A long report.'''\n    return 'x' * 160_000\n```\n"
        "> approval: allow\n> use: report\n[a] << Read the report\n= <a>\n",
        encoding="utf-8",
    )
    assert app.run_program_cli(str(source), adapter="pydantic", model=None, mode="agent") == (
        0,
        "read",
    )
    assert "read_artifact" in offered[0] and "report" in offered[0]
    assert len(returned[0]) < 10_000 and "ref_id" in returned[0]
    # The command line's default is the runtime's own, with its approvals asked on the terminal.
    default = app._cli_default_profile()
    assert default.artifacts == AgentProfile.empty().artifacts and default.approval is not None


def test_run_evals_cli_no_cache_removes_cache_after_run(tmp_path: Path, monkeypatch) -> None:
    # 1.2 (Tekir Q 1.2 decision): with use_cache=False the cache is removed
    # in app.py after the run, in a finally.
    src = tmp_path / "prog.kedi"
    src.write_text("= ok\n", encoding="utf-8")
    cache = src.with_suffix(".cache.kedi")

    def fake_codegen(*args, **kwargs):
        cache.write_text("# >>> kedi-codegen: f\n", encoding="utf-8")
        return True, None

    monkeypatch.setattr(app, "maybe_run_codegen", fake_codegen)
    monkeypatch.setattr(app, "_build_runtime_adapter", lambda adapter, model: object())
    monkeypatch.setattr(app, "run_evals", lambda *args, **kwargs: [])

    code, out = app.run_evals_cli(str(src), use_cache=False)

    assert code == 0
    assert "Evals:" in out
    assert not cache.exists()


def test_run_program_cli_no_cache_removes_cache_after_run(tmp_path: Path) -> None:
    # 1.2 (Tekir Q 1.2 decision): with use_cache=False the cache is removed
    # in app.py after the run, in a finally — even when the run fails.
    src = tmp_path / "prog.kedi"
    src.write_text("= ok\n", encoding="utf-8")
    cache = src.with_suffix(".cache.kedi")
    cache.write_text("@cached():\n  = ok\n", encoding="utf-8")

    code, _out = app.run_program_cli(str(src), adapter="pydantic", model=None, use_cache=False)
    assert code == 0
    assert not cache.exists()


def test_gepa_names_models_litellm_cannot_route_before_any_call(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    source = tmp_path / "prog.kedi"
    source.write_text("= ok\n", encoding="utf-8")
    state = _patch_optimizer_services(monkeypatch)

    code, msg = app.run_optimization_cli(
        str(source),
        optimizer="gepa",
        optimizer_model="codex/gpt-6-luna",
        reflection_model="codex/gpt-6.2-sol",
    )

    assert code == 1
    assert msg.startswith("GEPA cannot use codex/gpt-6-luna, codex/gpt-6.2-sol:")
    assert "optimized_dict" not in state
