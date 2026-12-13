from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import dspy
import pytest

from kedi.core import KediRuntime
from kedi.errors import KediExecutionError
from kedi.lang.ast import (
    InputSegment,
    OptimizeSpan,
    OutputSegment,
    ProcedureDef,
    Program,
    TextSegment,
)
from kedi.optimization.config import OptimizerConfig
from kedi.optimization.services import dspy_config as dspy_config_module
from kedi.optimization.services.dspy_config import (
    DSPyConfigurationService,
    JSONAdapter,
)
from kedi.optimization.services.dspy_example_formatter import DSPyExampleFormatter
from kedi.optimization.services.dspy_module_builder import (
    DSPyModuleBuilder,
    _KediRuntimeRef,
)
from kedi.optimization.services.dspy_prompt_extractor import DSPyPromptExtractor
from kedi.optimization.services.dspy_score_calculator import DSPyScoreCalculator
from kedi.optimization.services.prompt_loader import OptimizedPromptLoader
from tests.optimization_helpers import make_optimize_span


def test_dspy_config_two_max_tokens_each_take_effect(monkeypatch: pytest.MonkeyPatch) -> None:
    # 5.9: two configs with different max_tokens each take effect on the
    # configured LM, and the dspy.LM class itself is never patched.
    class FakeLM:
        def __init__(
            self,
            model: str,
            model_type: str = "chat",
            temperature: float = 0.0,
            max_tokens: int = 4000,
            cache: bool = True,
            callbacks: Any = None,
            num_retries: int = 3,
            provider: Any = None,
            finetuning_model: Any = None,
            launch_kwargs: Any = None,
            train_kwargs: Any = None,
            **kwargs: Any,
        ) -> None:
            self.kwargs = {"max_tokens": max_tokens, **kwargs}
            self.model = model

    monkeypatch.setattr(dspy_config_module, "ThinkingStrippingLM", FakeLM)
    monkeypatch.setattr(dspy_config_module.dspy, "configure_cache", lambda **kwargs: None)
    # NB: dspy.settings.context() shadows configure() calls made inside it,
    # so save and restore the LM manually instead.
    previous_lm = dspy_config_module.dspy.settings.lm
    try:
        DSPyConfigurationService(
            OptimizerConfig(optimizer_model="openai/gpt-4o", optimizer_model_max_tokens=1111)
        ).configure_main_lm()
        assert dspy_config_module.dspy.settings.lm.kwargs["max_tokens"] == 1111
        DSPyConfigurationService(
            OptimizerConfig(optimizer_model="openai/gpt-4o", optimizer_model_max_tokens=2222)
        ).configure_main_lm()
        assert dspy_config_module.dspy.settings.lm.kwargs["max_tokens"] == 2222
    finally:
        dspy_config_module.dspy.settings.configure(lm=previous_lm)
    assert not hasattr(dspy.LM, "_kedi_patched")
    assert dspy.LM(model="openai/gpt-4o").kwargs.get("max_tokens") is None


def test_dspy_config_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    config = OptimizerConfig(optimizer_model=None, reflection_model=None)
    service = DSPyConfigurationService(config)

    with pytest.raises(ValueError, match="No model"):
        service.configure_main_lm()
    with pytest.raises(ValueError, match="No model"):
        service.configure_reflection_lm()

    with (
        dspy_config_module.dspy.settings.context(lm=None),
        pytest.raises(RuntimeError, match="not configured"),
    ):
        service.verify_configured()

    class FakeLM:
        def __init__(
            self,
            model: str,
            model_type: str = "chat",
            temperature: float = 0.0,
            max_tokens: int = 4000,
            cache: bool = True,
            callbacks: Any = None,
            num_retries: int = 3,
            provider: Any = None,
            finetuning_model: Any = None,
            launch_kwargs: Any = None,
            train_kwargs: Any = None,
            **kwargs: Any,
        ) -> None:
            self.kwargs = {"max_tokens": max_tokens, **kwargs}
            self.model = model

    monkeypatch.setattr(dspy_config_module, "ThinkingStrippingLM", FakeLM)
    monkeypatch.setattr(dspy_config_module.dspy, "configure_cache", lambda **kwargs: None)
    service = DSPyConfigurationService(
        OptimizerConfig(optimizer_model="openai/gpt-4o", reflection_model="openai/gpt-4o-mini")
    )
    service.configure_main_lm()
    assert (
        dspy_config_module.dspy.settings.lm.kwargs["max_tokens"]
        == service.config.get_optimizer_max_tokens()
    )
    reflection_lm = service.configure_reflection_lm()
    assert isinstance(reflection_lm, FakeLM)
    assert reflection_lm.kwargs["timeout"] == 300

    class QuietSettings:
        lm = SimpleNamespace(model="quiet")

        def configure(self, **_: Any) -> None:
            return None

    monkeypatch.setattr(dspy_config_module.dspy, "settings", QuietSettings())
    DSPyConfigurationService(OptimizerConfig(optimizer_model="openai/gpt-4o")).configure_main_lm()

    class EmptySettings:
        def configure(self, **_: Any) -> None:
            return None

    monkeypatch.setattr(dspy_config_module.dspy, "settings", EmptySettings())
    DSPyConfigurationService(OptimizerConfig(optimizer_model="openai/gpt-4o")).configure_main_lm()


def test_json_adapter_selects_fallback_before_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from dspy.adapters.chat_adapter import ChatAdapter

    adapter = JSONAdapter()
    lm = SimpleNamespace(supported_params=["response_format"], supports_response_schema=False)
    signature = dspy_config_module.dspy.Signature("question -> answer")
    calls: list[dict[str, Any]] = []

    def fail_request(self: Any, lm: Any, lm_kwargs: dict[str, Any], *args: Any) -> Any:
        calls.append(dict(lm_kwargs))
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(ChatAdapter, "__call__", fail_request)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        adapter(lm, {}, signature, [], {"question": "test"})
    assert calls == [{"response_format": {"type": "json_object"}}]


def test_example_formatter_span_slow_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    rt = KediRuntime()
    formatter = DSPyExampleFormatter(rt)
    direct_span = make_optimize_span(
        "direct", [InputSegment(name="x"), OutputSegment(name="answer")]
    )
    examples = formatter.format_examples(
        [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)], ["x"], direct_span, "p"
    )
    assert [example.x for example in examples] == ["1", "3", "5", "7", "9"]

    fallback_span = make_optimize_span("fallback", [InputSegment(name="computed")])
    assert formatter._compute_span_inputs(fallback_span, "missing", {"x": 1}) == {"x": "1"}

    def proc(x: int) -> None:
        current = rt._current_env.get()
        assert current is not None
        current["computed"] = x + 1

    rt._procedures["p"] = proc
    rt._main = cast(Any, SimpleNamespace(__name__="p"))
    assert formatter._compute_span_inputs(fallback_span, "p", {"x": 1}) == {"computed": "2"}

    def broken(_: int) -> None:
        raise RuntimeError("boom")

    rt._procedures["broken"] = broken
    # The failing run is reported, not replaced by the procedure's own arguments (#359).
    with pytest.raises(KediExecutionError, match="to compute the inputs of its span"):
        formatter._compute_span_inputs(fallback_span, "broken", {"x": 1})
    assert formatter.format_examples([("single", "expected")], ["a", "b"])[0].a == "single"

    multi_span = make_optimize_span("multi", [InputSegment(name="a"), InputSegment(name="b")])

    def partial(_: int) -> None:
        current = rt._current_env.get()
        assert current is not None
        current["a"] = "A"

    rt._procedures["partial"] = partial
    assert formatter._compute_span_inputs(multi_span, "partial", {"x": 1}) == {"a": "A"}

    def none_env(_: int) -> None:
        rt._current_env.set(None)

    rt._procedures["none_env"] = none_env
    assert formatter._compute_span_inputs(fallback_span, "none_env", {"x": 1}) == {"x": "1"}

    original_env = rt._current_env.get()

    def invoke_with_replaced_env(_proc: Any, _args: Any) -> None:
        observer = rt._procedure_env_observer.get()
        assert observer is not None
        observer({"computed": 9})
        rt._current_env.set({"replacement": True})

    monkeypatch.setattr(rt, "_invoke_procedure", invoke_with_replaced_env)
    rt._procedures["replaced_env"] = cast(Any, object())
    assert formatter._compute_span_inputs(fallback_span, "replaced_env", {"x": 1}) == {
        "computed": "9"
    }
    assert rt._current_env.get() is original_env


def test_module_builder_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    rt = KediRuntime()
    ref = _KediRuntimeRef(rt)
    assert ref.__deepcopy__({}) is ref

    builder = DSPyModuleBuilder(rt)
    with pytest.raises(ValueError, match="at least one output"):
        builder.build_module(make_optimize_span("empty", [InputSegment(name="x")]), ["x"], {})

    signature = builder._create_signature(["x"], [("answer", None)], {})
    assert "answer" in signature.model_fields

    # a written-but-unresolvable annotation must raise, not silently
    # downgrade to ``str``.
    monkeypatch.setattr(
        "kedi.lang.compiler.type_system.KediType.resolve",
        lambda self, runtime, env, metadata=False: None,
    )
    with pytest.raises(TypeError, match="Unknown type annotation Missing"):
        builder._resolve_type_annotation("Missing", {})

    def fail_resolve(self: Any, runtime: Any, env: Any, metadata: bool = False) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "kedi.lang.compiler.type_system.KediType.resolve",
        fail_resolve,
    )
    with pytest.raises(RuntimeError, match="boom"):
        builder._resolve_type_annotation("Missing", {})


def test_prompt_extractor_edges() -> None:
    extractor = DSPyPromptExtractor()
    span = make_optimize_span("target", [TextSegment(text="Base")])

    assert (
        extractor._find_predictors(
            cast(
                Any,
                SimpleNamespace(named_predictors=lambda: (_ for _ in ()).throw(RuntimeError())),
            )
        )
        == {}
    )

    predictor = dspy.Predict(cast(Any, dspy).Signature("x -> y").with_instructions("Use this"))

    class AttrModule:
        good = predictor

        @property
        def bad(self) -> object:
            raise RuntimeError("bad attr")

        def __dir__(self) -> list[str]:
            return ["_private", "bad", "good"]

    assert extractor._find_predictors(cast(Any, AttrModule())) == {"good": predictor}
    assert extractor._find_predictors(
        cast(
            Any,
            SimpleNamespace(named_predictors=lambda: [("bad", object()), ("good", predictor)]),
        )
    ) == {"good": predictor}
    assert extractor._find_predictors(
        cast(Any, SimpleNamespace(named_predictors=lambda: {"target": predictor}))
    ) == {"target": predictor}
    assert (
        extractor._find_predictor_for_span({"target": predictor}, cast(Any, object()), span, 0)
        is predictor
    )
    assert (
        extractor._find_predictor_for_span({"other": predictor}, cast(Any, object()), span, 0)
        is predictor
    )
    assert (
        extractor._find_predictor_for_span(
            {}, cast(Any, SimpleNamespace(predictor=predictor)), span, 9
        )
        is predictor
    )
    assert (
        extractor._find_predictor_for_span(
            {},
            cast(Any, SimpleNamespace(student=SimpleNamespace(predictor=predictor))),
            span,
            9,
        )
        is predictor
    )
    assert extractor._find_predictor_for_span({}, cast(Any, object()), span, 9) is None

    assert extractor._extract_prompt_from_predictor(None, span) == ""
    assert extractor._extract_prompt_from_predictor(cast(Any, SimpleNamespace()), span) == ""
    assert (
        extractor._extract_prompt_from_predictor(
            cast(Any, SimpleNamespace(signature=SimpleNamespace(instructions=""))), span
        )
        == ""
    )
    default_sig = SimpleNamespace(instructions="Given the fields")
    assert (
        extractor._extract_prompt_from_predictor(
            cast(Any, SimpleNamespace(signature=default_sig)), span
        )
        == ""
    )
    custom_sig = SimpleNamespace(instructions="Use a concise answer.")
    assert (
        extractor._extract_prompt_from_predictor(
            cast(Any, SimpleNamespace(signature=custom_sig)), span
        )
        == "Use a concise answer."
    )


def test_score_calculator_edges() -> None:
    calculator = DSPyScoreCalculator()

    class Module:
        def __call__(self, **kwargs: Any) -> dspy.Prediction:
            if kwargs.get("x") == "boom":
                raise RuntimeError("boom")
            return dspy.Prediction(result=kwargs.get("x"))

    examples = [
        dspy.Example(x=1).with_inputs("x"),
        dspy.Example(x=2).with_inputs("x"),
        dspy.Example(x="boom").with_inputs("x"),
    ]
    values = iter([math.nan, -1.0])

    def metric(_: Any, __: Any) -> float:
        return next(values)

    assert calculator.calculate_score(cast(Any, Module()), examples, metric, sample_size=3) == 0.0

    class Score:
        score = 2.0

    class NoInputs:
        __slots__ = ()

        def inputs(self) -> dict[str, Any]:
            return {}

    assert (
        calculator.calculate_score(cast(Any, Module()), [cast(Any, NoInputs())], lambda *_: Score())
        == 1.0
    )
    assert calculator._extract_inputs(cast(Any, SimpleNamespace(a=1, _hidden=2))) == {"a": 1}
    assert calculator._extract_inputs(cast(Any, object())) == {}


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


def test_bridge_can_still_run_independently(monkeypatch):
    # The optimizer no longer drives the old services. Exercise their contract
    # directly until the bridge is removed.
    from kedi.lang import compile_program, parse_program
    from kedi.optimization.services.gepa_metric_wrapper import GEPAMetricWrapper

    program = parse_program(
        "@p(x):\n  [tag] = pre-<x>\n  > optimize: s:\n    >> Name <tag> [answer]\n  = <answer>\n"
    )
    from tests.gepa_fakes import RangeAwareAdapter

    runtime = compile_program(program, agent=RangeAwareAdapter())
    span = program.procedures[0].optimize_spans[0]
    formatter = DSPyExampleFormatter(runtime)
    assert formatter._compute_span_inputs(make_optimize_span(), "p", {"x": "x"}) == {}
    assert formatter._compute_span_inputs(span, "p", {"x": "x"}) == {"tag": "pre-x"}
    module = DSPyModuleBuilder(runtime).build_module(span, ["x"], {})
    monkeypatch.setattr(module, "predictor", lambda **kwargs: kwargs)
    assert module.forward(tag="hello") == {"tag": "hello"}
    from kedi.candidates import candidate_scope
    from kedi.groups import group_locator
    from kedi.lang.ast import EvalMetric
    from kedi.optimization.services import MetricFactory

    typed = parse_program(
        "@p(x):\n  > optimize: s:\n    >> Name <x> [answer: int]\n  = `str(answer)`\n"
    )
    rt = compile_program(typed, agent=RangeAwareAdapter())
    metric_def = EvalMetric(
        name="check", code="p(rows) == '42'", is_block=False, dataset_name="rows"
    )
    score = MetricFactory(rt).create_metric(metric_def, typed.procedures[0], "rows")
    with candidate_scope({}, prediction=(group_locator(rt.module_name, "p.s"), {"answer": 42})):
        assert score("foo", None) == (1, None)

    with dspy.context(lm=object()):
        DSPyConfigurationService(OptimizerConfig()).verify_configured()
    wrapper = GEPAMetricWrapper()
    metric = wrapper.wrap_metric(
        lambda x, y: (0.8, None), ["x"], span=span, module_ref=SimpleNamespace()
    )
    example = dspy.Example(x=1)
    assert metric(example, None).score == metric(example, None).score == 0.8

    class Prediction:
        __slots__ = ("__weakref__",)

    pred = Prediction()
    assert metric(example, pred).score == metric(example, pred).score == 0.8
