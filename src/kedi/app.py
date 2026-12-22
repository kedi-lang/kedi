from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Tuple

from .agent_adapter.adapters import ACPAdapter, LangChainAdapter, PydanticAdapter
from .agent_adapter.adapters.lazy import LazyAdapter
from .agent_adapter.approvals.cli import CliApprovalHandler
from .agent_adapter.approvals.policy import ApprovalPolicy
from .agent_adapter.meta import AgentAdapter
from .agent_adapter.registry import adapter_capabilities, adapter_factory, build_adapter
from .agent_profile import AgentProfile, CallMode
from .codegen.runner import run_codegen
from .forms import Form
from .lang import compile_program, parse_program
from .lang.compiler import environment as compiler_environment
from .lang.parser.diagnostics import KediParseError
from .source_loading import load_kedi_source_bundle
from .telemetry import capture_enabled
from .telemetry.naming import program_name, qualified_type_name
from .tests_runner import run_evals, run_tests
from .utils import ArgType, AttrDict

_DEFAULT_ADAPTER_MODELS = {
    "pydantic": "openai/gpt-6-luna",
    "langchain": "openai/gpt-6-luna",
}


def _build_runtime_adapter(
    adapter: str,
    model: str | None,
    *,
    acp_command: str | None = None,
) -> AgentAdapter[Any]:
    """Create the adapter instance used for eval/test/program execution."""
    model = model or _DEFAULT_ADAPTER_MODELS.get(adapter)
    if adapter == "pydantic":
        return PydanticAdapter(model=model, defer_model_check=True)
    if adapter == "langchain":
        return LangChainAdapter(model=model)
    if adapter == "acp":
        return ACPAdapter(model=model, command=acp_command)
    return build_adapter(adapter, model)


def _build_lazy_runtime_adapter(adapter: str, model: str | None) -> LazyAdapter:
    """Defer provider imports, credentials, and clients until the first model call."""
    metadata = adapter_factory(adapter)
    return LazyAdapter(
        lambda: _build_runtime_adapter(adapter, model),
        kind=metadata.kind,
        shortname=metadata.shortname,
        model=model or _DEFAULT_ADAPTER_MODELS.get(adapter),
        capabilities=adapter_capabilities(adapter),
    )


CliArgs = AttrDict[str, ArgType]


def _runtime_selection(
    adapter: AgentAdapter[Any], mode: CallMode
) -> tuple[AgentAdapter[Any] | None, AgentAdapter[Any] | None]:
    """The runtime's ``(adapter, agent)``: ``--adapter`` runs direct mode, ``--agent`` agent
    mode (#172)."""
    return (None, adapter) if mode == "agent" else (adapter, None)


def _runtime_globals(runtime_args: CliArgs | None) -> dict[str, Any]:
    return {
        compiler_environment.cli_args_identifier(): (
            runtime_args if runtime_args is not None else AttrDict({}, default=None)
        )
    }


def _cli_default_profile() -> AgentProfile:
    """What a program run from the command line starts from: the runtime's own default profile
    (artifacts on, as for a program run from Python), with approvals asked on the terminal."""
    return AgentProfile.empty().merge(
        AgentProfile(approval=ApprovalPolicy.dynamic(CliApprovalHandler()))
    )


def _remove_codegen_cache(source: str) -> None:
    """Remove the codegen cache file for ``source``.

    Called after a run with ``use_cache=False`` (``--no-cache``): the cache
    is needed during the run — the generated procedures live in it — but
    must not survive the run.
    """
    Path(source).with_suffix(".cache.kedi").unlink(missing_ok=True)


def run_tests_cli(
    source: str,
    *,
    adapter: str = "pydantic",
    mode: CallMode = "direct",
    model: str | None = None,
    codegen_agent: str | None = None,
    codegen_model: str | None = None,
    codegen_retries: int | None = None,
    quiet: bool = False,
    use_cache: bool = True,
    runtime_args: CliArgs | None = None,
    forms: Mapping[str, Form] | None = None,
) -> Tuple[int, str]:
    try:
        ok, err = maybe_run_codegen(
            source,
            agent=codegen_agent,
            model=codegen_model,
            retries=codegen_retries,
            use_cache=use_cache,
            quiet=quiet,
        )
        if not ok:
            return 1, (err or "Code generation failed")
        kwargs: dict[str, Any] = {
            **dict(
                zip(
                    ("adapter", "agent"),
                    _runtime_selection(_build_lazy_runtime_adapter(adapter, model), mode),
                    strict=True,
                )
            ),
            "forms": forms,
        }
        if runtime_args is not None:
            kwargs["runtime_globals"] = _runtime_globals(runtime_args)
        results = run_tests(source, **kwargs)
        failed = sum(1 for s in results for c in s.cases if not c.success)
        lines = ["Tests:"]
        for suite in results:
            for case in suite.cases:
                status = "OK" if case.success else f"FAIL: {case.error}"
                lines.append(f"- {suite.procedure}::{case.name}: {status}")
        return (1 if failed else 0, "\n".join(lines))
    finally:
        if not use_cache:
            _remove_codegen_cache(source)


def _gepa_checkpoint_root(source_path: Path) -> Path:
    """Directory where DSPy GEPA stores ``gepa_state.bin`` (resume)."""
    return source_path.parent / f"{source_path.name}.gepa"


def run_optimization_cli(
    source: str,
    *,
    optimizer: str = "mock",
    optimizer_model: str | None = None,
    reflection_model: str | None = None,
    max_metric_calls: int = 30,
    optimizer_model_max_tokens: int = 2000,
    reflection_model_max_tokens: int = 32000,
    reflection_minibatch_size: int = 3,
    max_validation_examples: int | None = None,
    adapter: str = "pydantic",
    mode: CallMode = "direct",
    adapter_model: str | None = None,
    optimizer_fresh: bool = False,
    runtime_args: CliArgs | None = None,
    quiet: bool = False,
) -> Tuple[int, str]:
    """Run optimization on procedures with optimize spans.

    Returns:
        (exit_code, message) tuple
    """
    from pathlib import Path

    from .optimization import get_optimizer
    from .optimization.config import OptimizerConfig
    from .optimization.services import (
        MetricFactory,
        OptimizationDataLoader,
        OptimizationResultWriter,
        TypeResolver,
    )

    source_path = Path(source).resolve()

    # Parse and validate before creating any optimizer/runtime adapters.
    # Missing eval/data should fail deterministically without requiring API keys.
    loaded = load_kedi_source_bundle(source_path)
    prog = parse_program(
        loaded.text,
        source_path=str(source_path),
        source_map=loaded.source_map,
    )

    # Find procedures with optimize spans
    procs_with_optimize = [p for p in prog.procedures if p.optimize_spans]
    if not procs_with_optimize:
        return 0, "No procedures with optimize spans found"

    # Find eval suites. `parse_program` returns `ProgramWithValidation`
    # when `@eval:` blocks are present, exposing them as `.evals`.
    from .lang.ast import ProgramWithValidation

    evals = prog.evals if isinstance(prog, ProgramWithValidation) else []
    eval_map = {e.procedure_name: e for e in evals}

    # Validate
    for proc in procs_with_optimize:
        if proc.name not in eval_map:
            return 1, f"Procedure '{proc.name}' needs @eval: {proc.name} suite"
        if not eval_map[proc.name].datasets:
            return (
                1,
                f"Procedure '{proc.name}' needs training data (> data:) in eval suite",
            )

    # Create optimizer configuration only after cheap validation passes.
    config = OptimizerConfig.from_cli_options(
        max_metric_calls=max_metric_calls,
        optimizer_model_max_tokens=optimizer_model_max_tokens,
        reflection_model_max_tokens=reflection_model_max_tokens,
        optimizer_model=optimizer_model,
        reflection_model=reflection_model,
        reflection_minibatch_size=reflection_minibatch_size,
        max_validation_examples=max_validation_examples,
    )

    if optimizer == "gepa":
        try:
            from .optimization.services.dspy_config import (
                DSPyConfigurationService,
                unroutable_models,
            )

            main_model = config.optimizer_model or "openai/gpt-6-luna"
            config.optimizer_model = main_model
            if problem := unroutable_models(main_model, config.reflection_model):
                return 1, problem
            DSPyConfigurationService(config).configure_main_lm(main_model)
        except ImportError:
            return (
                1,
                "DSPy is required for GEPA optimizer. Install with: uv add 'kedi[dspy]'",
            )

    adapter_for_runtime = _build_runtime_adapter(adapter, adapter_model or "openai/gpt-6-luna")

    result_writer = OptimizationResultWriter(source_path)

    if optimizer_fresh:
        result_writer.delete_existing_optimized_files()
        gepa_root = _gepa_checkpoint_root(source_path)
        if gepa_root.exists():
            shutil.rmtree(gepa_root)
    else:
        from .optimization.services.prompt_loader import OptimizedPromptLoader

        prompt_loader = OptimizedPromptLoader(source_path)
        if prompt_loader.has_optimized_prompts():
            prompt_loader.inject_optimized_prompts(prog)

    direct_adapter, agent = _runtime_selection(adapter_for_runtime, mode)
    rt = compile_program(
        prog,
        adapter=direct_adapter,
        agent=agent,
        runtime_globals=_runtime_globals(runtime_args),
    )

    # Initialize services
    data_loader = OptimizationDataLoader(rt)
    type_resolver = TypeResolver(rt)
    metric_factory = MetricFactory(rt)

    # Get optimizer instance
    if optimizer == "gepa":
        from .optimization.gepa import GEPAOptimizer
        from .reporter import CliReporter

        opt = GEPAOptimizer(
            config=config,
            runtime=rt,
            source_path=source_path,
            reporter=CliReporter(quiet=quiet),
        )
    else:
        opt = get_optimizer(optimizer)

    if not opt:
        return 1, f"Unknown optimizer: {optimizer}"

    # Optimize each procedure
    optimized_dict = {}
    train_scores_dict = {}

    for proc in procs_with_optimize:
        eval_suite = eval_map[proc.name]

        # Load training data using service
        dataset_names = list(eval_suite.datasets.keys())
        dataset_name = dataset_names[0] if dataset_names else None
        if not dataset_name:
            return 1, f"Procedure '{proc.name}' needs training data"

        try:
            train_data = data_loader.load_training_data(eval_suite, dataset_name)
        except Exception as e:  # noqa: BLE001 - CLI boundary: reported as the command's error
            return 1, str(e)

        # Load test data using service. load_test_data returns None for an
        # absent dataset and raises RuntimeError only on a real load failure,
        # so let genuine failures surface instead of silently dropping data.
        try:
            test_data_list = data_loader.load_test_data(eval_suite, dataset_name)
        except Exception as e:  # noqa: BLE001 - CLI boundary: reported as the command's error
            return 1, f"Test data load error for '{dataset_name}': {e}"

        # Note: Analytical metrics can have None expected outputs
        # The metric function will compute the expected value internally

        # Resolve types using service
        param_types = type_resolver.resolve_param_types(proc)

        # Get metric from eval suite
        if not eval_suite.metrics:
            return 1, f"Procedure '{proc.name}' needs at least one metric in eval suite"

        metric_def = eval_suite.metrics[0]

        # Validate metric's dataset exists
        if metric_def.dataset_name:
            if metric_def.dataset_name not in eval_suite.datasets:
                return 1, (
                    f"Metric '{metric_def.name}' references dataset '{metric_def.dataset_name}' "
                    f"which is not defined in @eval: {proc.name}. "
                    f"Available datasets: {', '.join(eval_suite.datasets.keys())}"
                )

        # Create metric using service
        # Use metric_def.dataset_name if specified, otherwise fall back to dataset_name
        metric_dataset_name = metric_def.dataset_name or dataset_name
        metric_fn = metric_factory.create_metric(metric_def, proc, metric_dataset_name)

        # Call optimizer
        try:
            optimized, train_score = opt.optimize_procedure(
                proc_name=proc.name,
                proc_params=proc.params,
                param_types=param_types,
                spans=proc.optimize_spans,
                train_data=train_data,
                test_data=test_data_list,
                metric=metric_fn,
            )
            optimized_dict[proc.name] = optimized
            train_scores_dict[proc.name] = train_score
        except Exception as e:  # noqa: BLE001 - CLI boundary: reported as the command's error
            return 1, f"Optimization error for '{proc.name}': {e}"

    # Write results using service
    if optimized_dict:
        optimized_path = result_writer.write_optimized_prompts(optimized_dict)
        result_writer.write_training_scores(train_scores_dict)

        # Display results
        display_text = result_writer.format_prompts_for_display(optimized_dict, optimized_path)
        return 0, display_text

    return 0, ""  # pragma: no cover - successful optimization always records a result.


def run_evals_cli(
    source: str,
    *,
    adapter: str = "pydantic",
    mode: CallMode = "direct",
    adapter_model: str | None = None,
    codegen_model: str | None = None,
    optimizer: str = "mock",
    optimizer_model: str | None = None,
    reflection_model: str | None = None,
    optimize: bool = False,
    use_cache: bool = True,
    runtime_args: CliArgs | None = None,
    quiet: bool = False,
    forms: Mapping[str, Form] | None = None,
) -> Tuple[int, str]:
    """Run eval suites. Set ``optimize=True`` only when not calling ``run_optimization_cli`` first
    (e.g. programmatic API). The CLI runs optimization in ``run_optimization_cli`` and passes
    ``optimize=False`` here so GEPA does not run twice.
    """
    from pathlib import Path

    source_path = Path(source).resolve()

    # Run optimizer FIRST if requested, before codegen
    if optimize:
        code, msg = run_optimization_cli(
            source,
            optimizer=optimizer,
            optimizer_model=optimizer_model,
            reflection_model=reflection_model,
            adapter=adapter,
            mode=mode,
            adapter_model=adapter_model,
            runtime_args=runtime_args,
            quiet=quiet,
        )
        if code != 0:
            return code, msg

    # Run codegen AFTER optimizer (if optimizer ran, DSPy is already configured with optimizer model)
    try:
        ok, err = maybe_run_codegen(source, model=codegen_model, use_cache=use_cache, quiet=quiet)
        if not ok:
            return 1, (err or "Code generation failed")

        kwargs: dict[str, Any] = {
            **dict(
                zip(
                    ("adapter", "agent"),
                    _runtime_selection(_build_runtime_adapter(adapter, adapter_model), mode),
                    strict=True,
                )
            ),
            "forms": forms,
        }
        if runtime_args is not None:
            kwargs["runtime_globals"] = _runtime_globals(runtime_args)
        results = run_evals(str(source_path), **kwargs)

        lines = ["Evals:"]
        for suite in results:
            # Display metrics (evaluated only on test data)
            for metric in suite.metrics:
                fb = "" if metric.feedback is None else f" | {metric.feedback}"
                lines.append(f"- {suite.procedure}::{metric.name}: {metric.score:.4f}{fb}")
        return (0, "\n".join(lines))
    finally:
        if not use_cache:
            _remove_codegen_cache(source)


def maybe_run_codegen(
    source_path: str,
    *,
    agent: str | None = None,
    model: str | None = None,
    retries: int | None = None,
    use_cache: bool = True,
    quiet: bool = False,
) -> Tuple[bool, str | None]:
    try:
        root = Path(source_path).resolve()
        loaded = load_kedi_source_bundle(root)
        prog = parse_program(
            loaded.text,
            source_path=str(root),
            source_map=loaded.source_map,
        )
        # Check for auto_spec (new) or ai_prompt (legacy)
        needs = any(p.auto_spec or p.ai_prompt for p in prog.procedures)
        if not needs:
            return True, None

        # Use provided values or fall back to defaults (already handled in CLI)
        agent_kind = agent or "pydantic_ai"
        max_retries = 5 if retries is None else retries

        result = run_codegen(
            Path(source_path),
            agent_kind=agent_kind,
            model=model,
            max_retries=max_retries,
            use_cache=use_cache,
            quiet=quiet,
        )
        if not result.ok:
            # The reasons travel in the message, so `--quiet` keeps them.
            return False, "\n".join(
                ("Code generation failed to produce passing tests.", *result.failures)
            )
        return True, None
    except Exception as e:
        if isinstance(e, KediParseError):
            raise
        return False, str(e)


def run_program_cli(
    source: str,
    *,
    adapter: str,
    model: str | None,
    mode: CallMode = "direct",
    runtime_args: CliArgs | None = None,
    forms: Mapping[str, Form] | None = None,
    use_cache: bool = True,
) -> Tuple[int, str]:
    from pathlib import Path

    from .optimization.services.program_loader import (
        load_program_with_optimized_prompts,
    )

    DEBUG = os.getenv("KEDI_DEBUG_OPTIMIZED", "0") == "1"

    source_path = Path(source).resolve()
    display_name = program_name(str(source_path))
    attributes: dict[str, str] = {
        "kedi.program.name": display_name,
        "kedi.program.source_type": "file",
        "kedi.runtime.entrypoint": "main",
        "kedi.adapter.name": adapter,
    }
    if capture_enabled("source_path"):
        attributes["code.file.path"] = str(source_path)

    from .telemetry import runtime_span

    with runtime_span(
        f"kedi run {display_name}",
        "run_program",
        attributes=attributes,
        metric_attributes={"entrypoint": "main", "source_type": "file"},
    ) as active:
        try:
            # Load program with optimized prompts injected.
            program = load_program_with_optimized_prompts(source_path, debug=DEBUG)

            # Offline programs never construct the lazy adapter or require an API key.
            direct_adapter, agent = _runtime_selection(
                _build_lazy_runtime_adapter(adapter, model), mode
            )
            rt = compile_program(
                program,
                adapter=direct_adapter,
                agent=agent,
                runtime_globals=_runtime_globals(runtime_args),
                default_agent_profile=_cli_default_profile(),
                forms=forms,
            )
            out = rt.run_main()
        except BaseException as exc:
            active.set_attribute("error.type", type(exc).__name__)
            raise
        finally:
            if not use_cache:
                _remove_codegen_cache(source)
        active.set_attribute("kedi.result.type", qualified_type_name(out))
        return 0, ("" if out is None else str(out))


def run_source_cli(
    source_text: str,
    *,
    adapter: str,
    model: str | None,
    mode: CallMode = "direct",
    runtime_args: CliArgs | None = None,
    source_path: str = "<command>",
    forms: Mapping[str, Form] | None = None,
) -> Tuple[int, str]:
    display_name = program_name(source_path, fallback="<command>")
    attributes: dict[str, str] = {
        "kedi.program.name": display_name,
        "kedi.program.source_type": "command",
        "kedi.runtime.entrypoint": "main",
        "kedi.adapter.name": adapter,
    }
    if capture_enabled("source_path"):
        attributes["code.file.path"] = source_path

    from .telemetry import runtime_span

    with runtime_span(
        f"kedi run {display_name}",
        "run_program",
        attributes=attributes,
        metric_attributes={"entrypoint": "main", "source_type": "command"},
    ) as active:
        try:
            program = parse_program(source_text, source_path=source_path)
            direct_adapter, agent = _runtime_selection(
                _build_lazy_runtime_adapter(adapter, model), mode
            )
            rt = compile_program(
                program,
                adapter=direct_adapter,
                agent=agent,
                runtime_globals=_runtime_globals(runtime_args),
                default_agent_profile=_cli_default_profile(),
                forms=forms,
            )
            out = rt.run_main()
        except BaseException as exc:
            active.set_attribute("error.type", type(exc).__name__)
            raise
        active.set_attribute("kedi.result.type", qualified_type_name(out))
        return 0, ("" if out is None else str(out))
