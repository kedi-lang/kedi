from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from ..agent_adapter.execution import run_in_worker, run_sync
from ..lang import parse_program
from ..lang.ast import ProcedureDef
from ..reporter import CliReporter, Reporter
from ..source_loading import single_file_source_map
from .interfaces import CodegenConfig
from .manager import CodegenManager
from .mock_agents import MockPassingAgent
from .pydantic_ai_agent import PydanticAIAgent


def _reconstruct_header(proc: ProcedureDef) -> str:
    params_parts: List[str] = []
    for p in proc.params:
        t = None
        if proc.param_type_annotations is not None:
            t = proc.param_type_annotations.get(p)
        part = f"{p}: {t}" if t else p
        if proc.param_defaults is not None and p in proc.param_defaults:
            part += f" = `{proc.param_defaults[p]}`"
        params_parts.append(part)
    header = f"@{proc.name}(" + ", ".join(params_parts) + ")"
    if proc.return_type_annotation:
        header += f" -> {proc.return_type_annotation}"
    header += ":"
    return header


def _select_agent(kind: str, model: str | None):
    k = (kind or "pydantic_ai").lower()
    if k == "mock":
        return MockPassingAgent()
    return PydanticAIAgent(model=model)


@dataclass(frozen=True)
class CodegenResult:
    """Whether every generated procedure passed its tests, and one line per one that did not,
    naming its last failure. True exactly when ``ok`` is."""

    ok: bool
    failures: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.ok


def run_codegen(
    source_path: Path,
    *,
    agent_kind: str = "pydantic_ai",
    model: str | None = None,
    max_retries: int = 5,
    use_cache: bool = True,
    quiet: bool = False,
    reporter: Reporter | None = None,
) -> CodegenResult:
    # Test and implementation generation reuse one adapter and its async clients.
    return run_sync(
        run_in_worker(
            _run_codegen,
            source_path,
            agent_kind=agent_kind,
            model=model,
            max_retries=max_retries,
            use_cache=use_cache,
            quiet=quiet,
            reporter=reporter,
        )
    )


def _run_codegen(
    source_path: Path,
    *,
    agent_kind: str,
    model: str | None,
    max_retries: int,
    use_cache: bool,
    quiet: bool,
    reporter: Reporter | None,
) -> CodegenResult:
    text = Path(source_path).read_text(encoding="utf-8")
    prog = parse_program(
        text,
        source_path=str(Path(source_path).resolve()),
        source_map=single_file_source_map(source_path, text),
    )
    procs: List[ProcedureDef] = prog.procedures
    mgr = CodegenManager(
        _select_agent(agent_kind, model),
        CodegenConfig(max_retries=max_retries),
        use_cache=use_cache,
        reporter=reporter or CliReporter(quiet=quiet),
    )
    success_all = True
    for proc in procs:
        # Check for new auto_spec first, fall back to legacy ai_prompt
        auto_spec = proc.auto_spec
        if auto_spec:
            prompt = auto_spec.prompt
        else:
            prompt = proc.ai_prompt

        if not prompt:
            continue

        # Always process AI-prompted procedures; cache may already exist and be skipped by manager
        header = _reconstruct_header(proc)
        ok = mgr.orchestrate_generation(Path(source_path), header, prompt, spec="")
        success_all = success_all and ok
    return CodegenResult(ok=success_all, failures=tuple(mgr.failures))
