from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

import click
from click.core import ParameterSource

from kedi._interactive import SessionPersistenceError
from kedi._interactive.idle import run_idle
from kedi.agent_adapter.registry import adapter_factory
from kedi.agent_profile import CallMode
from kedi.app import (
    maybe_run_codegen,
    run_evals_cli,
    run_optimization_cli,
    run_program_cli,
    run_source_cli,
    run_tests_cli,
)
from kedi.errors import KediExecutionError
from kedi.errors.rendering import render_execution_error, render_parse_error
from kedi.forms import FormError, load_forms
from kedi.lang import parse_program
from kedi.lang.parser.diagnostics import KediParseError
from kedi.packages.audit import PackageAuditResult, audit_installed_packages
from kedi.packages.registry import add_package, install_package, remove_package
from kedi.packages.registry_api import RegistryAPIError
from kedi.packages.skills import install_skill_path, install_skill_repo
from kedi.settings import ADAPTER_CHOICES
from kedi.source_loading import load_kedi_source_bundle
from kedi.utils import parse_args

context_settings = {
    "ignore_unknown_options": True,
    "allow_extra_args": True,
    # The default eager help option runs before the source positional argument
    # is available, so `kedi install --help` cannot show package-command help.
    "help_option_names": [],
}
_PACKAGE_COMMANDS = frozenset({"install", "add", "audit", "remove"})


def _package_command_help(command: str) -> str:
    if command == "install":
        return (
            "Usage: kedi install [PACKAGE.KEDI]\n\n"
            "Install package.kedi from the current directory or the supplied manifest path."
        )
    if command == "add":
        return (
            "Usage: kedi add <PACKAGE-NAME | git+https://github.com/OWNER/REPOSITORY.git>\n\n"
            "Install a package from the Kedi registry or an explicit GitHub source."
        )
    if command == "remove":
        return (
            "Usage: kedi remove PACKAGE-NAME [--dry-run] [--with-python-dependencies]\n\n"
            "Remove an installed package and everything its install record lists. The Python\n"
            "distributions it added to Kedi's interpreter stay unless --with-python-dependencies\n"
            "is given; even then, those another package or distribution needs stay.\n"
            "--dry-run prints what would be removed."
        )
    return (
        "Usage: kedi audit\n\n"
        "Check installed package receipts for yanked or revoked registry commits."
    )


def _run_package_command(command: str, arguments: list[str]) -> int:
    if command == "remove":
        return _run_remove_command(arguments)
    if any(argument.startswith("-") for argument in arguments):
        raise click.UsageError(f"Unexpected option for 'kedi {command}'.")

    if command == "audit":
        if arguments:
            raise click.UsageError("'kedi audit' does not accept arguments.")
        return _run_package_audit()
    if command == "install":
        if len(arguments) > 1:
            raise click.UsageError("'kedi install' accepts at most one manifest path.")
        try:
            installed = install_package(Path(arguments[0]) if arguments else Path("package.kedi"))
        except (FileNotFoundError, ModuleNotFoundError, RuntimeError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
    else:
        if not arguments:
            raise click.UsageError("Missing argument for 'kedi add'.")
        if len(arguments) > 1:
            raise click.UsageError("'kedi add' accepts exactly one package source.")
        try:
            installed = add_package(arguments[0])
        except (FileNotFoundError, ModuleNotFoundError, RuntimeError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc

    for dependency in installed.dependencies:
        click.echo(f"Installed dependency {dependency.name} at {dependency.root}")
    message = f"Installed {installed.name} at {installed.root}"
    if installed.source_revision is not None:
        message += f" ({installed.source_revision})"
    click.secho(message, fg="green")
    return 0


def _run_remove_command(arguments: list[str]) -> int:
    options = {argument for argument in arguments if argument.startswith("-")}
    unknown = options - {"--dry-run", "--with-python-dependencies"}
    if unknown:
        raise click.UsageError(
            f"Unexpected option for 'kedi remove': {', '.join(sorted(unknown))}."
        )
    names = [argument for argument in arguments if not argument.startswith("-")]
    if len(names) != 1:
        raise click.UsageError("'kedi remove' takes exactly one package name.")
    dry_run = "--dry-run" in options
    try:
        lines = remove_package(
            names[0],
            dry_run=dry_run,
            with_python_dependencies="--with-python-dependencies" in options,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    for line in lines:
        click.echo(line)
    if not dry_run:
        click.secho(f"Removed {names[0]}", fg="green")
    return 0


_PYTHON_USAGE = (
    "Usage: kedi python install REQUIREMENT...\n\n"
    "Install Python packages into the interpreter running Kedi, with its pip, or uv when pip\n"
    "is missing. `kedi python install uv` installs uv, which package environments need.\n"
    "These are your installs: no package records them, so `kedi remove` never removes them."
)


def _run_python_command(arguments: list[str]) -> int:
    if not arguments or arguments[0] != "install" or len(arguments) < 2:
        raise click.UsageError(_PYTHON_USAGE)
    from kedi.packages.dependencies import install_python_requirements

    try:
        install_python_requirements(arguments[1:])
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    click.secho(f"Installed {', '.join(arguments[1:])} into {sys.executable}", fg="green")
    return 0


def _run_package_audit() -> int:
    try:
        report = audit_installed_packages()
    except (RegistryAPIError, OSError, ValueError) as exc:
        click.echo(f"Registry audit could not complete: {exc}", err=True)
        raise click.exceptions.Exit(2) from exc

    visible_statuses = {"yanked", "revoked", "unverified", "unknown", "malformed"}
    for result in report.results:
        if result.status in visible_statuses:
            click.echo(_format_package_audit_result(result))

    for problem in report.dependency_problems:
        click.echo(f"DEPENDENCY {problem}")

    counts = report.counts
    ordered = ("active", "superseded", "yanked", "revoked", "unverified", "unknown", "malformed")
    summary = " ".join(f"{status}={counts[status]}" for status in ordered)
    if report.dependency_problems:
        summary += f" dependency_problems={len(report.dependency_problems)}"
    click.echo(f"Checked {len(report.results)} installed package(s): {summary}")
    if report.exit_code:
        raise click.exceptions.Exit(report.exit_code)
    return 0


def _format_package_audit_result(result: PackageAuditResult) -> str:
    identity = result.package
    if result.version is not None:
        identity += f" {result.version}"
    if result.commit is not None:
        identity += f" {result.commit[:12]}"
    line = f"{result.status.upper()} {identity}"
    if result.source_kind is not None and result.status == "unverified":
        line += f" ({result.source_kind})"
    if result.detail:
        line += f": {result.detail}"
    if result.advisory_url:
        line += f" [{result.advisory_url}]"
    return line


def _run_skills_command(arguments: list[str]) -> int:
    if not arguments or arguments[0] != "add":
        raise click.UsageError("Usage: kedi skills add (--repo OWNER/REPOSITORY | --path PATH)")
    repo: str | None = None
    path: str | None = None
    rest = arguments[1:]
    while rest:
        option = rest.pop(0)
        if option not in {"--repo", "--path"} or not rest:
            raise click.UsageError("Usage: kedi skills add (--repo OWNER/REPOSITORY | --path PATH)")
        value = rest.pop(0)
        if option == "--repo":
            if repo is not None:
                raise click.UsageError("--repo may be provided only once.")
            repo = value
        else:
            if path is not None:
                raise click.UsageError("--path may be provided only once.")
            path = value
    if (repo is None) == (path is None):
        raise click.UsageError("Choose exactly one of --repo or --path.")
    try:
        installed = (
            install_skill_repo(repo) if repo is not None else install_skill_path(Path(path or ""))
        )
    except (FileNotFoundError, ModuleNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    message = f"Installed skill {installed.name} at {installed.root}"
    if installed.source_revision is not None:
        message += f" ({installed.source_revision})"
    click.secho(message, fg="green")
    return 0


def _skills_command_help() -> str:
    return (
        "Usage: kedi skills add (--repo OWNER/REPOSITORY | --path PATH)\n\n"
        "Install one root SKILL.md into ~/.kedi/registry/skills."
    )


_ADAPTER_USAGE = "Usage: kedi adapter check (MODULE:CLASS | --bridge COMMAND) [--json]"


def _check_adapter_command(arguments: list[str]) -> bool:
    """``kedi adapter check``: run the conformance kit on ``CLASS.for_conformance``, or the
    JSON-RPC fixtures on the bridge ``--bridge COMMAND`` starts; passed?"""

    import importlib
    import json

    rest = [argument for argument in arguments if argument != "--json"]
    as_json = len(rest) != len(arguments)
    if len(rest) == 3 and rest[:2] == ["check", "--bridge"]:
        return _check_bridge(rest[2], as_json=as_json)
    if len(rest) != 2 or rest[0] != "check":
        raise click.UsageError(_ADAPTER_USAGE)
    module_name, _, attribute = rest[1].partition(":")
    if not module_name or not attribute:
        raise click.UsageError(f"{_ADAPTER_USAGE}: name the adapter as MODULE:CLASS")
    try:
        adapter = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise click.UsageError(str(exc)) from exc
    factory = getattr(adapter, "for_conformance", None)
    if not callable(factory):
        raise click.UsageError(f"{rest[1]} has no for_conformance(base_url) constructor")
    from kedi.agent_adapter.conformance import check_adapter

    try:
        report = check_adapter(factory)
    except Exception as exc:
        raise click.ClickException(f"{rest[1]}.for_conformance failed: {exc}") from exc
    click.echo(json.dumps(report.as_dict(), indent=2) if as_json else report.render())
    return report.passed


def _check_bridge(command: str, *, as_json: bool) -> bool:
    """The JSON-RPC conformance fixtures, run on the bridge ``command`` starts; passed?"""

    import json
    import shlex

    from kedi.agent_adapter.adapters.jsonrpc import fake_kedi

    try:
        results = fake_kedi.check(shlex.split(command))
    except OSError as exc:
        raise click.ClickException(f"the bridge did not start: {exc}") from exc
    click.echo(
        json.dumps(fake_kedi.as_json(results), indent=2) if as_json else fake_kedi.render(results)
    )
    return not fake_kedi.failed(results)


def _run_notebook_command(arguments: list[str]) -> int:
    try:
        from kedi_notebook.server import serve_cli
    except ImportError as exc:
        raise click.ClickException(
            "Kedi notebook is not installed. Install kedi-notebook, then run 'kedi notebook' again."
        ) from exc
    return serve_cli(arguments)


def _durable_cli() -> Any:
    """What records durable runs, and reads their journal: the ``kedi-durable`` package."""
    try:
        return import_module("kedi_durable.cli")
    except ModuleNotFoundError as exc:
        if exc.name not in {"kedi_durable", "kedi_durable.cli"}:
            raise
        raise click.ClickException(
            "Durable runs need the kedi-durable package: pip install 'kedi[durable]'."
        ) from exc


def _check_durable(
    source: str | None,
    command_source: str | None,
    settings: dict[str, Any],
    *,
    durable: bool,
    other_modes: dict[str, bool],
) -> None:
    """A durable run is one run of a program file: what it would not record, or what a resume
    could not have the same, is refused."""
    if source == "durable" and command_source is None:
        settings = {name: value for name, value in settings.items() if name != "journal"}
    elif durable:
        given = [option for option, value in other_modes.items() if value]
        if command_source is not None:
            given.append("-c/--command")
        if given:
            raise click.UsageError(f"--durable cannot be combined with {', '.join(given)}.")
        if source is None or not Path(source).is_file():
            raise click.UsageError("--durable runs a program file: kedi PROGRAM.kedi --durable")
        return
    needless = [f"--{name.replace('_', '-')}" for name, value in settings.items() if value]
    if needless:
        raise click.UsageError(f"{', '.join(needless)}: only with --durable.")


def _call_selection(ctx: click.Context, adapter: str, agent: str | None) -> tuple[str, CallMode]:
    """``--adapter`` runs model calls in direct mode and takes a framework; ``--agent`` runs them
    in agent mode and takes a framework or a harness (#172). ``KEDI_ADAPTER`` and ``KEDI_AGENT``
    are defaults: a flag given on the command line wins over either."""
    adapter_source = ctx.get_parameter_source("adapter")
    agent_source = ctx.get_parameter_source("agent_name")
    if agent is not None and adapter_source in (
        ParameterSource.COMMANDLINE,
        ParameterSource.ENVIRONMENT,
    ):
        if adapter_source == agent_source:
            names = (
                "--adapter and --agent"
                if adapter_source == ParameterSource.COMMANDLINE
                else "KEDI_ADAPTER and KEDI_AGENT"
            )
            raise click.UsageError(f"{names} are mutually exclusive.")
        if adapter_source == ParameterSource.COMMANDLINE:
            agent = None  # --adapter wins over KEDI_AGENT
    if agent is not None:
        return agent, "agent"
    if adapter_factory(adapter).kind == "agent-harness":
        given = (
            f"KEDI_ADAPTER={adapter}"
            if adapter_source == ParameterSource.ENVIRONMENT
            else f"--adapter {adapter}"
        )
        raise click.UsageError(
            f"{given}: {adapter} is an agent harness, which runs in agent mode. "
            f"Use --agent {adapter}."
        )
    return adapter, "direct"


DIRECT_ADAPTER_CHOICES = tuple(
    name for name in ADAPTER_CHOICES if adapter_factory(name).kind == "agent-framework"
)


@click.command(context_settings=context_settings, help="Run a .kedi program with KediRuntime")
@click.argument("source", required=False)
@click.option("-h", "--help", "show_help", is_flag=True, help="Show this message and exit.")
@click.option(
    "-c",
    "--command",
    "command_source",
    help="Run Kedi source from the command string instead of a file",
)
@click.option(
    "--adapter",
    # Every name passes the choice, so a harness reaches the error that points to --agent; the
    # help lists only the frameworks, the names --adapter accepts.
    type=click.Choice(ADAPTER_CHOICES),
    metavar="[" + "|".join(DIRECT_ADAPTER_CHOICES) + "]",
    envvar="KEDI_ADAPTER",
    default="pydantic",
    help="Framework that makes each model call as one request (direct mode)",
)
@click.option(
    "--agent",
    "agent_name",
    type=click.Choice(ADAPTER_CHOICES),
    envvar="KEDI_AGENT",
    default=None,
    help="Framework or harness that runs each model call as an agent (agent mode)",
)
@click.option(
    "--adapter-model",
    envvar=["KEDI_ADAPTER_MODEL", "MODEL_NAME"],
    default="openai/gpt-6-luna",
    help="Model for template adapter",
)
@click.option(
    "--codegen-agent",
    type=click.Choice(["pydantic_ai", "mock"]),
    envvar="KEDI_CODEGEN_AGENT",
    default="pydantic_ai",
    help="Agent for AI code generation",
)
@click.option(
    "--codegen-model",
    envvar="KEDI_CODEGEN_MODEL",
    default="openai/gpt-6-luna",
    help="Model for codegen agent",
)
@click.option(
    "--codegen-retries",
    type=int,
    envvar="KEDI_CODEGEN_RETRIES",
    default=5,
    help="Number of retry stages for codegen",
)
@click.option("--test", is_flag=True, help="Run tests defined with @test: blocks")
@click.option("--eval", "do_eval", is_flag=True, help="Run evals defined with @eval: blocks")
@click.option(
    "--optimizer",
    type=click.Choice(["mock", "gepa"]),
    envvar="KEDI_OPTIMIZER",
    default="mock",
    help="Optimizer to use for prompt optimization",
)
@click.option(
    "--optimizer-model",
    envvar="KEDI_OPTIMIZER_MODEL",
    default="openai/gpt-6-luna",
    help="Model for optimizer (main model for GEPA)",
)
@click.option(
    "--optimizer-reflection-model",
    envvar="KEDI_OPTIMIZER_REFLECTION_MODEL",
    default="openai/gpt-6.1-sol",
    help="Reflection model for GEPA optimizer",
)
@click.option(
    "--optimizer-max-metric-calls",
    type=int,
    envvar="KEDI_OPTIMIZER_MAX_METRIC_CALLS",
    default=100,
    help="Maximum number of metric evaluations during optimization",
)
@click.option(
    "--optimizer-model-max-tokens",
    type=int,
    envvar="KEDI_OPTIMIZER_MODEL_MAX_TOKENS",
    default=8000,
    help="Max tokens for the main optimizer model",
)
@click.option(
    "--optimizer-reflection-model-max-tokens",
    type=int,
    envvar="KEDI_OPTIMIZER_REFLECTION_MODEL_MAX_TOKENS",
    default=32000,
    help="Max tokens for the reflection model (GEPA)",
)
@click.option(
    "--optimizer-reflection-minibatch-size",
    type=int,
    envvar="KEDI_OPTIMIZER_REFLECTION_MINIBATCH_SIZE",
    default=3,
    help="Number of examples to evaluate before triggering reflection (GEPA)",
)
@click.option(
    "--optimizer-max-validation-examples",
    type=int,
    envvar="KEDI_OPTIMIZER_MAX_VALIDATION_EXAMPLES",
    default=None,
    help="Maximum validation examples for baseline evaluation (default: use entire test set)",
)
@click.option(
    "--optimize",
    is_flag=True,
    help="Run optimizer on procedures with > optimize: blocks before evaluation",
)
@click.option(
    "--optimizer-fresh",
    is_flag=True,
    help="For GEPA: delete .optimized.json, scores, and checkpoint dir so optimization starts from the source template only",
)
@click.option("--no-cache", is_flag=True, help="Disable reading/writing codegen cache")
@click.option(
    "--forms",
    "forms_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Run validated forms in place of group bodies (a JSON file keyed by group name)",
)
@click.option(
    "--idle",
    "idle_mode",
    is_flag=True,
    help="Start an interactive Kedi terminal session",
)
@click.option(
    "--record",
    "record_idle",
    is_flag=True,
    help="Persist an interactive session before exit",
)
@click.option(
    "--load",
    "load_session_path",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Resume an interactive session snapshot",
)
@click.option(
    "--snapshot-format",
    type=click.Choice(["portable", "python"]),
    default=None,
    help="Interactive snapshot format (portable by default; retains loaded Python mode)",
)
@click.option(
    "--trust-snapshot",
    is_flag=True,
    help=(
        "Trust the loaded snapshot: allow executable Python snapshot loading and restore "
        "CodeMode sandbox snapshots; requires --idle --load"
    ),
)
@click.option(
    "--highlight/--no-color",
    "highlight_idle",
    default=True,
    help="Highlight interactive input by default; --no-color disables REPL colors",
)
@click.option(
    "--quiet",
    is_flag=True,
    help="Suppress progress output from codegen and GEPA optimization",
)
@click.option(
    "--durable",
    is_flag=True,
    help="Record the run in a journal, so the same run can continue after it stops",
)
@click.option(
    "--run-id",
    metavar="ID",
    help="Durable run: its name; the name of a recorded run continues it (default: a new name)",
)
@click.option(
    "--journal",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Durable run: the journal file (default: .kedi/durable.sqlite)",
)
@click.option(
    "--interrupted-tools",
    type=click.Choice(["rerun", "ask"]),
    help="Durable run: run a tool the last attempt was cut in again, or ask first (default: rerun)",
)
@click.option(
    "--lenient",
    is_flag=True,
    help="Durable run: go on with an edited program, and ask before a finished step runs again",
)
@click.option(
    "--go-back",
    is_flag=True,
    help="Durable run: finished steps may run again this time, where the run needs that to go on",
)
@click.option(
    "--keep-artifacts",
    is_flag=True,
    help="Durable run: keep every artifact for the whole run, whatever ttl the program sets",
)
@click.option(
    "--artifact-expiry",
    metavar="DURATION",
    help="Durable run: end each artifact this long after it was made (24h, 90m, 2d)",
)
@click.option(
    "-p",
    "--parse",
    "parse_only",
    is_flag=True,
    help="Parse the source without compiling",
)
@click.pass_context
def main(
    ctx: click.Context,
    source: str | None,
    command_source: str | None,
    adapter: str,
    agent_name: str | None,
    adapter_model: str,
    codegen_agent: str,
    codegen_model: str,
    codegen_retries: int,
    test: bool = False,
    do_eval: bool = False,
    optimizer: str = "mock",
    optimizer_model: str = "openai/gpt-6-luna",
    optimizer_reflection_model: str = "openai/gpt-6.1-sol",
    optimizer_max_metric_calls: int = 100,
    optimizer_model_max_tokens: int = 8000,
    optimizer_reflection_model_max_tokens: int = 32000,
    optimizer_reflection_minibatch_size: int = 3,
    optimizer_max_validation_examples: int | None = None,
    optimize: bool = False,
    optimizer_fresh: bool = False,
    no_cache: bool = False,
    forms_path: Path | None = None,
    idle_mode: bool = False,
    record_idle: bool = False,
    load_session_path: Path | None = None,
    snapshot_format: Literal["portable", "python"] | None = None,
    trust_snapshot: bool = False,
    highlight_idle: bool = True,
    quiet: bool = False,
    parse_only: bool = False,
    show_help: bool = False,
    durable: bool = False,
    **durable_settings: Any,
):
    # `kedi --version` alone prints the version. It is not a declared option: after a
    # source, `--version` belongs to the program's `args`.
    if source == "--version" and command_source is None and not ctx.args:
        from kedi import __version__

        click.echo(f"kedi {__version__}")
        return 0
    # Help never depends on the selection the environment makes.
    if show_help:
        if source == "debug" and command_source is None:
            click.echo(
                "Usage: kedi debug --stdio\n\n"
                "Start the optional Kedi Debug Adapter Protocol backend for an editor."
            )
        elif source == "a2a" and command_source is None:
            from kedi.a2a.cli import run_a2a_cli

            model_source = ctx.get_parameter_source("adapter_model")
            explicit_model = adapter_model if model_source is not ParameterSource.DEFAULT else None
            return run_a2a_cli(
                [*ctx.args, "--help"],
                adapter=adapter,
                model=explicit_model,
            )
        elif source == "notebook" and command_source is None:
            click.echo(
                "Usage: kedi notebook [--host HOST] [--port PORT] [--python PATH] "
                "[--cwd PATH] [--no-open]\n\nRun the local Kedi notebook."
            )
        elif source == "skills" and command_source is None:
            click.echo(_skills_command_help())
        elif source == "python" and command_source is None:
            click.echo(_PYTHON_USAGE)
        elif source in _PACKAGE_COMMANDS and command_source is None:
            click.echo(_package_command_help(source))
        elif source == "explain" and command_source is None:
            click.echo(
                "Usage: kedi explain SOURCE\n\nInspect model calls without running the program."
            )
        elif source == "durable" and command_source is None:
            _durable_cli().inspect_cli(["--help"], journal=None)
        elif source == "adapter" and command_source is None:
            click.echo(
                f"{_ADAPTER_USAGE}\n\nCheck that an adapter sends the model what Kedi rendered. With"
                " --bridge, run the JSON-RPC conformance fixtures on the bridge COMMAND starts, in"
                " test mode: no model or key is needed."
            )
        else:
            click.echo(ctx.get_help())
        return 0
    _check_durable(
        source,
        command_source,
        durable_settings,
        durable=durable,
        other_modes={
            "--test": test,
            "--eval": do_eval,
            "--optimize": optimize,
            "--idle": idle_mode,
            "--parse": parse_only,
            "--no-cache": no_cache,
        },
    )
    adapter, mode = _call_selection(ctx, adapter, agent_name)
    if trust_snapshot and (not idle_mode or load_session_path is None):
        raise click.UsageError("--trust-snapshot requires --idle --load.")
    if test and do_eval:
        raise click.UsageError("--test and --eval cannot be combined.")
    if idle_mode:
        if source is not None or command_source is not None:
            raise click.UsageError("--idle does not accept SOURCE or -c/--command.")
        if test or do_eval or optimize or parse_only or forms_path is not None:
            raise click.UsageError("--idle cannot be combined with execution modes.")
        try:
            return run_idle(
                adapter=adapter,
                mode=mode,
                model=adapter_model,
                record=record_idle,
                load_path=load_session_path,
                highlight=highlight_idle,
                snapshot_format=snapshot_format,
                trust_snapshot=trust_snapshot,
            )
        except SessionPersistenceError as exc:
            raise click.ClickException(str(exc)) from exc
    if (
        record_idle
        or load_session_path is not None
        or snapshot_format is not None
        or ctx.get_parameter_source("highlight_idle") is ParameterSource.COMMANDLINE
    ):
        raise click.UsageError(
            "--record, --load, --snapshot-format, --highlight, and --no-color require --idle."
        )
    if source == "debug" and command_source is None:
        if list(ctx.args) != ["--stdio"]:
            raise click.UsageError("Usage: kedi debug --stdio (launch a program from your editor)")
        try:
            from importlib import import_module

            debugger_main = import_module("kedi_debugger.__main__").main
        except ModuleNotFoundError as exc:
            if exc.name not in {"kedi_debugger", "kedi_debugger.__main__"}:
                raise
            raise click.ClickException(
                "The selected Python needs kedi-debugger. For a source checkout, run "
                "'python -m pip install -e /path/to/kedi/debugger' in this environment."
            ) from exc
        return debugger_main(["--stdio"])
    if source == "skills" and command_source is None:
        return _run_skills_command(list(ctx.args))
    if source == "python" and command_source is None:
        return _run_python_command(list(ctx.args))
    if source == "a2a" and command_source is None:
        from kedi.a2a.cli import run_a2a_cli

        model_source = ctx.get_parameter_source("adapter_model")
        explicit_model = adapter_model if model_source is not ParameterSource.DEFAULT else None
        return run_a2a_cli(
            list(ctx.args),
            adapter=adapter,
            model=explicit_model,
        )
    if source == "notebook" and command_source is None:
        return _run_notebook_command(list(ctx.args))
    if source in _PACKAGE_COMMANDS and command_source is None:
        return _run_package_command(source, list(ctx.args))
    if source == "durable" and command_source is None:
        return _durable_cli().inspect_cli(list(ctx.args), journal=durable_settings["journal"])
    if source == "adapter" and command_source is None:
        ctx.exit(0 if _check_adapter_command(list(ctx.args)) else 1)
    if source == "explain" and command_source is None:
        if len(ctx.args) != 1:
            raise click.UsageError("Usage: kedi explain SOURCE")
        from kedi.explain import explain_file, render_explain

        try:
            report = explain_file(ctx.args[0], adapter=adapter, model=adapter_model)
        except (OSError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(render_explain(report))
        if report.diagnostics:
            ctx.exit(1)
        return 0
    if source == "parse":
        if command_source is not None:
            parse_only = True
            source = None
        elif not ctx.args:
            raise click.UsageError("Missing argument 'SOURCE'.")
        else:
            source = ctx.args[0]
            parse_only = True
            ctx.args = ctx.args[1:]
    if command_source is None and source is None:
        raise click.UsageError("Missing argument 'SOURCE'.")
    if command_source is not None and source is not None:
        ctx.args = [source, *ctx.args]
        source = None
    if command_source is None:
        assert source is not None
        try:
            with open(source, "r", encoding="utf-8") as f:
                f.read()
        except (OSError, UnicodeDecodeError) as e:
            click.echo(f"Error reading {source}: {e}", err=True)
            ctx.exit(1)
    elif optimize or test or do_eval:
        raise click.UsageError("-c/--command only supports direct run or --parse.")
    if forms_path is not None and (optimize or parse_only):
        raise click.UsageError("--forms cannot be combined with --optimize or --parse.")
    runtime_args = parse_args(ctx.args)
    try:
        forms = None if forms_path is None else load_forms(forms_path)
        if parse_only:
            if command_source is not None:
                parse_program(command_source, source_path="<command>")
            else:
                assert source is not None
                source_path = Path(source).resolve()
                bundle = load_kedi_source_bundle(source_path)
                parse_program(
                    bundle.text,
                    source_path=str(source_path),
                    source_map=bundle.source_map,
                )
            click.secho("Parsed successfully.", fg="green")
            return 0

        if command_source is not None:
            code, out = run_source_cli(
                command_source,
                adapter=adapter,
                mode=mode,
                model=adapter_model,
                runtime_args=runtime_args,
                forms=forms,
            )
            if out:
                click.echo(out)
            if code != 0:
                ctx.exit(code)
            return code

        # Run optimization if requested (independent of eval flag)
        if optimize:
            assert source is not None
            code, msg = run_optimization_cli(
                source,
                optimizer=optimizer,
                optimizer_model=optimizer_model,
                reflection_model=(optimizer_reflection_model if optimizer == "gepa" else None),
                max_metric_calls=optimizer_max_metric_calls,
                optimizer_model_max_tokens=optimizer_model_max_tokens,
                reflection_model_max_tokens=optimizer_reflection_model_max_tokens,
                reflection_minibatch_size=optimizer_reflection_minibatch_size,
                max_validation_examples=optimizer_max_validation_examples,
                adapter=adapter,
                mode=mode,
                adapter_model=adapter_model,
                optimizer_fresh=optimizer_fresh,
                runtime_args=runtime_args,
                quiet=quiet,
            )
            if msg:
                if code != 0:
                    click.echo(msg, err=True)
                else:
                    click.echo(msg)
            if code != 0:
                ctx.exit(code)
            # Continue after optimization even if --eval is not set

        if test or do_eval:
            # Run validations
            if test:
                try:
                    assert source is not None
                    code, out = run_tests_cli(
                        source,
                        adapter=adapter,
                        mode=mode,
                        model=adapter_model,
                        codegen_agent=codegen_agent,
                        codegen_model=codegen_model,
                        codegen_retries=codegen_retries,
                        quiet=quiet,
                        use_cache=not no_cache,
                        runtime_args=runtime_args,
                        forms=forms,
                    )
                finally:
                    if no_cache and source is not None:
                        Path(source).with_suffix(".cache.kedi").unlink(missing_ok=True)
                click.echo(out)
                if code != 0:
                    ctx.exit(code)
                return code
            else:
                # Optimization is handled above by run_optimization_cli when --optimize is set.
                # Do not pass optimize=True here or GEPA would run twice with default budget/model.
                try:
                    assert source is not None
                    code, out = run_evals_cli(
                        source,
                        adapter=adapter,
                        mode=mode,
                        adapter_model=adapter_model,
                        codegen_model=codegen_model,
                        optimizer=optimizer,
                        optimizer_model=optimizer_model,
                        reflection_model=(
                            optimizer_reflection_model if optimizer == "gepa" else None
                        ),
                        optimize=False,
                        use_cache=not no_cache,
                        runtime_args=runtime_args,
                        quiet=quiet,
                        forms=forms,
                    )
                finally:
                    if no_cache and source is not None:
                        Path(source).with_suffix(".cache.kedi").unlink(missing_ok=True)
                if out:
                    if code != 0:
                        click.echo(out, err=True)
                    else:
                        click.echo(out)
                if code != 0:
                    ctx.exit(code)
                return code

        # Run codegen if needed
        assert source is not None
        ok, err = maybe_run_codegen(
            source,
            agent=codegen_agent,
            model=codegen_model,
            retries=codegen_retries,
            use_cache=not no_cache,
            quiet=quiet,
        )
        if not ok:
            click.echo(err or "Code generation failed.", err=True)
            ctx.exit(1)

        if durable:
            out = _durable_cli().run_cli(
                source,
                typed=sys.argv[1:],
                adapter=adapter,
                mode=mode,
                model=adapter_model,
                args=runtime_args,
                forms=forms,
                quiet=quiet,
                **durable_settings,
            )
            if out:
                click.echo(out)
            return 0

        # Execute program
        try:
            code, out = run_program_cli(
                source,
                adapter=adapter,
                mode=mode,
                model=adapter_model,
                runtime_args=runtime_args,
                forms=forms,
                use_cache=not no_cache,
            )
            if out:
                click.echo(out)
            if code != 0:
                ctx.exit(code)
            return code
        finally:
            # Clean up cache if --no-cache was used
            if no_cache:
                cache_path = Path(source).with_suffix(".cache.kedi")
                cache_path.unlink(missing_ok=True)
    except (click.exceptions.Exit, click.ClickException):
        raise  # click's own: an exit code (ctx.exit()), and an error about the command
    except KediParseError as e:
        click.echo(render_parse_error(e, use_color=sys.stderr.isatty()), err=True, nl=False)
        ctx.exit(1)
    except FormError as e:
        click.echo(f"Error: {e}", err=True)
        ctx.exit(1)
    except KediExecutionError as e:
        click.echo(render_execution_error(e, use_color=sys.stderr.isatty()), err=True, nl=False)
        ctx.exit(1)
    except Exception as e:  # noqa: BLE001 - CLI boundary: rendered as an execution error, exit 1
        click.echo(
            render_execution_error(
                KediExecutionError(message=str(e) or type(e).__name__, original=e),
                use_color=sys.stderr.isatty(),
            ),
            err=True,
            nl=False,
        )
        ctx.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
