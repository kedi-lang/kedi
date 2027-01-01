"""``kedi PROGRAM --durable`` and ``kedi durable``: Kedi checks the options and hands over to the
kedi-durable package."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import click
import pytest
from click.testing import CliRunner

from kedi import cli


@pytest.fixture
def program(tmp_path: Path) -> Path:
    path = tmp_path / "report.kedi"
    path.write_text("= <`args.city`>\n")
    return path


@pytest.fixture
def package(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any, dict[str, Any]]]:
    """Stands for kedi-durable, which Kedi's tests do not install: what it was called with."""
    calls: list[tuple[str, Any, dict[str, Any]]] = []

    def run_cli(source: str, **options: Any) -> str:
        calls.append(("run", source, options))
        return str(options["args"].city or "")

    def inspect_cli(arguments: list[str], **options: Any) -> None:
        calls.append(("inspect", arguments, options))
        click.echo("RUN  STATUS")

    fake: Any = ModuleType("kedi_durable.cli")
    fake.run_cli, fake.inspect_cli = run_cli, inspect_cli
    monkeypatch.setitem(sys.modules, "kedi_durable", ModuleType("kedi_durable"))
    monkeypatch.setitem(sys.modules, "kedi_durable.cli", fake)
    return calls


def kedi(*arguments: str) -> Any:
    return CliRunner().invoke(cli.main, list(arguments))


def test_a_durable_run_goes_to_the_package_with_every_setting(
    program: Path, package: list[Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    forms = tmp_path / "forms.json"
    forms.write_text('{"g": {"text": "[a] << Hi"}}')
    typed = [str(program), "--durable", "--run-id", "r1", "--journal", "j.sqlite", "--lenient"]
    typed += ["--go-back", "--interrupted-tools", "ask", "--artifact-expiry", "24h", "--quiet"]
    typed += ["--agent", "langchain", "--adapter-model", "openai/x", "--forms", str(forms)]
    typed += ["--city", "Ankara"]
    monkeypatch.setattr(sys, "argv", ["kedi", *typed])
    result = kedi(*typed)
    assert (result.exit_code, result.stdout) == (0, "Ankara\n")
    [(what, source, options)] = package
    assert (what, source) == ("run", str(program)) and options["typed"] == typed
    assert options.pop("forms")["g"].text == "[a] << Hi" and options.pop("args").city == "Ankara"
    del options["typed"]
    assert options == {
        "run_id": "r1",
        "journal": Path("j.sqlite"),
        "lenient": True,
        "go_back": True,
        "interrupted_tools": "ask",
        "keep_artifacts": False,
        "artifact_expiry": "24h",
        "quiet": True,
        "adapter": "langchain",
        "mode": "agent",
        "model": "openai/x",
    }


def test_a_durable_run_with_no_result_prints_nothing(program: Path, package: list[Any]) -> None:
    result = kedi(str(program), "--durable")
    assert (result.exit_code, result.output) == (0, "") and package[0][2]["run_id"] is None


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--test"], "cannot be combined with --test"),
        (["--eval", "--no-cache"], "cannot be combined with --eval, --no-cache"),
        (["--optimize"], "cannot be combined with --optimize"),
        (["--parse"], "cannot be combined with --parse"),
        (["-c", "= hi"], "cannot be combined with -c/--command"),
    ],
)
def test_what_a_durable_run_could_not_record_is_refused(
    program: Path, package: list[Any], arguments: list[str], message: str
) -> None:
    result = kedi(str(program), "--durable", *arguments)
    assert result.exit_code == 2 and message in result.output and package == []


@pytest.mark.parametrize("source", ["notebook", "a2a", "missing.kedi"])
def test_a_durable_run_needs_a_program_file(package: list[Any], source: str) -> None:
    result = kedi(source, "--durable")
    assert result.exit_code == 2 and "--durable runs a program file" in result.output
    assert "--idle" in kedi("--idle", "--durable").output and package == []


def test_a_setting_of_a_durable_run_needs_one(program: Path, package: list[Any]) -> None:
    """An option of Kedi's that a program would have read as its own argument says so. After
    ``--``, it is the program's."""
    result = kedi(str(program), "--run-id", "r1", "--keep-artifacts")
    assert (
        result.exit_code == 2 and "--run-id, --keep-artifacts: only with --durable" in result.output
    )
    assert kedi(str(program), "--city", "x", "--", "--journal", "mine").output == "x\n"
    assert package == []


def test_the_journal_is_looked_at_with_kedi_durable(package: list[Any]) -> None:
    result = kedi("durable", "--show", "r1", "--journal", "j.sqlite")
    assert (result.exit_code, result.output) == (0, "RUN  STATUS\n")
    assert kedi("durable", "--help").exit_code == 0
    assert package == [
        ("inspect", ["--show", "r1"], {"journal": Path("j.sqlite")}),
        ("inspect", ["--help"], {"journal": None}),
    ]
    refused = kedi("durable", "--list", "--lenient")
    assert refused.exit_code == 2 and "--lenient: only with --durable" in refused.output


def test_without_the_package_kedi_says_how_to_install_it(
    program: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "kedi_durable", None)
    result = kedi(str(program), "--durable")
    assert result.exit_code == 1 and result.output.startswith("Error: Durable runs need")
    assert "pip install 'kedi[durable]'" in result.output
    # One that is there and does not import is another error.
    monkeypatch.delitem(sys.modules, "kedi_durable")
    broken = tmp_path / "site" / "kedi_durable"
    broken.mkdir(parents=True)
    (broken / "__init__.py").touch()
    (broken / "cli.py").write_text("import not_there\n")
    monkeypatch.syspath_prepend(str(broken.parent))
    result = kedi(str(program), "--durable")
    assert result.exit_code == 1 and "No module named 'not_there'" in result.output
