"""scripts/check_layers.py: the import layering contracts (#174)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_layers.py"


@pytest.fixture(scope="module")
def layers():
    spec = importlib.util.spec_from_file_location("check_layers", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_layers"] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules["check_layers"]


def write(root: Path, name: str, text: str) -> None:
    path = root / "kedi" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    for parent in path.relative_to(root).parents:
        if parent != Path("."):
            (root / parent / "__init__.py").touch()
    path.write_text(text, encoding="utf-8")


def test_the_repository_keeps_its_layers(layers) -> None:
    assert layers.violations(layers.ROOT) == []


def test_a_lower_layer_importing_a_frontend_is_reported(layers, tmp_path: Path) -> None:
    write(tmp_path, "core/runtime.py", "def run():\n    from kedi.cli import main\n")
    write(tmp_path, "cli.py", "from .core import runtime\n")
    write(tmp_path, "__init__.py", "from .cli import *\n")
    [found] = layers.violations(tmp_path)
    # A function-level import counts; the CLI importing the core and the root re-exporting
    # the CLI do not.
    assert found.endswith("kedi.core.runtime -> kedi.cli (frontends are not imported below them)")


def test_imports_that_never_run_and_allowed_edges_are_not_reported(layers, tmp_path: Path) -> None:
    write(
        tmp_path,
        "core/runtime.py",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from kedi.api import query\n",
    )
    write(tmp_path, "agent_adapter/adapters/a2a.py", "from ...a2a import client\n")
    assert layers.violations(tmp_path) == []


def test_the_parser_importing_an_agent_layer_is_reported(layers, tmp_path: Path) -> None:
    write(tmp_path, "lang/parser/walk.py", "from ...agent_profile import AgentProfile\n")
    write(
        tmp_path,
        "lang/parser/directive_conversion.py",
        "from kedi.artifacts import ArtifactPolicy\n",
    )
    [found] = layers.violations(tmp_path)
    assert (
        "kedi.lang.parser.walk -> kedi.agent_profile (the parser imports no agent layer)" in found
    )
    assert layers.main(tmp_path) == 1
