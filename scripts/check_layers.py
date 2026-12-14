"""Check Kedi's import layering (#174).

Every import in ``src/kedi`` counts, inside functions too; imports under ``if TYPE_CHECKING:``
do not, since they never run. Two contracts:

- Frontends are entry points: nothing below them imports them.
- The parser reads source and builds the AST: it imports no agent, runtime or compiler layer.
  The edges it still has are listed in ``PARSER_EDGES``; the list may only shrink.

Run ``python scripts/check_layers.py``; it prints each violation and exits 1 if there is one.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"

# Entry points: the command line, the editor, the REPL, the Python API, servers, integrations.
FRONTENDS = (
    "kedi.__main__",
    "kedi.cli",
    "kedi.lsp",
    "kedi.a2a",
    "kedi.api",
    "kedi.explain",
    "kedi._interactive",
    # The REPL's old top-level names, kept as aliases of their modules in kedi._interactive.
    "kedi.idle",
    "kedi.idle_input",
    "kedi.interactive_session",
    "kedi.integrations",
)
# Importers outside the frontends allowed to import one, each with its reason. The package root,
# ``kedi``, re-exports the public surface, frontends included, and is not checked.
FRONTEND_EDGES = {
    # The A2A client adapter speaks the protocol whose helpers live with the A2A server.
    ("kedi.agent_adapter.adapters.a2a", "kedi.a2a"),
}

PARSER = "kedi.lang.parser"
AGENT_LAYERS = (
    "kedi.agent_profile",
    "kedi.agent_adapter",
    "kedi.artifacts",
    "kedi.core",
    "kedi.lang.compiler",
)
# The parser's remaining imports of agent layers, to cut, not to extend.
PARSER_EDGES = {
    # `> artifacts:` values are checked with ArtifactPolicy, whose normalization lives in the
    # artifacts package; moving it below the parser cuts this edge.
    ("kedi.lang.parser.directive_conversion", "kedi.artifacts"),
}


@dataclass(frozen=True)
class Import:
    importer: str
    imported: str
    path: Path
    line: int


def module_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _runtime_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Every node that runs, skipping the bodies of ``if TYPE_CHECKING:``."""

    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.If) and _is_type_checking(child.test):
            for other in child.orelse:
                yield other
                yield from _runtime_nodes(other)
            continue
        yield child
        yield from _runtime_nodes(child)


def imports(path: Path, root: Path) -> Iterator[Import]:
    importer = module_name(path, root)
    package = importer if path.name == "__init__.py" else importer.rpartition(".")[0]
    for node in _runtime_nodes(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield Import(importer, alias.name, path, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                target = ".".join([*base, node.module] if node.module else base)
            else:
                target = node.module or ""
            yield Import(importer, target, path, node.lineno)


def _within(name: str, unit: str) -> bool:
    return name == unit or name.startswith(unit + ".")


def _unit(name: str, units: tuple[str, ...]) -> str | None:
    return next((unit for unit in units if _within(name, unit)), None)


def violations(root: Path) -> list[str]:
    found = []
    for path in sorted((root / "kedi").rglob("*.py")):
        for edge in imports(path, root):
            if not _within(edge.imported, "kedi"):
                continue
            where = f"{edge.path.relative_to(root.parent)}:{edge.line}"
            frontend = _unit(edge.imported, FRONTENDS)
            if (
                frontend is not None
                and edge.importer != "kedi"
                and _unit(edge.importer, FRONTENDS) is None
                and (edge.importer, frontend) not in FRONTEND_EDGES
            ):
                found.append(
                    f"{where}: {edge.importer} -> {edge.imported} (frontends are not imported below them)"
                )
            layer = _unit(edge.imported, AGENT_LAYERS)
            if (
                layer is not None
                and _within(edge.importer, PARSER)
                and (edge.importer, edge.imported) not in PARSER_EDGES
            ):
                found.append(
                    f"{where}: {edge.importer} -> {edge.imported} (the parser imports no agent layer)"
                )
    return found


def main(root: Path = ROOT) -> int:
    found = violations(root)
    for line in found:
        print(line)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
