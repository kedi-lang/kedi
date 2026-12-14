"""The documentation states the runtime's contracts: adapter members, backends, agent-only features."""

import ast
import re
from pathlib import Path

import pytest
from typing_extensions import get_protocol_members

from kedi.agent_adapter import AgentAdapter
from kedi.agent_adapter.registry import known_adapter_shortnames
from kedi.agent_adapter.request.budget import SupportsHistoryTokenEstimate
from kedi.agent_adapter.subagents import SupportsSubagentExecution

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "kedi-docs/docs"
AGENT_FEATURES = {"artifacts", "mcp_servers", "skills", "hooks"}


def _page(name: str) -> str:
    page = DOCS / name
    if not page.exists():
        pytest.skip("documentation submodule is not checked out")
    return page.read_text()


def _python_blocks(text: str) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", text, re.M | re.S)


def _calls(code: str, *names: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call) and ast.unparse(node.func) in names
    ]


@pytest.mark.parametrize(
    "protocol", [AgentAdapter, SupportsSubagentExecution, SupportsHistoryTokenEstimate]
)
def test_adapter_surface_table_lists_every_protocol_member(protocol: type) -> None:
    table = _page("adapter-development/index.md")
    row = next(line for line in table.splitlines() if line.startswith(f"| `{protocol.__name__}` |"))
    documented = set(re.findall(r"`(\w+)(?:\([^)]*\))?`", row.split("|")[2]))
    assert get_protocol_members(protocol) <= documented


def test_configuration_guide_names_every_backend() -> None:
    text = (ROOT / "docs/KEDI_DSL.md").read_text()
    section = text.split("### Configuration and Context")[1].split("### Incremental Execution")[0]
    assert all(f"`{name}`" in section for name in known_adapter_shortnames())


@pytest.mark.parametrize(
    "page",
    [
        "artifacts-and-sessions",
        "skills",
        "hooks",
        "mcp",
        "query",
        "configuration-and-context",
        "approvals-mcp-and-skills",
    ],
)
def test_agent_feature_examples_select_agent_mode(page: str) -> None:
    checked = 0
    for code in _python_blocks(_page(f"python-api/{page}.md")):
        for call in _calls(code, "kedi.configure", "kedi.query"):
            options = {keyword.arg: keyword.value for keyword in call.keywords}
            values = [options[key] for key in options.keys() & AGENT_FEATURES]
            enabled = any(not isinstance(value, ast.Constant) or value.value for value in values)
            if enabled or "@kedi.on(" in code:
                assert "agent" in options, code
                checked += 1
    assert checked


def test_dsl_mcp_configuration_examples_select_agent_mode() -> None:
    text = (ROOT / "docs/KEDI_DSL.md").read_text()
    calls = [
        call
        for code in _python_blocks(text)
        if "mcp_servers=" in code
        for call in _calls(code, "kedi.configure")
    ]
    assert calls
    assert all(any(keyword.arg == "agent" for keyword in call.keywords) for call in calls)


@pytest.mark.parametrize("policy", [False, {"enabled": False}])
def test_direct_mode_accepts_a_disabled_artifact_policy(policy: object) -> None:
    import kedi
    from tests.test_direct_mode import Model

    model = Model("ok")

    @kedi.query(adapter=model.adapter(), artifacts=policy)
    def ask() -> str:
        """kedi
        [reply] << Hello
        = <reply>
        """

    assert ask() == "ok"
    assert len(model.requests) == 1
    for name in ("artifacts-and-sessions", "query"):
        assert "Direct mode rejects an enabled artifact policy" in " ".join(
            _page(f"python-api/{name}.md").split()
        )


def test_release_guide_reads_the_parser_pin_from_pyproject() -> None:
    guide = (ROOT / "docs/RELEASE_VALIDATION.md").read_text()
    section = guide.split("## Parser Version Blocker")[1].split("\n## ")[0]
    assert "pyproject.toml" in section
    assert "tree-sitter-kedi==" not in section


def test_documented_pytest_commands_use_available_options() -> None:
    examples = ROOT / "examples"
    for page in (
        examples / "README.md",
        examples / "VALIDATION.md",
        examples / "flappy_kedi/README.md",
    ):
        assert "--record-mode" not in page.read_text()
    assert "--record-mode" not in _page("runtime/history.md")
