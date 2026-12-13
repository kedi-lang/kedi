"""Small public contracts: protocol keyword names and the telemetry test extra."""

import tomllib
from pathlib import Path

import pytest

import kedi
from kedi.agent_adapter import A2AAdapter, CodexAdapter

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("adapter", [CodexAdapter, A2AAdapter])
def test_subagent_run_kwargs_accepts_the_protocol_keyword(adapter: type) -> None:
    assert adapter().subagent_run_kwargs(limits=kedi.SubagentUsageLimits()) == {}


def test_otel_test_extra_installs_the_httpx_instrumentation_its_tests_import() -> None:
    manifest = ROOT / "kedi-otel/pyproject.toml"
    if not manifest.exists():
        pytest.skip("telemetry submodule is not checked out")
    extras = tomllib.loads(manifest.read_text())["project"]["optional-dependencies"]
    assert set(extras["httpx"]) <= set(extras["test"])
