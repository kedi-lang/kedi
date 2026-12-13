"""The offline specification and its relative document links travel together."""

import shutil
import subprocess
import sys
from pathlib import Path


def test_skill_sync_checks_linked_dsl_documents(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    script = Path(".agents/skills/kedi/scripts/sync_docs.py")
    skill = (tmp_path / script).parents[1]
    (skill / "scripts").mkdir(parents=True)
    references = skill / "references"
    references.mkdir()
    shutil.copyfile(repo / script, tmp_path / script)
    (tmp_path / "docs").mkdir()
    for name in ("KEDI_DSL.md", "MODEL_REQUEST_RETRIES.md"):
        shutil.copyfile(repo / "docs" / name, tmp_path / "docs" / name)
    pages = tmp_path / "kedi-docs/docs"
    pages.mkdir(parents=True)
    (pages / "index.md").write_text("# Guide\n")

    def sync(*args):
        return subprocess.run(
            [sys.executable, str(tmp_path / script), *args], text=True, capture_output=True
        )

    assert sync().returncode == 0
    linked = references / "MODEL_REQUEST_RETRIES.md"
    assert linked.read_bytes() == (repo / "docs" / linked.name).read_bytes()
    assert sync("--check").returncode == 0
    linked.write_text("stale")
    result = sync("--check")
    assert result.returncode == 1 and linked.name in result.stderr
