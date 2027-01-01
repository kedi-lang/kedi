"""A durable run with the kedi-durable package itself, each start in a process of its own.

It runs where the ``durable`` extra is installed, which a CI job of its own does; the command line
alone is covered in ``test_cli_durable.py``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("kedi_durable")

PROGRAM = """```
import os
import time

def file_away(city):
    if city == os.environ.get("CUT"):
        time.sleep(1)  # the lines before are in the journal by then
        os._exit(17)
    with open("filed.txt", "a") as out:
        out.write(city + "\\n")
    return city
```
[filed: list[str]] = `[]`
> loop [city]: `["Ankara", "Izmir", "Oslo"]`:
  `filed.append(file_away(city))`
= `", ".join(filed)`
"""


def test_a_run_that_was_cut_goes_on_where_it_stopped(tmp_path: Path) -> None:
    (tmp_path / "cities.kedi").write_text(PROGRAM)

    def kedi(*arguments: str, cut: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "kedi", *arguments],
            cwd=tmp_path,
            env={**os.environ, "CUT": cut},
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    start = ("cities.kedi", "--durable", "--run-id", "r1")
    first = kedi(*start, cut="Oslo")
    assert (first.returncode, first.stdout) == (17, ""), first.stderr
    second = kedi(*start)
    assert (second.returncode, second.stdout) == (0, "Ankara, Izmir, Oslo\n"), second.stderr
    assert (tmp_path / "filed.txt").read_text() == "Ankara\nIzmir\nOslo\n"
    listed = kedi("durable", "--list")
    assert listed.returncode == 0, listed.stderr
    assert "r1" in listed.stdout and "finished" in listed.stdout
