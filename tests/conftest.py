from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import dotenv
import pytest


def _ensure_src_on_path() -> None:
    project_root = Path(__file__).resolve().parents[1]
    src_path = project_root / "src"
    src_str = str(src_path)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


_ensure_src_on_path()

_find_dotenv = dotenv.find_dotenv
_TEMP_ROOT = Path(tempfile.gettempdir()).resolve()


def _find_test_dotenv(*args: Any, **kwargs: Any) -> str:
    """Kedi loads the ``.env`` above the working directory; in tests that is the developer's,
    whose real API keys and ``KEDI_ADAPTER_MODEL`` turn mocked calls into paid ones. Only a
    ``.env`` a test wrote under the temporary directory is found."""
    path = _find_dotenv(*args, **kwargs)
    return path if path and Path(path).resolve().is_relative_to(_TEMP_ROOT) else ""


dotenv.find_dotenv = _find_test_dotenv


# A git hook exports these for the outer repository. Test repositories created below it
# would otherwise inherit them and rewrite the outer index.
_OUTER_GIT_ENVIRONMENT = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_WORK_TREE",
)


@pytest.fixture(autouse=True)
def _isolate_from_outer_git_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _OUTER_GIT_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _reset_kedi_configuration() -> Iterator[None]:
    """``kedi.configure`` is process-wide, and its model becomes every later call's default:
    a test that configures must not configure the next."""
    yield
    from kedi.api import reset_config

    reset_config()


@pytest.fixture(autouse=True)
def _no_background_artifact_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep artifact inventories out of the process-wide cleanup thread.

    Tests drive expiry with fake clocks and call ``cleanup_expired`` themselves. The real
    thread would read the same fake clock and delete expired artifacts on its own schedule,
    so under load it raced the test's own cleanup. The thread itself is tested with
    ``ArtifactCleanupService`` instances of its own.
    """
    from kedi.artifacts.cleanup import cleanup_service

    monkeypatch.setattr(cleanup_service, "register", lambda target: None)


@pytest.fixture(autouse=True)
def _isolated_idle_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CLI tests from loading or rewriting the user's readline history."""
    monkeypatch.setenv("KEDI_HISTORY", str(tmp_path / "idle-history"))


@pytest.fixture(autouse=True)
def _placeholder_llm_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Providers validate credentials when an adapter/client is constructed, before
    any HTTP. Tests drive the actual calls with mocks, so supply
    placeholder keys when none are set. Real keys are left untouched.
    """
    for var in ("OPENAI_API_KEY", "GROQ_API_KEY"):
        if not os.environ.get(var):
            monkeypatch.setenv(var, "test-placeholder")
