"""Moved modules stay importable under their old names (#174).

Each old name is an alias for the module itself, not a re-export: imports, patch targets and
pickled references by the old name all reach the same module object.
"""

from __future__ import annotations

import importlib

import pytest

MOVED = [
    ("kedi.package_manifest", "kedi.packages.manifest"),
    ("kedi.package_registry", "kedi.packages.registry"),
    ("kedi.error_rendering", "kedi.errors.rendering"),
    ("kedi.streams", "kedi.realtime.streams"),
    ("kedi.idle", "kedi._interactive.idle"),
    ("kedi.idle_input", "kedi._interactive.input"),
    ("kedi.interactive_session", "kedi._interactive.session"),
    ("kedi.agent_adapter.request_retry", "kedi.agent_adapter.request.retry"),
    ("kedi.agent_adapter.history_processing", "kedi.agent_adapter.history.processing"),
]


@pytest.mark.parametrize(("old", "new"), MOVED, ids=[old for old, _ in MOVED])
def test_an_old_module_name_is_the_moved_module(old: str, new: str) -> None:
    assert importlib.import_module(old) is importlib.import_module(new)
