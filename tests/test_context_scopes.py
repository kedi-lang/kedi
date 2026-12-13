"""context() and session() scopes: nesting, overlapping tasks, reentry and concurrent admission."""

import asyncio
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import pytest

import kedi
from kedi.api.state import _config_var


def test_reusable_context_restores_nesting_and_overlapping_tasks():
    kedi.configure(env={"name": "outer"})
    scope = kedi.context(env={"name": "inner"})

    @kedi.query
    def name():
        """kedi
        = `name`
        """

    with scope:
        with scope:
            assert name() == "inner"
        assert name() == "inner"
    assert name() == "outer"

    async def shared():
        async with scope:
            await asyncio.sleep(0)
            assert name() == "inner"
        assert name() == "outer"

    async def scenario():
        await asyncio.gather(shared(), shared())

    asyncio.run(scenario())


def test_unused_context_cannot_exit_another_scope():
    kedi.configure(model="A")
    unused = kedi.context(model="unused")
    with kedi.context(model="B"):
        unused.__exit__(None, None, None)
        assert _config_var.get().model == "B"
    assert _config_var.get().model == "A"


def test_reentering_active_session_preserves_owner():
    scope = kedi.session()
    with scope as state:
        with pytest.raises(RuntimeError, match="already active"), scope:
            pass
        assert _config_var.get().conversation is state
    assert _config_var.get().conversation is None


def test_session_can_reenter_after_close_during_active_turn():
    scope = kedi.session()
    state = scope.__enter__()
    with state.adapter_turn("test"):
        with pytest.raises(RuntimeError, match="active turn"):
            scope.__exit__(None, None, None)
        assert _config_var.get().conversation is None
    with scope as reopened:
        assert reopened is state
        with reopened.adapter_turn("test"):
            assert _config_var.get().conversation is reopened


def test_session_reserves_entry_before_two_threads_can_activate(monkeypatch):
    from kedi.api import contexts

    scope = kedi.session()
    original = contexts.context
    constructing, proceed, admitted, finish = (threading.Event() for _ in range(4))

    def delayed(**kwargs):
        if not constructing.is_set():
            constructing.set()
            assert proceed.wait(5)
        return original(**kwargs)

    def enter():
        try:
            with scope:
                admitted.set()
                assert finish.wait(5)
        except RuntimeError as exc:
            assert "already active" in str(exc)
            return False
        assert _config_var.get().conversation is None
        return True

    monkeypatch.setattr(contexts, "context", delayed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(enter)
        assert constructing.wait(5)
        second = pool.submit(enter)
        second.add_done_callback(lambda _: admitted.set())
        try:
            assert admitted.wait(5)
            proceed.set()
            done, _ = wait([first, second], timeout=1, return_when=FIRST_COMPLETED)
            assert len(done) == 1 and not next(iter(done)).result()
        finally:
            proceed.set()
            finish.set()
        assert first.result() != second.result()
