"""Kedi's sync work runs in its own pool, so a provider's sync offload always finds a host worker."""

import asyncio
import multiprocessing
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import kedi
from kedi.agent_adapter import execution
from kedi.agent_adapter.execution import run_in_worker
from kedi.core import engines


def test_async_queries_leave_host_executor_available_to_sync_models() -> None:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from kedi.agent_adapter import LangChainAdapter

    async def scenario() -> None:
        # One host worker: LangChain offloads its sync _generate there.
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        model = GenericFakeChatModel(messages=iter(["ok", "ok"]))

        @kedi.query(adapter=LangChainAdapter(model))
        async def hello() -> str:
            """kedi
            [reply] << Hello
            = <reply>
            """

        assert await asyncio.wait_for(asyncio.gather(hello(), hello()), 5) == ["ok", "ok"]

    asyncio.run(scenario())


def test_child_pool_reset_replaces_the_inherited_lock_and_cache(monkeypatch) -> None:
    lock = threading.Lock()
    monkeypatch.setattr(engines, "_SHARED_PARALLEL_LOCK", lock)
    monkeypatch.setattr(engines, "_SHARED_PARALLEL_ENGINES", {1: object()})
    with lock:
        engines._reset_after_fork()
        assert not engines._SHARED_PARALLEL_LOCK.locked()
        assert not engines._SHARED_PARALLEL_ENGINES


def _use_template_pool() -> None:
    assert engines.shared_thread_engine(1).schedule([], lambda: 42).result(timeout=3) == 42


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_fork_discards_warmed_template_pool() -> None:
    _use_template_pool()
    process = multiprocessing.get_context("fork").Process(target=_use_template_pool)
    process.start()
    try:
        process.join(timeout=10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def test_a_full_pool_does_not_block_kedi_work_on_another_loop() -> None:
    # A sync helper that runs async Kedi work on its own loop in a fresh thread drops the
    # run's context, so that work is top-level again. It must not queue behind the workers
    # of the loop that waits for it.
    size = 2

    def inner() -> str:
        return "inner"

    def outer(barrier: threading.Barrier) -> str:
        barrier.wait(5)  # every worker of this loop's pool is busy
        helper = ThreadPoolExecutor(max_workers=1)
        try:
            return helper.submit(lambda: asyncio.run(run_in_worker(inner))).result(5)
        finally:
            helper.shutdown(wait=False)  # a regression fails the test instead of hanging it

    async def scenario() -> list[str]:
        loop = asyncio.get_running_loop()
        execution._WORKER_POOLS[loop] = ThreadPoolExecutor(max_workers=size)
        barrier = threading.Barrier(size)
        return await asyncio.wait_for(
            asyncio.gather(*(run_in_worker(outer, barrier) for _ in range(size))), 10
        )

    assert asyncio.run(scenario()) == ["inner", "inner"]


def test_worker_pools_reset_in_a_child(monkeypatch) -> None:
    lock = threading.Lock()
    monkeypatch.setattr(execution, "_WORKER_POOLS_LOCK", lock)
    with lock:
        execution._reset_worker_pools()
        assert not execution._WORKER_POOLS_LOCK.locked()
        assert not execution._WORKER_POOLS
