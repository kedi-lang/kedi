"""A framework model's async HTTP connections are released with the loop that opened them (#361).

The end-to-end case, a LangChain ``ChatOpenAI`` over HTTP across runs, is in
``test_event_loop_sharing.py``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import kedi.agent_adapter.models as models


class _Connection:
    def __init__(self, *, idle: bool) -> None:
        self.idle = idle
        self.closed = False

    def is_idle(self) -> bool:
        return self.idle

    async def aclose(self) -> None:
        self.closed = True


def test_only_idle_connections_are_closed() -> None:
    idle, busy, mounted = _Connection(idle=True), _Connection(idle=False), _Connection(idle=True)
    client = SimpleNamespace(
        _transport=SimpleNamespace(_pool=SimpleNamespace(connections=[idle, busy])),
        # A mount may disable a route (None) or use a transport without a pool.
        _mounts={"a": SimpleNamespace(_pool=SimpleNamespace(connections=[mounted])), "b": None},
    )
    asyncio.run(models._close_idle_connections(client))
    assert (idle.closed, busy.closed, mounted.closed) == (True, False, True)


def test_clients_are_found_on_the_model_and_its_sdk_clients() -> None:
    own, through_sdk = httpx.AsyncClient(), httpx.AsyncClient()
    model = SimpleNamespace(http_async_client=own, root=SimpleNamespace(_client=through_sdk))
    assert models._async_http_clients(model) == [own, through_sdk]
    # A model named by a string, or one without clients, holds none.
    assert models._async_http_clients("openai:gpt-test") == []
    assert models._async_http_clients(SimpleNamespace(name="x")) == []


def test_outside_a_loop_kedi_shares_the_connections_close_after_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[Any] = []

    async def close(client: Any) -> None:
        closed.append(client)

    monkeypatch.setattr(models, "_close_idle_connections", close)
    client = httpx.AsyncClient()
    asyncio.run(models.release_model_connections(SimpleNamespace(http_async_client=client)))
    assert closed == [client]


def test_the_langchain_adapter_releases_every_model_it_keeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kedi.agent_adapter.adapters.langchain import LangChainAdapter
    from kedi.agent_adapter.adapters.langchain import adapter as langchain_adapter

    released: list[Any] = []

    async def release(model: Any) -> None:
        released.append(model)

    monkeypatch.setattr(langchain_adapter, "release_model_connections", release)
    own, built = SimpleNamespace(name="own"), SimpleNamespace(name="built")
    adapter = LangChainAdapter(own)
    # Models built for a profile's `> model:` or a fallback are kept across runs too.
    adapter._model_overrides[(None, "provider/model")] = built
    asyncio.run(adapter._release_connections())
    assert released == [own, built]
