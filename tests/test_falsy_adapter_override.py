"""An adapter that is falsy (a collection-like adapter that is empty) is still the one selected."""

import pytest
from pydantic_ai.models.test import TestModel

import kedi
from kedi.a2a.runtime import prepare_a2a_program
from kedi.agent_adapter import PydanticAdapter
from kedi.core.runtime import KediRuntime
from tests.test_python_api import ApiAdapter


class EmptyApiAdapter(ApiAdapter):
    def __len__(self) -> int:
        return 0


class EmptyPydanticAdapter(PydanticAdapter):
    def __len__(self) -> int:
        return 0


def test_a_falsy_adapter_overrides_the_configured_one_in_a_query() -> None:
    outer, inner = ApiAdapter(), EmptyApiAdapter()
    kedi.configure(agent=outer)

    @kedi.query(agent=inner)
    def query() -> str:
        """kedi
        >> Give [answer].
        = <answer>
        """

    assert query() == "ok"
    assert inner.templates and not outer.templates


def test_a_falsy_adapter_is_the_one_bound_to_an_agent_surface() -> None:
    default, chosen = PydanticAdapter(TestModel()), EmptyPydanticAdapter(TestModel())
    surface = KediRuntime(adapter=default).bind_agent(adapter=chosen)
    try:
        assert surface.agent is chosen
    finally:
        surface.close()


@pytest.mark.asyncio
async def test_a_falsy_adapter_is_the_one_an_a2a_program_serves(tmp_path) -> None:
    source = tmp_path / "agent.kedi"
    source.write_text("> profile: worker:\n  > approval: allow\n> export:\n  worker\n")
    adapter = EmptyPydanticAdapter(TestModel())
    served = prepare_a2a_program(source, entry="worker", model="test:model", adapter=adapter)
    try:
        assert served.adapter is adapter
    finally:
        await served.aclose()
