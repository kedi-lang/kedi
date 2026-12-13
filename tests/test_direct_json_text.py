"""One rule reads a direct text answer as JSON, on every adapter: only a fence around the
whole answer is removed."""

from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter import PydanticAdapter
from kedi.errors import KediExecutionError
from tests.test_direct_mode_edges import _chat, _langchain, _run

SOURCE = ">> Count them: [count: int].\n= `count`\n"


def _pydantic(reply: str) -> Any:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(reply)])

    profile = {"default_structured_output_mode": "prompted"}
    return PydanticAdapter(FunctionModel(respond, profile=profile))


def _langchain_text(reply: str) -> Any:
    return _langchain(_chat([reply]))


ADAPTERS = [pytest.param(_pydantic, id="pydantic"), pytest.param(_langchain_text, id="langchain")]


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    "reply",
    [
        '{"count": 3}',
        '  {"count": 3}\n',
        '```json\n{"count": 3}\n```',
        '```\n{"count": 3}\n```',
    ],
    ids=["bare", "whitespace", "json-fence", "plain-fence"],
)
def test_a_json_answer_or_a_fence_around_the_whole_answer_reads_the_same(
    adapter: Any, reply: str
) -> None:
    assert _run(SOURCE, adapter(reply)) == 3


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    "reply",
    ['Here it is:\n```json\n{"count": 3}\n```', 'The count is {"count": 3}'],
    ids=["prose-before-fence", "prose-before-json"],
)
def test_text_around_the_json_is_not_removed(adapter: Any, reply: str) -> None:
    with pytest.raises(KediExecutionError, match="not JSON"):
        _run(SOURCE, adapter(reply))


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    "reply",
    ['```json\n{"count": 3}\n```\nThat is the count.', '```json\n{"count": 3}'],
    ids=["text-after-fence", "unterminated-fence"],
)
def test_a_fenced_answer_ignores_text_after_the_fence_and_a_missing_close(
    adapter: Any, reply: str
) -> None:
    assert _run(SOURCE, adapter(reply)) == 3


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_boolean_validates_as_an_int_the_pydantic_way(adapter: Any) -> None:
    # Validation is Pydantic's lax mode on every adapter: true is the integer 1.
    assert _run(SOURCE, adapter('{"count": true}')) == 1
