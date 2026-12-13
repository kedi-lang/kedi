"""Several output calls in one direct answer: equal ones are one answer, different ones are an
invalid answer that ``> retries:`` may send back. Kedi never picks one (K10)."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart

from kedi.agent_profile import AgentProfile
from kedi.errors import KediExecutionError
from tests.test_direct_mode import Model, run
from tests.test_direct_mode_edges import _chat, _langchain, _run

SOURCE = ">> Count them: [count: int].\n= `count`\n"
OUTPUT = "final_result"
RETRY = {"default_agent_profile": AgentProfile(retries=1)}


def _pydantic(*answers: list[Any]) -> tuple[Any, list[Any]]:
    """One model response per answer; each answer is the output calls' arguments."""

    def reply(arguments: list[Any]) -> Any:
        return lambda messages, info: ModelResponse(
            parts=[
                ToolCallPart(OUTPUT, value, tool_call_id=f"call{i}")
                for i, value in enumerate(arguments)
            ]
        )

    model = Model(*[reply(answer) for answer in answers])
    return model, model.requests


def _langchain_calls(*answers: list[Any]) -> tuple[Any, list[Any]]:
    chat = _chat(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": OUTPUT, "args": value, "id": f"call{i}"}
                    for i, value in enumerate(answer)
                ],
            )
            for answer in answers
        ]
    )
    return chat, chat.received


def _answer(framework: str, *answers: list[Any], **kwargs: Any) -> tuple[Any, list[Any]]:
    if framework == "pydantic":
        model, requests = _pydantic(*answers)
        return run(SOURCE, model, **kwargs), requests
    chat, received = _langchain_calls(*answers)
    return _run(SOURCE, _langchain(chat), **kwargs), received


FRAMEWORKS = ["pydantic", "langchain"]


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_equal_output_calls_are_one_answer(framework: str) -> None:
    value, requests = _answer(framework, [{"count": 3}, {"count": 3}])
    assert value == 3
    assert len(requests) == 1


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize(
    "calls",
    [
        [{"count": 4}, {"count": 99}],
        [{"count": 99}, {"count": 4}],
        [{"count": 7}, {"count": "many"}],  # valid first: no longer chosen
        [{"count": "many"}, {"count": 7}],
        [{"count": 4}, {"count": "4"}],  # equal after lax validation, different on the wire
    ],
    ids=["4-99", "99-4", "valid-invalid", "invalid-valid", "int-string"],
)
def test_different_output_calls_fail_without_retries(framework: str, calls: list[Any]) -> None:
    with pytest.raises(KediExecutionError, match="different arguments"):
        _answer(framework, calls)


def test_a_conflict_is_retried_and_every_output_call_gets_the_error_pydantic() -> None:
    value, requests = _answer("pydantic", [{"count": 4}, {"count": 99}], [{"count": 5}], **RETRY)
    assert value == 5
    retry = requests[1][0][-1]
    replies = [part for part in retry.parts if isinstance(part, ToolReturnPart)]
    assert [part.tool_call_id for part in replies] == ["call0", "call1"]
    assert all("different arguments" in str(part.content) for part in replies)


def test_a_conflict_is_retried_and_every_output_call_gets_the_error_langchain() -> None:
    value, received = _answer("langchain", [{"count": 4}, {"count": 99}], [{"count": 5}], **RETRY)
    assert value == 5
    replies = [message for message in received[1] if isinstance(message, ToolMessage)]
    assert [message.tool_call_id for message in replies] == ["call0", "call1"]
    assert all("different arguments" in str(message.content) for message in replies)


@pytest.mark.parametrize(("early_fields", "expected"), [("disabled", 5), ("enabled", 4)])
def test_a_streamed_conflict_keeps_a_field_already_released(
    early_fields: str, expected: int
) -> None:
    # With early_fields, the first call's field settled and was handed to the program before
    # the second call arrived; the retry cannot take it back (FieldSink: first settlement wins).
    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

    from kedi.agent_adapter import PydanticAdapter

    attempts = {"n": 0}

    async def stream(messages: list[ModelMessage], info: AgentInfo):
        attempts["n"] += 1
        name = info.output_tools[0].name
        if attempts["n"] == 1:
            yield {0: DeltaToolCall(name=name, json_args='{"count": 4}', tool_call_id="call0")}
            yield {1: DeltaToolCall(name=name, json_args='{"count": 99}', tool_call_id="call1")}
        else:
            yield {0: DeltaToolCall(name=name, json_args='{"count": 5}', tool_call_id="call2")}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts["n"] += 1
        name = info.output_tools[0].name
        if attempts["n"] == 1:
            calls = [{"count": 4}, {"count": 99}]
            return ModelResponse(
                parts=[ToolCallPart(name, c, tool_call_id=f"c{i}") for i, c in enumerate(calls)]
            )
        return ModelResponse(parts=[ToolCallPart(name, {"count": 5}, tool_call_id="c2")])

    source = f"> settings:\n  early_fields: {early_fields}\n" + SOURCE
    adapter = PydanticAdapter(FunctionModel(respond, stream_function=stream))
    assert _run(source, adapter, **RETRY) == expected
    assert attempts["n"] == 2


def test_arguments_that_are_not_json_compare_as_their_text() -> None:
    from kedi.agent_adapter.direct import DirectAnswerError, one_output_call

    one_output_call(['{"count": 3}', {"count": 3}], answer="")  # JSON text equals the object
    one_output_call(["{", "{"], answer="")  # the same broken text is one (invalid) answer
    with pytest.raises(DirectAnswerError, match="different arguments"):
        one_output_call(["{", "{x"], answer="")
