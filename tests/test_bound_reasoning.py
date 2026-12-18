"""A history edit drops the Anthropic reasoning it invalidated (#440).

Anthropic binds a thinking block to every message before it and to the thinking block before
it. After an edit, Claude Opus 5.5 refuses each later block: "Invalid `signature` in `thinking`
block. The block is bound to a different conversation." The blocks before the edit stay valid.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from kedi.agent_adapter.adapters.langchain.history_processing import LangChainHistoryMessageCodec
from kedi.agent_adapter.adapters.pydantic.history_processing import PydanticHistoryMessageCodec
from kedi.agent_adapter.compaction import (
    PydanticArtifactHistoryProcessor,
    PydanticHistoryArchiveSettings,
)
from kedi.agent_adapter.compaction.archive import HistoryArchiveSettings
from kedi.agent_adapter.compaction.langchain_archive import LangChainArtifactHistoryProcessor
from kedi.agent_adapter.history.processing import HistoryProcessorRunner
from kedi.agent_adapter.tools.scope import artifact_admission_scope
from kedi.artifacts import ArtifactManager, ArtifactPolicy


def _thinking(text: str, provider: str = "anthropic") -> ThinkingPart:
    return ThinkingPart(text, signature=f"sig-{text}", provider_name=provider)


def _lc_thinking(text: str) -> dict[str, str]:
    return {"type": "thinking", "thinking": text, "signature": f"sig-{text}"}


def _pydantic_kinds(messages: list[Any]) -> list[str]:
    return [",".join(part.part_kind for part in message.parts) for message in messages]


def _langchain_kinds(messages: list[Any]) -> list[str]:
    def kinds(message: Any) -> str:
        if isinstance(message.content, str):
            return message.type
        return ",".join([message.type, *(block["type"] for block in message.content)])

    return [kinds(message) for message in messages]


def _keep_last_turn(ctx: Any) -> Any:
    return ctx.keep_recent_groups(1)


def _two_requests(runner: HistoryProcessorRunner, first: list[Any], reply: list[Any]) -> tuple:
    """The live failure: an edit, then a tool turn the model opened on the edited history,
    then another edit that cuts before that open turn."""

    async def run() -> tuple:
        with runner.run_scope(None):
            edited = (await runner.process(first, model_id="fixture")).messages
            again = (await runner.process([*edited, *reply], model_id="fixture")).messages
            return edited, again

    return asyncio.run(run())


def _one_request(runner: HistoryProcessorRunner, history: list[Any]) -> list[Any]:
    async def run() -> list[Any]:
        with runner.run_scope(None):
            return (await runner.process(history, model_id="fixture")).messages

    return asyncio.run(run())


def test_pydantic_drops_reasoning_after_each_edit_including_the_open_turn():
    history = [
        ModelRequest(parts=[UserPromptPart("Balance?")]),
        ModelResponse(parts=[ToolCallPart("balance", {}, tool_call_id="b1")]),
        ModelRequest(parts=[ToolReturnPart("balance", "143", tool_call_id="b1")]),
        ModelResponse(parts=[TextPart("143")]),
        ModelRequest(parts=[UserPromptPart("Codeword?")]),
        ModelResponse(parts=[_thinking("codeword"), TextPart("HERON")]),
        ModelRequest(parts=[UserPromptPart("Ready?")]),
        ModelResponse(parts=[TextPart("Yes")]),
        ModelRequest(parts=[UserPromptPart("Balance again?")]),
    ]
    reply = [
        ModelResponse(parts=[_thinking("again"), ToolCallPart("balance", {}, tool_call_id="b2")]),
        ModelRequest(parts=[ToolReturnPart("balance", "143", tool_call_id="b2")]),
    ]
    runner = HistoryProcessorRunner(_keep_last_turn, PydanticHistoryMessageCodec())
    edited, again = _two_requests(runner, history, reply)

    # The first edit cut before the codeword turn, whose reasoning protected it from removal.
    assert _pydantic_kinds(edited) == [
        "user-prompt", "text", "user-prompt", "text", "user-prompt"
    ]  # fmt: skip
    # The second cut before the open tool turn: its tool call stays, its reasoning goes.
    assert _pydantic_kinds(again) == [
        "user-prompt",
        "text",
        "user-prompt",
        "tool-call",
        "tool-return",
    ]
    assert len(reply[0].parts) == 2


def test_langchain_drops_reasoning_after_each_edit_including_the_open_turn():
    tool_use = {"type": "tool_use", "id": "b2", "name": "balance", "input": {}}
    history = [
        HumanMessage("Balance?"),
        AIMessage("", tool_calls=[{"name": "balance", "args": {}, "id": "b1"}]),
        ToolMessage("143", tool_call_id="b1"),
        AIMessage("143"),
        HumanMessage("Codeword?"),
        AIMessage([_lc_thinking("codeword"), {"type": "text", "text": "HERON"}]),
        HumanMessage("Ready?"),
        AIMessage("Yes"),
        HumanMessage("Balance again?"),
    ]
    reply = [
        AIMessage(
            [_lc_thinking("again"), tool_use],
            tool_calls=[{"name": "balance", "args": {}, "id": "b2"}],
        ),
        ToolMessage("143", tool_call_id="b2"),
    ]
    runner = HistoryProcessorRunner(_keep_last_turn, LangChainHistoryMessageCodec())
    edited, again = _two_requests(runner, history, reply)

    assert _langchain_kinds(edited) == ["human", "ai,text", "human", "ai", "human"]
    assert _langchain_kinds(again) == ["human", "ai", "human", "ai,tool_use", "tool"]
    assert again[3].tool_calls[0]["id"] == "b2"
    assert reply[0].content[0]["type"] == "thinking"


def test_reasoning_before_the_edit_and_other_providers_reasoning_stay():
    history = [
        ModelRequest(parts=[UserPromptPart("One.")]),
        ModelResponse(parts=[_thinking("one"), _thinking("one", "openai"), TextPart("1")]),
        ModelRequest(parts=[UserPromptPart("Two.")]),
        ModelResponse(parts=[TextPart("2")]),
        ModelRequest(parts=[UserPromptPart("Three.")]),
        ModelResponse(parts=[_thinking("three", "openai"), TextPart("3")]),
        ModelRequest(parts=[UserPromptPart("Four.")]),
    ]

    def drop_second_turn(ctx: Any) -> Any:
        return [*ctx.messages[:2], *ctx.messages[4:]]

    runner = HistoryProcessorRunner(drop_second_turn, PydanticHistoryMessageCodec())
    edited = _one_request(runner, history)

    assert _pydantic_kinds(edited) == [
        "user-prompt", "thinking,thinking,text", "user-prompt", "thinking,text", "user-prompt"
    ]  # fmt: skip
    assert edited[3].parts[0].provider_name == "openai"


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_a_reply_left_with_nothing_is_dropped(adapter: str):
    if adapter == "pydantic":
        codec: Any = PydanticHistoryMessageCodec()
        history = [
            ModelRequest(parts=[UserPromptPart("One.")]),
            ModelResponse(parts=[TextPart("1")]),
            ModelRequest(parts=[UserPromptPart("Two.")]),
            ModelResponse(parts=[_thinking("two")]),
            ModelRequest(parts=[UserPromptPart("Three.")]),
        ]
    else:
        codec = LangChainHistoryMessageCodec()
        history = [
            HumanMessage("One."),
            AIMessage("1"),
            HumanMessage("Two."),
            AIMessage([_lc_thinking("two")]),
            HumanMessage("Three."),
        ]
    runner = HistoryProcessorRunner(lambda ctx: ctx.keep_recent_groups(0), codec)
    edited = _one_request(runner, history)
    assert len(edited) == 2


def test_a_langchain_call_keeps_its_tool_calls_without_its_reasoning():
    call = AIMessage([_lc_thinking("call")], tool_calls=[{"name": "f", "args": {}, "id": "c"}])
    stripped = LangChainHistoryMessageCodec().without_bound_reasoning(call)
    assert stripped is not None
    assert (stripped.content, stripped.tool_calls[0]["id"]) == ([], "c")


def _archive(processor: Any, messages: list[Any], tmp_path: Path) -> list[Any]:
    manager = ArtifactManager(session_id="bound-reasoning")
    policy = ArtifactPolicy.patch({"enabled": True, "store": "file", "path": tmp_path})
    with artifact_admission_scope(manager=manager, policy=policy):
        return processor(list(messages))


_SETTINGS = {
    "threshold_tokens": 5000,
    "preserve_recent_tokens": 1500,
    "minimum_reduction_tokens": 1000,
}


def _log(part: int) -> str:
    return "\n".join(f"Part {part}, line {i}: pallet audit complete." for i in range(120))


def test_the_pydantic_archive_drops_the_reasoning_after_its_checkpoint(tmp_path: Path):
    messages: list[Any] = [
        ModelRequest(parts=[UserPromptPart("Hi.")]),
        ModelResponse(parts=[_thinking("hi"), TextPart("Hello.")]),
        ModelRequest(parts=[UserPromptPart("Read the log.")]),
    ]
    for part in (1, 2, 3):
        messages += [
            ModelResponse(
                parts=[_thinking(f"t{part}"), ToolCallPart("read", {"part": part}, f"c{part}")]
            ),
            ModelRequest(parts=[ToolReturnPart("read", _log(part), tool_call_id=f"c{part}")]),
        ]
    processor = PydanticArtifactHistoryProcessor(PydanticHistoryArchiveSettings(**_SETTINGS))
    archived = _archive(processor, messages, tmp_path)

    assert _pydantic_kinds(archived) == [
        "user-prompt", "thinking,text", "user-prompt", "user-prompt", "tool-call", "tool-return"
    ]  # fmt: skip


def test_the_langchain_archive_drops_the_reasoning_after_its_checkpoint(tmp_path: Path):
    messages: list[Any] = [
        HumanMessage("Hi."),
        AIMessage([_lc_thinking("hi"), {"type": "text", "text": "Hello."}]),
        HumanMessage("Read the log."),
    ]
    for part in (1, 2, 3):
        call = {"name": "read", "args": {"part": part}, "id": f"c{part}"}
        use = {"type": "tool_use", "id": f"c{part}", "name": "read", "input": {"part": part}}
        messages += [
            AIMessage([_lc_thinking(f"t{part}"), use], tool_calls=[call]),
            ToolMessage(_log(part), tool_call_id=f"c{part}"),
        ]
    processor = LangChainArtifactHistoryProcessor(HistoryArchiveSettings(**_SETTINGS))
    archived = _archive(processor, messages, tmp_path)

    kinds = _langchain_kinds(archived)
    assert kinds[:3] == ["human", "ai,thinking,text", "human"]
    assert kinds[-2:] == ["ai,tool_use", "tool"]
