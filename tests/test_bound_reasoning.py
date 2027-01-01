"""A history edit drops the Anthropic reasoning it invalidated (#440).

Anthropic binds a thinking block to every message before it and to the thinking block before
it. After an edit, Claude Opus 5.5 refuses each later block: "Invalid `signature` in `thinking`
block. The block is bound to a different conversation." The blocks before the edit stay valid.

A finished turn whose reply carries Anthropic thinking is not pinned: it leaves whole, like any
finished turn. Signed reasoning of other providers still pins its turn.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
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

from kedi.agent_adapter import HistoryProcessingValidationError
from kedi.agent_adapter.adapters.langchain.history_processing import LangChainHistoryMessageCodec
from kedi.agent_adapter.adapters.pydantic.history_processing import PydanticHistoryMessageCodec
from kedi.agent_adapter.compaction import (
    PydanticArtifactHistoryProcessor,
    PydanticHistoryArchiveSettings,
)
from kedi.agent_adapter.compaction.archive import HistoryArchiveSettings
from kedi.agent_adapter.compaction.classification import classify_snapshot
from kedi.agent_adapter.compaction.langchain_archive import LangChainArtifactHistoryProcessor
from kedi.agent_adapter.compaction.langchain_codec import LangChainHistoryCodec
from kedi.agent_adapter.compaction.pydantic_codec import PydanticHistoryCodec
from kedi.agent_adapter.history.processing import HistoryProcessorRunner
from kedi.agent_adapter.tools.scope import artifact_admission_scope
from kedi.artifacts import ArtifactManager, ArtifactPolicy


def _thinking(text: str, provider: str = "anthropic") -> ThinkingPart:
    return ThinkingPart(text, signature=f"sig-{text}", provider_name=provider)


def _lc_thinking(text: str) -> dict[str, str]:
    return {"type": "thinking", "thinking": text, "signature": f"sig-{text}"}


def _claude(content: list[Any], **fields: Any) -> AIMessage:
    """A ChatAnthropic reply, which names its provider."""
    return AIMessage(content, response_metadata={"model_provider": "anthropic"}, **fields)


def _lc_sealed(text: str) -> dict[str, Any]:
    return {"type": "reasoning", "id": f"rs_{text}", "summary": [], "encrypted_content": "sealed"}


def _gpt(content: list[Any]) -> AIMessage:
    """A ChatOpenAI reply from the Responses API."""
    return AIMessage(content, response_metadata={"model_provider": "openai"})


def _reasoning_kinds(entry: Any) -> list[str]:
    kinds = ("provider_required", "bound_reasoning", "sealed_reasoning")
    return [kind for kind in kinds if getattr(entry, kind)]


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
    """An edit, then a tool turn the model opened on the edited history, then the next request."""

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

    # The first edit removed the codeword turn whole, reasoning included.
    assert _pydantic_kinds(edited) == ["user-prompt", "text", "user-prompt"]
    # A finished tool exchange is a group of its own, so the second edit cut before the open
    # tool turn: its tool call stays, its reasoning goes.
    assert _pydantic_kinds(again) == ["user-prompt", "tool-call", "tool-return"]
    assert len(reply[0].parts) == 2


def test_langchain_drops_reasoning_after_each_edit_including_the_open_turn():
    tool_use = {"type": "tool_use", "id": "b2", "name": "balance", "input": {}}
    history = [
        HumanMessage("Balance?"),
        AIMessage("", tool_calls=[{"name": "balance", "args": {}, "id": "b1"}]),
        ToolMessage("143", tool_call_id="b1"),
        AIMessage("143"),
        HumanMessage("Codeword?"),
        _claude([_lc_thinking("codeword"), {"type": "text", "text": "HERON"}]),
        HumanMessage("Ready?"),
        AIMessage("Yes"),
        HumanMessage("Balance again?"),
    ]
    reply = [
        _claude(
            [_lc_thinking("again"), tool_use],
            tool_calls=[{"name": "balance", "args": {}, "id": "b2"}],
        ),
        ToolMessage("143", tool_call_id="b2"),
    ]
    runner = HistoryProcessorRunner(_keep_last_turn, LangChainHistoryMessageCodec())
    edited, again = _two_requests(runner, history, reply)

    assert _langchain_kinds(edited) == ["human", "ai", "human"]
    assert _langchain_kinds(again) == ["human", "ai,tool_use", "tool"]
    assert again[1].tool_calls[0]["id"] == "b2"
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
            _claude([_lc_thinking("two")]),
            HumanMessage("Three."),
        ]
    runner = HistoryProcessorRunner(lambda ctx: ctx.messages[2:], codec)
    edited = _one_request(runner, history)
    assert len(edited) == 2


def test_a_finished_turn_with_anthropic_reasoning_leaves_whole():
    history = [
        ModelRequest(parts=[UserPromptPart("One.")]),
        ModelResponse(parts=[_thinking("one"), TextPart("1")]),
        ModelRequest(parts=[UserPromptPart("Two.")]),
        ModelResponse(parts=[_thinking("two"), TextPart("2")]),
        ModelRequest(parts=[UserPromptPart("Three.")]),
    ]
    runner = HistoryProcessorRunner(_keep_last_turn, PydanticHistoryMessageCodec())
    edited = _one_request(runner, history)

    # The first turn left whole; the reasoning after it was bound to it.
    assert _pydantic_kinds(edited) == ["user-prompt", "text", "user-prompt"]
    assert edited[1].parts[0].content == "2"


def test_a_finished_langchain_turn_with_anthropic_reasoning_leaves_whole():
    history = [
        HumanMessage("One."),
        _claude([_lc_thinking("one"), {"type": "text", "text": "1"}]),
        HumanMessage("Two."),
        _claude([_lc_thinking("two"), {"type": "text", "text": "2"}]),
        HumanMessage("Three."),
    ]
    runner = HistoryProcessorRunner(_keep_last_turn, LangChainHistoryMessageCodec())
    edited = _one_request(runner, history)

    assert _langchain_kinds(edited) == ["human", "ai,text", "human"]
    assert edited[1].content[0]["text"] == "2"


@pytest.mark.parametrize(
    ("provider", "kind"),
    [
        ("anthropic", "bound_reasoning"),
        ("openai", "sealed_reasoning"),
        ("bedrock", "provider_required"),
    ],
)
def test_whose_reasoning_leaves_a_finished_turn_unpinned(provider: str, kind: str):
    history = [
        ModelRequest(parts=[UserPromptPart("One.")]),
        ModelResponse(parts=[_thinking("one", provider), TextPart("1")]),
        ModelRequest(parts=[UserPromptPart("Two.")]),
    ]
    snapshot = classify_snapshot(PydanticHistoryCodec().inspect({"pydantic_messages": history}))

    assert _reasoning_kinds(snapshot.entries[1]) == [kind]
    assert snapshot.groups[0].protected is (kind == "provider_required")


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        (_claude([_lc_thinking("one"), {"type": "text", "text": "1"}]), "bound_reasoning"),
        (_gpt([_lc_sealed("one"), {"type": "text", "text": "1"}]), "sealed_reasoning"),
        # Without its provider, a block may come from a model whose rules are unknown.
        (AIMessage([_lc_thinking("one"), {"type": "text", "text": "1"}]), "provider_required"),
        (AIMessage([_lc_sealed("one"), {"type": "text", "text": "1"}]), "provider_required"),
        (
            AIMessage(
                [
                    {
                        "type": "reasoning_content",
                        "reasoning_content": {"text": "one", "signature": "s"},
                    }
                ],
                response_metadata={"model_provider": "bedrock_converse"},
            ),
            "provider_required",
        ),
    ],
)
def test_whose_langchain_reasoning_leaves_a_finished_turn_unpinned(message: AIMessage, kind: str):
    history = [HumanMessage("One."), message, HumanMessage("Two.")]
    snapshot = classify_snapshot(LangChainHistoryCodec().inspect({"langchain_messages": history}))

    assert _reasoning_kinds(snapshot.entries[1]) == [kind]
    assert snapshot.groups[0].protected is (kind == "provider_required")


def test_openai_reasoning_pins_the_open_turn():
    """Its tool exchanges stay until the turn is finished: OpenAI reads them as one."""
    call = ToolCallPart("read", {}, tool_call_id="c")
    history = [
        ModelRequest(parts=[UserPromptPart("One.")]),
        ModelResponse(parts=[_thinking("one", "openai"), call]),
        ModelRequest(parts=[ToolReturnPart("read", "ok", tool_call_id="c")]),
    ]
    snapshot = classify_snapshot(PydanticHistoryCodec().inspect({"pydantic_messages": history}))
    exchange = snapshot.groups[1]
    assert exchange.closed
    assert exchange.protected_reasons == ("provider-required",)


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_a_processor_cannot_split_or_forge_a_turns_reasoning(provider: str):
    def thinking(text: str) -> ThinkingPart:
        return _thinking(text, provider)

    history = [
        ModelRequest(parts=[UserPromptPart("One.")]),
        ModelResponse(parts=[thinking("call"), ToolCallPart("read", {}, tool_call_id="c")]),
        ModelRequest(parts=[ToolReturnPart("read", "ok", tool_call_id="c")]),
        ModelResponse(parts=[thinking("one"), TextPart("1")]),
        ModelRequest(parts=[UserPromptPart("Two.")]),
    ]

    def keep_the_call_without_its_reasoning(ctx: Any) -> Any:
        call = ctx.messages[1]
        return [ctx.messages[0], replace(call, parts=call.parts[1:]), *ctx.messages[2:]]

    def forge_reasoning(ctx: Any) -> Any:
        forged = ModelResponse(parts=[thinking("forged"), TextPart("Earlier: one.")])
        return [ModelRequest(parts=[UserPromptPart("Summary.")]), forged, ctx.messages[-1]]

    for processor, refusal in (
        (keep_the_call_without_its_reasoning, "split atomic history group"),
        # Only its reasoning refuses this reply: it is complete text and opens no tool call.
        (forge_reasoning, "may add only complete text/reasoning summary messages"),
    ):
        runner = HistoryProcessorRunner(processor, PydanticHistoryMessageCodec())
        with pytest.raises(HistoryProcessingValidationError, match=refusal):
            _one_request(runner, history)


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
