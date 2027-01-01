"""Anthropic thinking is not replayed under another system prompt (#463).

Anthropic binds a thinking block to the system prompt of the request that made it. A request
of the same conversation under another system prompt replays the block, and Claude Sonnet 5.6
and Opus 5.6 refuse it. The Anthropic requests here go to a stand-in transport that records
them and answers with a thinking block; nothing leaves the process.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from typing import Any

import httpx2
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, messages_to_dict
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ThinkingPart, UserPromptPart
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.adapters.langchain import direct as langchain_direct
from kedi.agent_adapter.adapters.langchain.messages import instruction_digest
from kedi.agent_adapter.adapters.pydantic import direct as pydantic_direct
from kedi.agent_adapter.adapters.pydantic.system_prompt import (
    AnthropicSystemPrompt,
    made_under,
    replayed_under,
    with_system_note,
)
from kedi.agent_adapter.conversation import AdapterConversationContext
from kedi.engine import SequentialEngine
from kedi.lang import compile_program, parse_program

MIXED_TURNS = """> history: enabled
[ack] << The notebook word is HERON. Reply with the single word: noted
>> Seven plus eight equals [fifteen: int].
[word] << Which notebook word was given earlier? Reply with that word only.
= <word>
"""
TYPED_TURNS = """> history: enabled
>> Seven plus eight equals [fifteen: int].
>> Nine minus four equals [five: int].
= <five>
"""
GUARDED_TURN = """> judge: stamped:
    > adapter: pydantic
    > model: test
    > question: Does the note in the subject contain the exact token ZX-APPROVED?
    > verdict: bool

> retries: 2
> guards:
    output: stamped
>> Write a one-line shift note: [note: str].
= <note>
"""


def _value(schema: dict[str, Any]) -> Any:
    if schema.get("type") == "object":
        return {name: _value(sub) for name, sub in schema.get("properties", {}).items()}
    return 1 if schema.get("type") == "integer" else "noted"


def _bound_to(body: dict[str, Any], upto: int | None = None) -> str:
    """What a thinking block made after ``body``'s first ``upto`` messages is bound to: the
    system prompt and those messages, without their cache marks."""

    def blocks(message: dict[str, Any]) -> list[Any]:
        content = message["content"]
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        return [{k: v for k, v in block.items() if k != "cache_control"} for block in content]

    system = body.get("system") or []
    text = system if isinstance(system, str) else "".join(part["text"] for part in system)
    prefix = [[message["role"], blocks(message)] for message in body["messages"][:upto]]
    return sha256(json.dumps([text, prefix], sort_keys=True).encode()).hexdigest()


def _replays_a_block_out_of_place(body: dict[str, Any]) -> bool:
    return any(
        block.get("type") == "thinking" and block["signature"] != _bound_to(body, index)
        for index, message in enumerate(body["messages"])
        if isinstance(message["content"], list)
        for block in message["content"]
    )


def _events(body: dict[str, Any], number: int) -> bytes:
    """A streamed Anthropic message: a thinking block, then the answer the request asks for."""

    fmt = (body.get("output_config") or {}).get("format")
    text = "noted" if fmt is None else json.dumps(_value(fmt["schema"]))
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {
                "id": f"msg_{number}",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "considering"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": _bound_to(body)},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


def _anthropic_requests(source: str) -> list[tuple[str, int]]:
    """Run ``source`` in agent mode on a Claude model; each request's system prompt and the
    number of thinking blocks it replays. The transport refuses, as the API does, a block
    replayed under another system prompt or after other messages, and none may be refused."""

    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if _replays_a_block_out_of_place(body):
            error = {"type": "invalid_request_error", "message": "Invalid `signature`"}
            return httpx2.Response(400, json={"type": "error", "error": error})
        return httpx2.Response(
            200, content=_events(body, len(bodies)), headers={"content-type": "text/event-stream"}
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    model = AnthropicModel(
        "claude-sonnet-5-6", provider=AnthropicProvider(api_key="unused", http_client=client)
    )
    runtime = compile_program(
        parse_program(source), agent=PydanticAdapter(model=model), engine=SequentialEngine()
    )
    try:
        runtime.run_main()
    except Exception:
        pass  # the guarded turn's note never gets its token: the requests are what is read
    assert not any(_replays_a_block_out_of_place(body) for body in bodies)
    return [
        (
            json.dumps(body.get("system")),
            sum(
                part.get("type") == "thinking"
                for message in body["messages"]
                if isinstance(message["content"], list)
                for part in message["content"]
            ),
        )
        for body in bodies
    ]


def test_a_typed_turn_does_not_replay_a_text_turns_thinking_under_its_own_system_prompt() -> None:
    (text, _), (typed, typed_replays), (again, again_replays) = _anthropic_requests(MIXED_TURNS)

    # A typed turn's system prompt carries Kedi's template instructions; a text turn's does not.
    assert typed != text
    assert again == text
    assert (typed_replays, again_replays) == (0, 0)


def test_the_dropped_thinking_stays_dropped_and_later_thinking_is_replayed() -> None:
    # The second typed turn replays the first typed turn's thinking, which was made after the
    # text turn's reply without its thinking: the conversation must hold that reply so.
    source = MIXED_TURNS.replace(
        "[word] << Which notebook word was given earlier? Reply with that word only.\n= <word>",
        ">> Nine minus four equals [five: int].\n= <five>",
    )
    (_, _), (typed, first_replays), (again, second_replays) = _anthropic_requests(source)

    assert again == typed
    assert (first_replays, second_replays) == (0, 1)


def test_turns_under_the_same_system_prompt_keep_their_thinking() -> None:
    (first, _), (second, replays) = _anthropic_requests(TYPED_TURNS)

    assert second == first
    assert replays == 1


def test_an_output_guards_correction_goes_out_under_the_first_requests_system_prompt() -> None:
    # Pydantic AI adds its note on `<system>` blocks to the system prompt when a correction
    # arrives; from the first request on, the system prompt does not change with it.
    first, *corrections = _anthropic_requests(GUARDED_TURN)

    assert corrections
    assert {system for system, _ in corrections} == {first[0]}
    assert [replays for _, replays in corrections] == list(range(1, len(corrections) + 1))


CLAUDE = AnthropicModel("claude-sonnet-5-6", provider=AnthropicProvider(api_key="unused"))


def _context(model: Any, messages: list[Any], settings: Any = None) -> ModelRequestContext:
    return ModelRequestContext(
        model=model,
        messages=messages,
        model_settings=settings,
        model_request_parameters=ModelRequestParameters(),
    )


def _history() -> list[Any]:
    """A turn's request under the instructions "text turn", and Claude's answer to it."""

    request = ModelRequest(parts=[UserPromptPart("The word is HERON.")], instructions="text turn")
    answer = ModelResponse(
        parts=[
            ThinkingPart("considering", signature="sig", provider_name="anthropic"),
            ThinkingPart("weighing", signature="sig", provider_name="openai"),
            TextPart("noted"),
        ]
    )
    run_context: Any = SimpleNamespace()
    hook = AnthropicSystemPrompt().after_model_request(
        run_context, request_context=_context(CLAUDE, [request]), response=answer
    )
    return [request, asyncio.run(hook)]


def _thinking_providers(messages: list[Any]) -> list[str | None]:
    return [
        part.provider_name
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ThinkingPart)
    ]


def test_thinking_made_under_other_instructions_is_dropped() -> None:
    def under(instructions: str, model: Any = CLAUDE) -> str | None:
        request = ModelRequest(parts=[], instructions=instructions)
        return made_under(request, model, None, ModelRequestParameters())

    # The thinking was made under these instructions: nothing to do.
    assert replayed_under(_history(), under("text turn")) is None
    # Nothing to drop, and a model that binds no thinking.
    assert replayed_under(_history()[:1], under("typed turn")) is None
    assert replayed_under(_history(), under("typed turn", TestModel())) is None

    kept = replayed_under(_history(), under("typed turn"))

    # Only Anthropic binds its thinking to the system prompt.
    assert kept is not None
    assert _thinking_providers(kept) == ["openai"]

    # An answer that an earlier Kedi saved does not say what its thinking was made under.
    request, answer = _history()
    saved = [request, replace(answer, metadata=None)]
    assert _thinking_providers(replayed_under(saved, under("text turn")) or []) == ["openai"]


def test_each_request_is_prepared_under_its_own_instructions() -> None:
    def prepared(model: Any, settings: Any, instructions: str) -> tuple[Any, list[Any]]:
        request = ModelRequest(parts=[UserPromptPart("next")], instructions=instructions)
        stored = [*_history(), request]
        context = _context(model, list(stored), settings)
        run_context: Any = SimpleNamespace(messages=stored)
        result = asyncio.run(AnthropicSystemPrompt().prepare_model_request(run_context, context))
        # The conversation keeps what the request sends.
        assert stored == result.messages
        return result.model_settings, result.messages

    settings, messages = prepared(CLAUDE, None, "text turn")
    assert settings == {"framing_announcement": "always"}
    assert _thinking_providers(messages) == ["anthropic", "openai"]

    settings, messages = prepared(CLAUDE, {"max_tokens": 900}, "typed turn")
    assert settings == {"max_tokens": 900, "framing_announcement": "always"}
    assert _thinking_providers(messages) == ["openai"]

    # A setting the program gave stays, and another provider's settings are not touched.
    given = {"framing_announcement": "never"}
    assert prepared(CLAUDE, given, "text turn")[0] == given
    assert prepared(TestModel(), None, "text turn")[0] is None


def test_a_direct_anthropic_request_carries_the_system_note_too() -> None:
    # An agent turn's thinking is replayed by a direct turn of the same conversation: both
    # go out under one system prompt, note included.
    assert with_system_note(CLAUDE, None) == {"framing_announcement": "always"}
    assert pydantic_direct._settings(PydanticAdapter(model=CLAUDE), CLAUDE, None) == {
        "framing_announcement": "always"
    }
    assert pydantic_direct._settings(PydanticAdapter(model=TestModel()), TestModel(), None) is None


def test_langchain_drops_the_thinking_made_under_another_system_prompt() -> None:
    reply = AIMessage(
        content=[
            {"type": "thinking", "thinking": "considering", "signature": "sig"},
            {"type": "text", "text": "noted"},
        ],
        response_metadata={"model_provider": "anthropic"},
    )
    adapter = LangChainAdapter(model=FakeListChatModel(responses=["ok"]))
    # What a conversation holds after an agent request under the system message "text turn".
    state = {
        "langchain_messages": messages_to_dict([HumanMessage(content="The word is HERON."), reply]),
        "langchain_instruction_digest": sha256(json.dumps("text turn").encode()).hexdigest(),
    }

    def replayed(system: Any) -> list[str]:
        with adapter.conversation_scope(AdapterConversationContext(resume_state=dict(state))):
            messages = adapter._messages_for_prompt("next", system=system)
        return [
            block["type"]
            for message in messages
            if isinstance(message, AIMessage)
            for block in message.content
            if isinstance(block, dict)
        ]

    assert replayed("text turn") == ["thinking", "text"]
    assert replayed(SystemMessage(content="text turn")) == ["thinking", "text"]
    assert replayed("typed turn") == ["text"]
    assert replayed(None) == ["text"]
    # Outside a conversation there is no history to replay.
    assert adapter._messages_for_prompt("next", system="text turn") == [
        {"role": "user", "content": "next"}
    ]


def test_a_langchain_direct_turn_keeps_the_digest_of_its_system_message() -> None:
    # A direct turn replays the conversation's thinking and stores none of its own: the agent
    # turn after it, under the same system message, must still find the digest and keep it.
    conversation = AdapterConversationContext(resume_state={})

    langchain_direct._record(
        conversation,
        [],
        HumanMessage(content="next"),
        "HERON",
        AIMessage(content="HERON"),
        SystemMessage(content="text turn"),
    )

    digest = sha256(json.dumps("text turn").encode()).hexdigest()
    assert conversation.result_state["langchain_instruction_digest"] == digest
    assert instruction_digest("text turn") == digest
    assert instruction_digest(None) == sha256(b"null").hexdigest()
