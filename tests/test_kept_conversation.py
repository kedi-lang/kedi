"""A conversation goes on when `> use:`, `> effort:` or `> settings:` changes (#496).

Each of them started the conversation over, without a word. What a call runs on still does: a
model does not get the messages of another one, and the program is warned.

The requests go to a local stand-in for Anthropic's Messages API that refuses what the API
refuses: thinking replayed under other tools, system prompt or messages than it was made with,
and tool calls in the messages of a request that defines no tools.
"""

from __future__ import annotations

import json
import threading
import warnings
from collections.abc import Iterator
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.adapters.langchain.direct import _asked
from kedi.agent_adapter.conversation import (
    SESSION_INSTRUCTIONS,
    ConversationState,
    prompt_in_session,
    session_instructions,
)
from kedi.agent_adapter.direct import NO_TOOL_NAME, DirectOutput
from kedi.agent_adapter.request.assembler import conversation_lane_identity
from kedi.agent_profile import AgentProfile
from kedi.engine import SequentialEngine
from kedi.lang import compile_program, parse_program

MODEL = "anthropic/claude-opus-5-6"
HEAD = "> history: enabled\n> approval: allow\n"
TOOLS = "@stock() -> str:\n  = seven\n@price() -> str:\n  = nine\n"
TWO_CALLS = """@one() -> str:
{first}  [x] << My name is Deniz.
  = <x>
@two() -> str:
{second}  [x] << What is my name?
  = <x>
[a] = `one()`
[b] = `two()`
= <b>
"""
MOVED = "This call runs on another model or agent"


def _bound_to(body: dict[str, Any], upto: int | None = None) -> str:
    """What thinking made after the first ``upto`` messages of ``body`` is bound to."""

    def bare(value: Any) -> Any:
        if isinstance(value, list):
            return [bare(item) for item in value]
        if isinstance(value, dict):
            return {name: bare(item) for name, item in value.items() if name != "cache_control"}
        return value

    messages = [
        [message["role"], _blocks(message)]
        for message in body["messages"][:upto]
        # Pydantic AI says a changed effort in an entry of its own, which binds nothing.
        if message["role"] != "system"
    ]
    prefix = bare([body.get("system"), body.get("tools") or None, messages])
    return sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()


def _blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message["content"]
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def _refusal(body: dict[str, Any]) -> str | None:
    for index, message in enumerate(body["messages"]):
        for block in _blocks(message):
            if block["type"] == "thinking" and block["signature"] != _bound_to(body, index):
                return "Invalid `signature` in `thinking` block"
            if block["type"] in {"tool_use", "tool_result"} and not body.get("tools"):
                return "Requests which include `tool_use` or `tool_result` blocks must define tools"
    return None


def _answer(body: dict[str, Any], number: int) -> list[dict[str, Any]]:
    """Thinking, then what the request asks for: a call of a tool it names, or an answer."""

    thinking = {"type": "thinking", "thinking": "considering", "signature": _bound_to(body)}
    asked = _blocks([m for m in body["messages"] if m["role"] == "user"][-1])[-1].get("text", "")
    call = {"type": "tool_use", "id": f"toolu_{number}", "input": {}}
    tools = {tool["name"]: tool for tool in body.get("tools") or []}
    for name in ("stock", "price"):
        if name in tools and f"Use {name}" in asked:
            return [thinking, {**call, "name": name}]
    if "final_result" in tools and "template" in asked:
        return [thinking, {**call, "name": "final_result", "input": {"n": 7}}]
    structured = (body.get("output_config") or {}).get("format")
    if structured is None:
        return [thinking, {"type": "text", "text": "noted"}]
    answer = dict.fromkeys(structured["schema"]["properties"], 7)
    return [thinking, {"type": "text", "text": json.dumps(answer)}]


def _events(body: dict[str, Any], message: dict[str, Any]) -> bytes:
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}}
    ]
    deltas = {
        "thinking": lambda block: [
            {"type": "thinking_delta", "thinking": block["thinking"]},
            {"type": "signature_delta", "signature": block["signature"]},
        ],
        "text": lambda block: [{"type": "text_delta", "text": block["text"]}],
        "tool_use": lambda block: [
            {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        ],
    }
    empty = {"thinking": {"thinking": "", "signature": ""}, "text": {"text": ""}}
    for index, block in enumerate(message["content"]):
        start = {**block, **empty.get(block["type"], {"input": {}})}
        events += [
            {"type": "content_block_start", "index": index, "content_block": start},
            *(
                {"type": "content_block_delta", "index": index, "delta": delta}
                for delta in deltas[block["type"]](block)
            ),
            {"type": "content_block_stop", "index": index},
        ]
    stop = {"stop_reason": message["stop_reason"], "stop_sequence": None}
    events += [
        {"type": "message_delta", "delta": stop, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


class _Claude:
    """The stand-in API: the requests it got and what it refused."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.refused: list[str] = []
        claude = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                status, kind, payload = claude.reply(body)
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def reply(self, body: dict[str, Any]) -> tuple[int, str, bytes]:
        self.requests.append(body)
        refusal = _refusal(body)
        if refusal is not None:
            self.refused.append(refusal)
            error = {"type": "invalid_request_error", "message": refusal}
            return 400, "application/json", json.dumps({"type": "error", "error": error}).encode()
        number = len(self.requests)
        content = _answer(body, number)
        message = {
            "id": f"msg_{number}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": content,
            "stop_reason": "tool_use" if content[-1]["type"] == "tool_use" else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        }
        if body.get("stream"):
            return 200, "text/event-stream", _events(body, message)
        return 200, "application/json", json.dumps(message).encode()

    def adapter(self, framework: str) -> Any:
        if framework == "pydantic":
            return PydanticAdapter(MODEL)
        return LangChainAdapter(MODEL, model_settings={"base_url": self.url})

    def run(self, framework: str, source: str) -> tuple[Any, list[str]]:
        """The program's value and what it was warned of."""

        runtime = compile_program(
            parse_program(HEAD + TOOLS + source),
            agent=self.adapter(framework),
            engine=SequentialEngine(),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = runtime.run_main()
        return value, [str(w.message) for w in caught if "conversation" in str(w.message)]


@pytest.fixture
def claude(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Claude]:
    stand_in = _Claude()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", stand_in.url)
    thread = threading.Thread(target=stand_in.server.serve_forever, daemon=True)
    thread.start()
    try:
        yield stand_in
    finally:
        stand_in.server.shutdown()
        stand_in.server.server_close()
        thread.join()


def _texts(body: dict[str, Any], role: str = "user") -> list[str]:
    return [
        block["text"]
        for message in body["messages"]
        if message["role"] == role
        for block in _blocks(message)
        if block["type"] == "text"
    ]


def _replayed_thinking(body: dict[str, Any]) -> int:
    return sum(block["type"] == "thinking" for m in body["messages"] for block in _blocks(m))


frameworks = pytest.mark.parametrize("framework", ["pydantic", "langchain"])


@frameworks
@pytest.mark.parametrize(
    ("first", "second", "thinking"),
    [
        ("  > effort: low\n", "  > effort: high\n", 1),
        ("", "  > settings:\n      max_tokens: 99\n", 1),
        # Thinking is bound to the tools it was made with.
        ("", "  > use: stock\n", 0),
        ("  > use: stock\n", "  > use: price\n", 0),
        ("  > use: stock\n", "  > use: stock\n  > settings:\n      tool_reason: enabled\n", 0),
    ],
    ids=["effort", "settings", "tool-added", "tool-replaced", "tool-reason"],
)
def test_a_changed_call_keeps_the_conversation(
    claude: _Claude, framework: str, first: str, second: str, thinking: int
) -> None:
    value, warned = claude.run(framework, TWO_CALLS.format(first=first, second=second))

    assert (value, warned, claude.refused) == ("noted", [], [])
    assert _texts(claude.requests[1]) == ["My name is Deniz.", "What is my name?"]
    assert _replayed_thinking(claude.requests[1]) == thinking


@frameworks
def test_a_changed_effort_applies_from_the_call_that_names_it(
    claude: _Claude, framework: str
) -> None:
    source = TWO_CALLS.format(first="  > effort: low\n", second="  > effort: high\n")
    claude.run(framework, source)

    def efforts(body: dict[str, Any]) -> list[str]:
        entries = [body, *body["messages"]]
        return [entry["output_config"]["effort"] for entry in entries if "output_config" in entry]

    assert [efforts(body)[-1] for body in claude.requests] == ["low", "high"]


@frameworks
def test_a_direct_call_goes_on_after_an_agents_tool_calls(claude: _Claude, framework: str) -> None:
    source = f"""@agent() -> str:
  > agent: {framework}
  > use: stock
  [x] << Use stock.
  = <x>
@direct() -> str:
  > adapter: {framework}
  [x] << How many was that?
  >> In a template, it is [n: int].
  = <`x + str(n)`>
[a] = `agent()`
= <`direct()`>
"""
    value, warned = claude.run(framework, source)

    assert (value, warned, claude.refused) == ("noted7", [], [])
    *_, text, typed = claude.requests
    assert [tool["name"] for tool in text["tools"]] == [NO_TOOL_NAME]
    assert text["tool_choice"]["type"] == "none"
    assert "Use stock." in _texts(typed)


@frameworks
def test_an_agent_without_tools_goes_on_after_tool_calls(claude: _Claude, framework: str) -> None:
    # Artifact tools would be tools too.
    agent = f"  > agent: {framework}\n  > artifacts:\n      enabled: false\n"
    source = f"""@counted() -> str:
{agent}  > use: stock
  [x] << Use stock.
  = <x>
@said() -> str:
{agent}  [x] << How many was that?
  [n: int] << And as a number?
  = <`x + str(n)`>
@direct() -> str:
  > adapter: {framework}
  >> In a template, it is [n: int].
  = <`str(n)`>
[a] = `counted()`
[b] = `said()`
= <`b + direct()`>
"""
    value, warned = claude.run(framework, source)

    assert (value, warned, claude.refused) == ("noted77", [], [])
    for body in claude.requests[2:4]:
        assert [tool["name"] for tool in body["tools"]] == [NO_TOOL_NAME]
        assert body["tool_choice"]["type"] == "none"
    # Thinking made with that tool stays while the next request has it too.
    assert [_replayed_thinking(body) for body in claude.requests[2:4]] == [0, 1]


@frameworks
def test_a_direct_call_defines_no_tool_when_none_was_called(claude: _Claude, framework: str):
    call = f"  > adapter: {framework}\n"
    claude.run(framework, TWO_CALLS.format(first=call, second=call))

    assert [body.get("tools") or [] for body in claude.requests] == [[], []]
    assert _texts(claude.requests[1]) == ["My name is Deniz.", "What is my name?"]


def test_bedrock_gets_the_tool_without_a_word_on_choosing_it() -> None:
    # Bedrock Converse has no way to say that no tool may be called.
    class ChatBedrockConverse:
        def bind_tools(self, tools: list[Any], **kwargs: Any) -> Any:
            return [tool["name"] for tool in tools], kwargs

    text = DirectOutput(output_type=None, json_schema=None, wrapped=False, tools=())
    call = {"name": "stock", "args": {}, "id": "call_1"}
    asked = _asked(ChatBedrockConverse(), text, [AIMessage(content="", tool_calls=[call])])
    assert asked == ([NO_TOOL_NAME], {})


@frameworks
def test_another_model_starts_without_the_conversation_and_says_so(
    claude: _Claude, framework: str
) -> None:
    other = "  > model: anthropic/claude-sonnet-5-6\n"
    _, warned = claude.run(framework, TWO_CALLS.format(first="", second=other))

    assert len(warned) == 1 and warned[0].startswith(MOVED)
    assert _texts(claude.requests[1]) == ["What is my name?"]


def test_each_change_of_agent_is_told_to_the_program() -> None:
    state = ConversationState()

    def turn(agent: str, lane: str) -> dict[str, Any]:
        with state.adapter_turn(agent, lane_identity=lane) as context:
            context.result_state["last"] = lane
            return dict(context.resume_state)

    turn("pydantic", "pydantic:a/t")
    with pytest.warns(UserWarning, match=MOVED):
        assert turn("claude", "claude:a/t") == {}
    # Its own earlier turns are known to it; what was said on the other agent is not.
    with pytest.warns(UserWarning, match=MOVED):
        assert turn("pydantic", "pydantic:a/t") == {"last": "pydantic:a/t"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert turn("pydantic", "pydantic:a/u") == {"last": "pydantic:a/t"}
    state.close()


def test_a_conversation_an_earlier_kedi_saved_goes_on() -> None:
    state = ConversationState()
    with state.adapter_turn("pydantic", lane_identity="pydantic:saved") as context:
        context.result_state["last"] = "then"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with state.adapter_turn("pydantic", lane_identity="pydantic:a/t") as context:
            # Its lane does not tell the tools, so nothing bound to them is replayed.
            assert (context.resume_state, context.tools_changed) == ({"last": "then"}, True)
    state.close()


def test_a_warning_made_an_error_leaves_the_conversation_usable() -> None:
    state = ConversationState()
    with state.adapter_turn("pydantic", lane_identity="pydantic:a/t"):
        pass
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with (
            pytest.raises(UserWarning, match=MOVED),
            state.adapter_turn("claude", lane_identity="claude:a/t"),
        ):
            pytest.fail("the turn ran")  # pragma: no cover
        with state.adapter_turn("pydantic", lane_identity="pydantic:a/t"):
            pass
    state.close()


def test_what_a_call_runs_on_is_named_apart_from_its_tools() -> None:
    adapter = PydanticAdapter(model="test")

    def lane(**profile: Any) -> tuple[str, str]:
        runs_on, _, offered = conversation_lane_identity(
            adapter, AgentProfile(**profile), ()
        ).partition("/")
        return runs_on, offered

    base = lane()
    assert lane(effort="high", settings={"max_tokens": 99}, fallback_models=("other",)) == base
    assert lane(model="test") == base
    assert lane(model="other")[0] != base[0]
    assert lane(settings={"base_url": "http://elsewhere"})[0] != base[0]


def test_a_session_gets_its_instructions_again_when_they_change() -> None:
    def told(before: str | None, now: str | None, *, compacted: bool = False) -> str:
        state = {SESSION_INSTRUCTIONS: session_instructions(before, compacted=compacted)}
        return prompt_in_session(state, "Go on.", now)

    assert told("Be brief.", "Be brief.") == "Go on."
    assert told(None, None) == told(None, "") == told(None, None, compacted=True) == "Go on."
    changed = told("Be brief.", "Be kind.")
    assert changed.startswith("<Instructions>\nThese instructions replace the ones")
    assert changed.endswith("Be kind.\n</Instructions>\n\nGo on.")
    assert "no longer apply" in told("Be brief.", None)
    # A compacted session may have lost them.
    assert "Be brief." in told("Be brief.", "Be brief.", compacted=True)
    # A session kept before Kedi noted its instructions gets them once more.
    assert "Be brief." in prompt_in_session({}, "Go on.", "Be brief.")
