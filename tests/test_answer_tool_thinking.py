"""Claude's thinking is not replayed in a request that offers another answer tool (#514).

Anthropic binds a thinking block to the tools of the request that made it. Kedi asks Claude for
some typed answers through a tool whose schema is the answer's: a map on every model, and any
type on a model the framework does not know. The endpoint here runs in the process. It refuses,
as the API does, a block replayed with other tools, another system prompt or other messages.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.engine import SequentialEngine
from kedi.lang import compile_program, parse_program

KNOWN = "anthropic:claude-opus-5-6"
UNKNOWN = "anthropic:claude-nova-7"
ADAPTERS = {"pydantic": PydanticAdapter, "langchain": LangChainAdapter}

TEXT = "[w] << Say it."
NUMBER = "[n: int] << How many?"
LIST = "[l: list[int]] << List them."
MAP = "[d: dict[str, int]] << Count them."


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        marks = {"cache_control", "eager_input_streaming"}
        return {key: _plain(item) for key, item in value.items() if key not in marks}
    return [_plain(item) for item in value] if isinstance(value, list) else value


def _blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message["content"]
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def _bound_to(body: dict[str, Any], upto: int | None = None) -> str:
    """What thinking made after ``body``'s first ``upto`` messages is bound to."""

    system = body.get("system") or []
    text = system if isinstance(system, str) else "".join(part["text"] for part in system)
    messages = [[each["role"], _plain(_blocks(each))] for each in body["messages"][:upto]]
    bound = [text, _plain(body.get("tools") or []), messages]
    return sha256(json.dumps(bound, sort_keys=True).encode()).hexdigest()


def _answer(schema: dict[str, Any]) -> Any:
    if schema.get("type") == "object":
        return {name: _answer(each) for name, each in schema.get("properties", {}).items()}
    return {"integer": 1, "array": [1, 2]}.get(schema.get("type", ""), "noted")


def _reply(body: dict[str, Any], number: int) -> tuple[list[dict[str, Any]], str]:
    thinking = {"type": "thinking", "thinking": "considering", "signature": _bound_to(body)}
    tool = next((each for each in body.get("tools") or [] if each["name"] == "final_result"), None)
    if tool is not None:
        call = {"type": "tool_use", "id": f"toolu_{number}", "name": tool["name"]}
        return [thinking, {**call, "input": _answer(tool["input_schema"])}], "tool_use"
    asked = (body.get("output_config") or {}).get("format")
    text = json.dumps(_answer(asked["schema"])) if asked else "noted"
    return [thinking, {"type": "text", "text": text}], "end_turn"


def _events(message: dict[str, Any]) -> list[dict[str, Any]]:
    empty: dict[str, Any] = {"content": [], "stop_reason": None}
    events: list[dict[str, Any]] = [{"type": "message_start", "message": {**message, **empty}}]
    for index, block in enumerate(message["content"]):
        if block["type"] == "thinking":
            start = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": block["thinking"]},
                {"type": "signature_delta", "signature": block["signature"]},
            ]
        elif block["type"] == "text":
            start = {"type": "text", "text": ""}
            deltas = [{"type": "text_delta", "text": block["text"]}]
        else:
            start = {**block, "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events += [{"type": "content_block_delta", "index": index, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": index})
    stopped = {"stop_reason": message["stop_reason"], "stop_sequence": None}
    events.append({"type": "message_delta", "delta": stopped, "usage": {"output_tokens": 5}})
    return [*events, {"type": "message_stop"}]


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """The requests that reach the endpoint."""

    bodies: list[dict[str, Any]] = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            bodies.append(body)
            if any(
                block["type"] == "thinking" and block["signature"] != _bound_to(body, index)
                for index, message in enumerate(body["messages"])
                for block in _blocks(message)
            ):
                error = {"type": "invalid_request_error", "message": "Invalid `signature`"}
                self._send(400, "application/json", json.dumps({"type": "error", "error": error}))
                return
            content, stop_reason = _reply(body, len(bodies))
            message = {
                "id": f"msg_{len(bodies)}",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": content,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
            if body.get("stream"):
                events = (
                    f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in _events(message)
                )
                self._send(200, "text/event-stream", "".join(events))
            else:
                self._send(200, "application/json", json.dumps(message))

        def _send(self, status: int, kind: str, text: str) -> None:
            self.send_response(status)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(text.encode())))
            self.end_headers()
            self.wfile.write(text.encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    yield bodies
    server.shutdown()
    server.server_close()


def _run(adapter: str, model: str, turns: list[tuple[str, str]], *, tools: bool) -> None:
    """Run each turn, a mode (``agent`` or ``adapter``) and its template, in one conversation.
    With ``tools``, an agent turn has those of ``> artifacts:``."""

    modes = {
        "agent": f"> agent: {adapter}\n  > artifacts:\n      enabled: {str(tools).lower()}",
        "adapter": f"> adapter: {adapter}",
    }
    procedures = [
        f"@turn{index}():\n  {modes[mode]}\n  {template}\n  = done\n"
        for index, (mode, template) in enumerate(turns)
    ]
    calls = [f"[done{index}] = <turn{index}()>" for index in range(len(turns))]
    source = "\n".join(["> history: enabled\n", *procedures, *calls, "= done", ""])
    agent = ADAPTERS[adapter](model=model)
    compile_program(parse_program(source), agent=agent, engine=SequentialEngine()).run_main()


def _replayed(body: dict[str, Any]) -> int:
    return sum(b["type"] == "thinking" for message in body["messages"] for b in _blocks(message))


@pytest.mark.parametrize("tools", [True, False])
@pytest.mark.parametrize(
    ("adapter", "model", "templates"),
    [
        ("pydantic", KNOWN, [NUMBER, MAP, NUMBER]),
        ("pydantic", KNOWN, [MAP, TEXT, MAP]),
        ("pydantic", UNKNOWN, [NUMBER, LIST, TEXT, NUMBER]),
        ("langchain", UNKNOWN, [NUMBER, LIST, TEXT, NUMBER]),
    ],
)
def test_turns_with_different_answer_tools_go_through(
    adapter: str, model: str, templates: list[str], tools: bool, requests: list[dict[str, Any]]
) -> None:
    _run(adapter, model, [("agent", each) for each in templates], tools=tools)

    assert len(requests) == len(templates)
    assert [_replayed(body) for body in requests] == [0] * len(templates)


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("modes", [("agent", "adapter", "agent"), ("adapter", "agent", "adapter")])
@pytest.mark.parametrize("typed", [NUMBER, LIST])
def test_agent_and_direct_turns_of_one_conversation_go_through(
    adapter: str, modes: tuple[str, ...], typed: str, requests: list[dict[str, Any]]
) -> None:
    templates = [TEXT if mode == "agent" else typed for mode in modes]

    _run(adapter, UNKNOWN, list(zip(modes, templates, strict=True)), tools=False)

    assert len(requests) == 3


@pytest.mark.parametrize(("adapter", "model"), [("pydantic", KNOWN), ("langchain", UNKNOWN)])
def test_turns_with_the_same_answer_tool_keep_their_thinking(
    adapter: str, model: str, requests: list[dict[str, Any]]
) -> None:
    typed = MAP if model == KNOWN else NUMBER

    _run(adapter, model, [("agent", typed)] * 3, tools=True)

    assert [_replayed(body) for body in requests] == [0, 1, 2]


def test_a_langchain_prompt_says_what_its_request_offers_claude_only() -> None:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from kedi.agent_adapter.adapters.langchain.structured import answer_tool_digest

    fake = FakeListChatModel(responses=["ok"])

    assert answer_tool_digest(fake, [], schema={"type": "object"}, tools=[]) is None
