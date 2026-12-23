"""How each framework asks Claude for a typed answer, read from the requests' bodies.

Claude's native structured output cannot carry a map: Anthropic's SDK closes every object of a
schema, so ``dict[str, int]`` becomes an empty object and the model answers ``{}``. The Claude
models since 5.5, Haiku apart, refuse a forced tool choice.
"""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from kedi.agent_adapter.registry import build_adapter
from kedi.lang import compile_program, parse_program

HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-6"
NUMBER = ">> The number of apples is [n: int].\n= `n`\n"
MAP = ">> The prices are [n: dict[str, int]].\n= `n`\n"
TOOL = "@look(x: str) -> str:\n  > tool:\n      risk: read_only\n  = <x>\n> use: look\n"


class Claude:
    """Answers every request sent to Anthropic: 7, or the map ``{"a": 1}`` through the tool."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.bodies: list[dict[str, Any]] = []
        monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")

        async def send(_: Any, request: httpx2.Request, **__: Any) -> httpx2.Response:
            body = json.loads(request.content)
            self.bodies.append(body)
            message = self._message(body)
            if not body.get("stream"):
                return httpx2.Response(200, json=message, request=request)
            headers = {"content-type": "text/event-stream"}
            content = self._events(message)
            return httpx2.Response(200, content=content, headers=headers, request=request)

        monkeypatch.setattr(httpx2.AsyncClient, "send", send)

    @staticmethod
    def _message(body: dict[str, Any]) -> dict[str, Any]:
        if (body.get("output_config") or {}).get("format"):
            block: dict[str, Any] = {"type": "text", "text": '{"n": 7}'}
        else:
            tool = body["tools"][-1]
            value = 7 if tool["input_schema"]["properties"]["n"]["type"] == "integer" else {"a": 1}
            block = {"type": "tool_use", "id": "t1", "name": tool["name"], "input": {"n": value}}
        return {
            "id": "m1",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [block],
            "stop_reason": "tool_use" if block["type"] == "tool_use" else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 5},
        }

    @staticmethod
    def _events(message: dict[str, Any]) -> bytes:
        block = message["content"][0]
        if block["type"] == "text":
            start, delta = {**block, "text": ""}, {"type": "text_delta", "text": block["text"]}
        else:
            start = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events = [
            {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}},
            {"type": "content_block_start", "index": 0, "content_block": start},
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
            {"type": "message_stop"},
        ]
        return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()

    def run(self, source: str, framework: str, model: str, mode: str) -> tuple[Any, str, Any]:
        """The program's result, and how its one request asked for the answer: by the ``schema``
        of the native output or by the ``tool``, with the tool choice."""
        adapter: dict[str, Any] = {mode: build_adapter(framework, f"anthropic/{model}")}
        result = compile_program(parse_program(source), **adapter).run_main()
        (body,) = self.bodies
        native = bool((body.get("output_config") or {}).get("format"))
        return result, "schema" if native else "tool", body.get("tool_choice")


@pytest.mark.parametrize("model", [HAIKU, SONNET])
@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
@pytest.mark.parametrize(
    ("source", "mode"), [(NUMBER, "agent"), (TOOL + NUMBER, "agent"), (NUMBER, "adapter")]
)
def test_an_answer_without_a_map_is_asked_through_the_native_output(
    monkeypatch: pytest.MonkeyPatch, framework: str, model: str, source: str, mode: str
) -> None:
    asked = Claude(monkeypatch).run(source, framework, model, mode)

    assert asked[:2] == (7, "schema")
    assert asked[2] in (None, {"type": "auto"})  # the agent's other tools stay the model's choice


@pytest.mark.parametrize(
    ("framework", "model", "mode"),
    [
        ("pydantic", HAIKU, "agent"),
        ("pydantic", HAIKU, "adapter"),
        ("pydantic", SONNET, "agent"),
        ("pydantic", SONNET, "adapter"),
        ("langchain", HAIKU, "agent"),
        ("langchain", HAIKU, "adapter"),
        ("langchain", SONNET, "adapter"),
    ],
)
def test_a_map_is_asked_through_the_tool_and_arrives_whole(
    monkeypatch: pytest.MonkeyPatch, framework: str, model: str, mode: str
) -> None:
    result, through, choice = Claude(monkeypatch).run(MAP, framework, model, mode)

    assert (result, through) == ({"a": 1}, "tool")
    assert model == HAIKU or choice in (None, {"type": "auto"})  # the others refuse a forced one
