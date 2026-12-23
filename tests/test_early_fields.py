"""``early_fields: enabled``: a template's fields resolve as their values close (#250)."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future
from functools import partial
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.engine import SequentialEngine, ThreadEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program

PRODUCER = ">> The topic is [a: str] and the count is [b: int].\n"
DEPENDENT = ">> Summarize <a> as [s: str].\n"
PROGRAM = PRODUCER + DEPENDENT + "= `(a, b, s)`\n"


def _settings(value: str) -> str:
    return f"> settings:\n  early_fields: {value}\n"


class Throttled(Exception):
    status_code = 429


def _text(messages: list[ModelMessage]) -> str:
    return " ".join(
        str(getattr(part, "content", "")) for message in messages for part in message.parts
    )


class Story:
    """A producer that streams ``a``, then waits until the dependent has run (so it only
    finishes when ``a`` resolved early), and a dependent that summarizes ``a``."""

    def __init__(self, *, wait: bool = True, fail: bool = False, outputs: list[str] | None = None):
        self.dependent_ran = threading.Event()
        self.wait = wait
        self.fail = fail
        self.outputs = outputs or ['"b": 2}']
        self.calls = {"stream": 0, "respond": 0, "producer": 0}
        self.requests: list[str] = []

    async def stream(self, messages: list[ModelMessage], info: AgentInfo):
        self.calls["stream"] += 1
        name = info.output_tools[0].name
        if "Summarize" in _text(messages):
            self.dependent_ran.set()
            yield {0: DeltaToolCall(name=name, json_args='{"s": "ok"}')}
            return
        attempt = self.calls["producer"]
        self.calls["producer"] += 1
        yield {0: DeltaToolCall(name=name, json_args='{"a": "parsers", ')}
        if self.wait and attempt == 0:
            if not await asyncio.to_thread(self.dependent_ran.wait, 5):
                raise AssertionError("The dependent did not start before the answer ended")
        if self.fail:
            raise Throttled("busy")
        yield {0: DeltaToolCall(json_args=self.outputs[min(attempt, len(self.outputs) - 1)])}

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls["respond"] += 1
        # What reaches the model, without timestamps and ids.
        self.requests.append(
            repr(
                [
                    (
                        getattr(message, "instructions", None),
                        [
                            (type(part).__name__, getattr(part, "content", None))
                            for part in message.parts
                        ],
                    )
                    for message in messages
                ]
            )
        )
        name = info.output_tools[0].name
        if "Summarize" in _text(messages):
            return ModelResponse(parts=[ToolCallPart(name, {"s": "ok"})])
        return ModelResponse(parts=[ToolCallPart(name, {"a": "parsers", "b": 2})])

    def adapter(self) -> PydanticAdapter:
        return PydanticAdapter(FunctionModel(self.respond, stream_function=self.stream))


def _run(source: str, story: Story, *, direct: bool = False, **options: Any) -> Any:
    mode = {"adapter" if direct else "agent": story.adapter()}
    return compile_program(parse_program(source), **mode, **options).run_main()


@pytest.mark.parametrize("direct", [False, True], ids=["agent", "direct"])
def test_a_call_that_needs_a_finished_field_starts_before_the_answer_ends(direct: bool) -> None:
    story = Story()
    assert _run(_settings("enabled") + PROGRAM, story, direct=direct) == ("parsers", 2, "ok")
    assert story.calls["respond"] == 0


@pytest.mark.parametrize("settings", ["", _settings("disabled")], ids=["unset", "disabled"])
def test_without_the_setting_nothing_streams_and_the_requests_are_the_same(settings: str) -> None:
    plain, story = Story(wait=False), Story(wait=False)
    assert _run(PROGRAM, plain) == _run(settings + PROGRAM, story) == ("parsers", 2, "ok")
    assert story.calls == plain.calls == {"stream": 0, "respond": 2, "producer": 0}
    assert story.requests == plain.requests


def test_a_worker_that_reads_an_early_field_lets_its_call_run() -> None:
    class Topic(Story):
        def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert not info.output_tools
            return ModelResponse(parts=[TextPart("first")])

    source = (
        "[x] << First\n"
        ">> After <x> the topic is [a: str] and the count is [b: int].\n"
        "[seen: list[str]] = `[]`\n"
        "> loop [i]: `range(1)`:\n"
        "  [z] = <i>\n"
        "> map:\n"
        "  `seen.append(a)`\n"
        "= `seen`\n"
    )
    result: Future[Any] = Future()
    engine = ThreadEngine(1)
    run = partial(_run, _settings("enabled") + source, Topic(wait=False), engine=engine)
    threading.Thread(target=lambda: result.set_result(run()), daemon=True).start()
    assert result.result(timeout=10) == ["parsers"]
    engine.shutdown()


def test_a_conversation_keeps_its_ordinary_requests() -> None:
    story = Story(wait=False)
    source = "> history: enabled\n" + _settings("enabled") + PROGRAM
    assert _run(source, story) == ("parsers", 2, "ok")
    assert story.calls["stream"] == 0


def test_the_sequential_engine_keeps_its_ordinary_requests() -> None:
    story = Story(wait=False)
    assert _run(_settings("enabled") + PROGRAM, story, engine=SequentialEngine()) == (
        "parsers",
        2,
        "ok",
    )
    assert story.calls["stream"] == 0


def test_an_adapter_that_does_not_stream_fields_resolves_them_at_the_end() -> None:
    from tests.mock_adapter import MockAdapter

    source = _settings("enabled") + ">> The topic is [a: str].\n= <a>\n"
    assert isinstance(_run_mock(source, MockAdapter(default_model="mock")), str)


def _run_mock(source: str, adapter: Any) -> Any:
    return compile_program(parse_program(source), agent=adapter).run_main()


def test_a_failure_after_an_early_field_is_not_retried_and_fails_the_other_fields() -> None:
    story = Story(fail=True)
    with pytest.raises(KediExecutionError) as raised:
        _run(_settings("enabled") + PROGRAM, story)
    assert "after its first chunk: busy" in str(raised.value)
    # The dependent ran on the early field; the producer was not asked again.
    assert story.dependent_ran.is_set()
    assert story.calls["producer"] == 1


def test_a_correction_keeps_the_field_that_resolved_early() -> None:
    """The first answer's count is invalid; the correction also changes the topic, which had
    resolved early. The value keeps the early topic, which the dependent already used."""

    story = Story(outputs=['"b": "many"}', '"b": 3}'])
    story_outputs = ['{"a": "parsers", ', '{"a": "changed", ']

    original = story.stream

    async def stream(messages: list[ModelMessage], info: AgentInfo):
        if "Summarize" in _text(messages) or story.calls["producer"] == 0:
            async for item in original(messages, info):
                yield item
            return
        story.calls["stream"] += 1
        story.calls["producer"] += 1
        name = info.output_tools[0].name
        yield {0: DeltaToolCall(name=name, json_args=story_outputs[1])}
        yield {0: DeltaToolCall(json_args='"b": 3}')}

    adapter = PydanticAdapter(FunctionModel(story.respond, stream_function=stream))
    result = compile_program(
        parse_program(_settings("enabled") + PROGRAM), agent=adapter
    ).run_main()
    assert result == ("parsers", 3, "ok")
    assert story.calls["producer"] == 2


def test_the_setting_is_enabled_or_disabled() -> None:
    from kedi.agent_profile import AgentProfile

    with pytest.raises(KediExecutionError, match="settings.early_fields: expected a boolean"):
        _run(_settings("`3`") + PROGRAM, Story(wait=False))
    with pytest.raises(TypeError, match="early_fields must be enabled or disabled"):
        AgentProfile(settings={"early_fields": 3})


def test_python_that_reads_an_early_field_runs_in_an_interactive_session() -> None:
    """An interactive session derives Python values from promises; the early field resolves
    off the adapter's event loop, so the Python block reading it runs and the dependent starts
    before the answer ends."""

    import kedi

    story = Story()
    session = kedi.interactive(agent=story.adapter())
    try:
        session.execute(
            _settings("enabled")
            + PRODUCER
            + "[upper] = `a.upper()`\n"
            + ">> Summarize <upper> as [s: str].\n"
        )
        assert (session.value("upper"), session.value("b"), session.value("s")) == (
            "PARSERS",
            2,
            "ok",
        )
    finally:
        session.close()


def test_an_at_capture_never_resolves_early_in_direct_mode() -> None:
    """In direct mode the answer holds the captured call's arguments; the field holds the
    call's result, which only the end of the call gives."""

    async def stream(messages: list[ModelMessage], info: AgentInfo):
        name = info.output_tools[0].name
        yield {0: DeltaToolCall(name=name, json_args='{"r": {"path": "parser.py"}, ')}
        yield {0: DeltaToolCall(json_args='"note": "checked"}')}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("streams")

    source = (
        "@inspect(path: str) -> str:\n    = It drops comments.\n> approval: allow\n> use: inspect\n"
        + _settings("enabled")
        + ">> Inspect the parser: [r @inspect], and say [note: str].\n= `(r, note)`\n"
    )
    adapter = PydanticAdapter(FunctionModel(respond, stream_function=stream))
    result = compile_program(parse_program(source), adapter=adapter).run_main()
    assert result == ("It drops comments.", "checked")
