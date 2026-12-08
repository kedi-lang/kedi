"""A direct request is traced exactly once, by whoever can see it.

A direct request (``> adapter:``) is one model request with no agent run. No native agent or
model span exists for it, even where a backend claims Pydantic AI's spans as native (kedi-otel,
kedi-autobench): Kedi traces it itself, with its usage. Without a Kedi telemetry backend, the
adapter's own Pydantic AI instrumentation traces it, as it would an agent run.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter import PydanticAdapter
from kedi.lang import compile_program, parse_program
from tests.telemetry_helpers import RecordingTelemetryBackend, installed_recording_backend
from tests.test_streams import STORY, STORY_SOURCE, _langchain_story, _pydantic_story

PYDANTIC_NATIVE = {"pydantic": frozenset({"run_agent", "chat", "call_tool"})}


def _answer(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"x": "y"})])


@pytest.fixture
def native_exporter() -> Iterator[Any]:
    """Pydantic AI's own spans, from an adapter whose instrumentation is on."""

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    exporter.provider = provider
    yield exporter
    provider.shutdown()


def _instrumented(adapter: PydanticAdapter, exporter: Any) -> PydanticAdapter:
    from pydantic_ai.models.instrumented import InstrumentationSettings

    adapter.instrument = InstrumentationSettings(tracer_provider=exporter.provider)
    return adapter


def _native_chats(exporter: Any) -> list[str]:
    return [span.name for span in exporter.get_finished_spans() if span.name.startswith("chat ")]


def _kedi_spans(backend: RecordingTelemetryBackend, operation: str) -> list[Any]:
    return [span for span in backend.finished_spans if span.operation == operation]


def _run(source: str, adapter: PydanticAdapter, *, mode: str = "direct", **kwargs: Any) -> Any:
    selected = {"adapter": adapter} if mode == "direct" else {"agent": adapter}
    return compile_program(parse_program(source), **selected, **kwargs).run_main()


def test_kedi_traces_a_direct_request_that_a_backend_claims_as_native(
    native_exporter: Any,
) -> None:
    backend = RecordingTelemetryBackend(native_span_owners=PYDANTIC_NATIVE)
    adapter = _instrumented(PydanticAdapter(FunctionModel(_answer)), native_exporter)
    with installed_recording_backend(backend):
        assert _run(">> Fill [x].\n= <x>\n", adapter) == "y"
    (chat,) = _kedi_spans(backend, "chat")
    assert chat.attributes["gen_ai.usage.input_tokens"] > 0
    assert chat.attributes["gen_ai.usage.output_tokens"] > 0
    assert len(_kedi_spans(backend, "run_agent")) == 1
    # Kedi's span is the only one: Pydantic AI's own instrumentation stays off.
    assert _native_chats(native_exporter) == []


def test_kedi_traces_each_streamed_and_plain_direct_request_with_its_usage() -> None:
    backend = RecordingTelemetryBackend(native_span_owners=PYDANTIC_NATIVE)
    calls: dict[str, int] = {}
    pieces: list[str] = []
    with installed_recording_backend(backend):
        _run(STORY_SOURCE, _pydantic_story(calls), runtime_globals={"pieces": pieces})
    assert pieces == STORY and calls == {"stream": 1, "plain": 1}
    chats = _kedi_spans(backend, "chat")
    assert len(chats) == 2
    assert all(chat.attributes["gen_ai.usage.output_tokens"] > 0 for chat in chats)


def test_an_agent_run_keeps_its_native_spans() -> None:
    backend = RecordingTelemetryBackend(native_span_owners=PYDANTIC_NATIVE)
    with installed_recording_backend(backend):
        assert _run(">> Fill [x].\n= <x>\n", PydanticAdapter(FunctionModel(_answer)), mode="agent")
    assert _kedi_spans(backend, "chat") == [] and _kedi_spans(backend, "run_agent") == []


@pytest.mark.parametrize("instrument", [True, False])
def test_without_a_kedi_backend_the_adapters_instrumentation_traces_direct_requests(
    native_exporter: Any, instrument: bool
) -> None:
    calls: dict[str, int] = {}
    adapter = _pydantic_story(calls)
    if instrument:
        _instrumented(adapter, native_exporter)
    else:
        adapter.instrument = False
    _run(STORY_SOURCE, adapter, runtime_globals={"pieces": []})
    assert calls == {"stream": 1, "plain": 1}
    assert len(_native_chats(native_exporter)) == (2 if instrument else 0)


def test_a_direct_chat_span_says_its_mode() -> None:
    backend = RecordingTelemetryBackend()
    with installed_recording_backend(backend):
        _run(">> Fill [x].\n= <x>\n", PydanticAdapter(FunctionModel(_answer)))
    (chat,) = _kedi_spans(backend, "chat")
    (agent,) = _kedi_spans(backend, "run_agent")
    assert chat.attributes["kedi.agent.call.mode"] == agent.attributes["kedi.agent.call.mode"]
    assert chat.attributes["kedi.agent.call.mode"] == "direct"


@pytest.mark.parametrize(
    ("owned", "kedi_chats"),
    [
        # An instrumentor that hooks the model sees direct requests too: Kedi opens no chat span.
        (frozenset({"chat", "direct_chat"}), 0),
        # A backend that does not know `direct_chat` (kedi-otel 0.1.3) keeps Kedi's chat span.
        (frozenset({"chat"}), 2),
    ],
)
def test_a_direct_langchain_request_asks_whether_its_model_span_is_native(
    owned: frozenset[str], kedi_chats: int
) -> None:
    backend = RecordingTelemetryBackend(native_span_owners={"langchain": owned})
    calls: dict[str, int] = {}
    with installed_recording_backend(backend):
        _run(STORY_SOURCE, _langchain_story(calls), runtime_globals={"pieces": []})
    assert calls == {"stream": 1, "plain": 1}
    assert len(_kedi_spans(backend, "chat")) == kedi_chats
    # No agent runs in direct mode, so Kedi's agent span stays.
    assert len(_kedi_spans(backend, "run_agent")) == 2


def test_a_pydantic_direct_request_stays_kedis_even_if_claimed() -> None:
    # Pydantic AI's instrumentation (and Autobench's) only sees agent runs.
    owners = {"pydantic": frozenset({"run_agent", "chat", "call_tool", "direct_chat"})}
    backend = RecordingTelemetryBackend(native_span_owners=owners)
    with installed_recording_backend(backend):
        _run(">> Fill [x].\n= <x>\n", PydanticAdapter(FunctionModel(_answer)))
    assert len(_kedi_spans(backend, "chat")) == 1
