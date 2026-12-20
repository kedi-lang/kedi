"""The private durability hook (#119): every model request and tool call passes it, in direct and
agent mode, on Pydantic AI and LangChain, and a run reports its start and end. The hook's shape
is not decided; these tests pin only what a durable-execution package needs from core."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import kedi
from kedi import _durability
from kedi.agent_adapter.adapters.langchain import LangChainAdapter
from kedi.agent_adapter.adapters.pydantic import PydanticAdapter
from kedi.lang import compile_program, parse_program

PROGRAM = "> use: lookup\n[a] << Say hi\n[w] << Weather in Ankara?\n= <a> / <w>\n"
DIRECT = "[a] << Say hi\n[b] << Name a fruit after <a>\n= <a> / <b>\n"


@kedi.tool(risk="read_only")
def lookup(city: str) -> str:
    """Look up the weather."""
    return f"{city}: sunny"


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    def run_started(self, runtime: Any) -> None:
        self.events.append(("started", runtime))

    def run_finished(self, runtime: Any, error: BaseException | None) -> None:
        self.events.append(("finished", runtime, error))

    async def model_request(self, request: _durability._ModelRequest, send: Any) -> Any:
        self.events.append(("model", request))
        return await send()

    def model_request_sync(self, request: _durability._ModelRequest, send: Any) -> Any:
        self.events.append(("model_sync", request))
        return send()

    async def tool_call(self, call: _durability._ToolCall, send: Any) -> Any:
        self.events.append(("tool", call))
        return await send()

    def tool_call_sync(self, call: _durability._ToolCall, send: Any) -> Any:
        self.events.append(("tool_sync", call))
        return send()

    def of(self, kind: str) -> list[Any]:
        return [event[1] for event in self.events if event[0] == kind]


@pytest.fixture
def hook() -> Any:
    recorder = Recorder()
    _durability._install(recorder)
    try:
        yield recorder
    finally:
        _durability._uninstall()


def _labels(frames: tuple[Any, ...]) -> list[str]:
    return [frame.label for frame in frames]


def scripted_pydantic() -> FunctionModel:
    def model(messages: Any, info: Any) -> ModelResponse:
        tool_return = any(p.part_kind == "tool-return" for m in messages for p in m.parts)
        text = " ".join(
            str(p.content) for m in messages for p in m.parts if p.part_kind == "user-prompt"
        )
        if "Weather" in text and not tool_return:
            return ModelResponse(parts=[ToolCallPart("lookup", {"city": "Ankara"})])
        answer = "sunny" if "Weather" in text else "fig" if "fruit" in text else "hi"
        if info.output_tools:
            tool = info.output_tools[0]
            key = "response" if "response" in str(tool.parameters_json_schema) else "value"
            return ModelResponse(parts=[ToolCallPart(tool.name, {key: answer})])
        return ModelResponse(parts=[TextPart(answer)])

    return FunctionModel(model)


class ScriptedChat(BaseChatModel):
    names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChat":
        return ScriptedChat(names=[getattr(t, "name", "?") for t in tools])

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> Any:
        last = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        text = str(messages[last].content)
        tool_return = any(isinstance(m, ToolMessage) for m in messages[last + 1 :])
        if "Weather" in text and not tool_return:
            reply = AIMessage(
                "", tool_calls=[{"name": "lookup", "args": {"city": "Ankara"}, "id": "c1"}]
            )
        else:
            reply = AIMessage("sunny" if "Weather" in text else "fig" if "fruit" in text else "hi")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def run(source: str, adapter: Any, *, agent: bool) -> Any:
    program = parse_program(source)
    kwargs = {"agent": adapter} if agent else {"adapter": adapter}
    return compile_program(program, runtime_globals={"lookup": lookup}, **kwargs).run_main()


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
def test_agent_mode_requests_and_tool_calls_pass_the_hook(hook: Recorder, framework: str) -> None:
    adapter = (
        PydanticAdapter(scripted_pydantic())
        if framework == "pydantic"
        else LangChainAdapter(ScriptedChat())
    )
    assert run(PROGRAM, adapter, agent=True) == "hi / sunny"
    requests = hook.of("model")
    assert {r.adapter for r in requests} == {framework} and {r.mode for r in requests} == {"agent"}
    assert len(requests) == 3  # hi, the tool call, the final answer
    assert any("raw invoke w" in label for label in _labels(requests[-1].frames))
    [call] = hook.of("tool")
    assert (call.adapter, call.name, call.args, call.risk) == (
        framework,
        "lookup",
        {"city": "Ankara"},
        "read_only",
    )
    assert call.call_id and any("raw invoke w" in label for label in _labels(call.frames))
    started, finished = hook.events[0], hook.events[-1]
    assert started[0] == "started" and finished[0] == "finished" and finished[2] is None


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
def test_direct_mode_requests_pass_the_hook(hook: Recorder, framework: str) -> None:
    adapter = (
        PydanticAdapter(scripted_pydantic())
        if framework == "pydantic"
        else LangChainAdapter(ScriptedChat())
    )
    assert run(DIRECT, adapter, agent=False) == "hi / fig"
    requests = hook.of("model")
    assert [(r.adapter, r.mode, r.streamed) for r in requests] == [(framework, "direct", False)] * 2
    assert any("raw invoke b" in label for label in _labels(requests[-1].frames))
    assert "messages" in requests[-1].payload


def test_the_hook_can_answer_without_sending(hook: Recorder) -> None:
    sent: list[int] = []

    def model(messages: Any, info: Any) -> ModelResponse:
        sent.append(1)
        return ModelResponse(parts=[TextPart("live")])

    async def replay(request: _durability._ModelRequest, send: Any) -> Any:
        return ModelResponse(parts=[TextPart("recorded")])

    hook.model_request = replay  # type: ignore[method-assign]
    assert (
        run("[a] << Say hi\n= <a>\n", PydanticAdapter(FunctionModel(model)), agent=False)
        == "recorded"
    )
    assert sent == []


def test_a_failing_run_reports_its_error(hook: Recorder) -> None:
    def model(messages: Any, info: Any) -> ModelResponse:
        raise RuntimeError("provider down")

    with pytest.raises(Exception, match="provider down"):
        run("[a] << Say hi\n= <a>\n", PydanticAdapter(FunctionModel(model)), agent=False)
    kind, _, error = hook.events[-1]
    assert kind == "finished" and "provider down" in str(error)


def test_without_a_hook_nothing_changes() -> None:
    assert _durability._active() is None
    assert run(DIRECT, PydanticAdapter(scripted_pydantic()), agent=False) == "hi / fig"
    assert _durability._frames() == ()


def test_langchain_sync_middleware_calls_pass_the_hook(hook: Recorder) -> None:
    from kedi.agent_adapter.adapters.langchain.durability import KediDurabilityMiddleware

    middleware = KediDurabilityMiddleware(hook, lambda name: "mutating")

    class Request:
        messages = [HumanMessage("hi")]
        tool_call = {"name": "save", "args": {"x": 1}, "id": "t1"}

    assert middleware.wrap_model_call(Request(), lambda request: "answer") == "answer"
    assert middleware.wrap_tool_call(Request(), lambda request: "saved") == "saved"
    [request] = hook.of("model_sync")
    [call] = hook.of("tool_sync")
    assert request.payload["request"] is not None
    assert (call.name, call.risk, call.call_id) == ("save", "mutating", "t1")


def test_without_a_hook_runs_get_no_durability_layer() -> None:
    from kedi.agent_adapter.adapters.langchain.durability import KediDurabilityMiddleware

    adapter = LangChainAdapter(ScriptedChat())
    middleware = adapter._middleware_for_run(ScriptedChat(), [])
    assert not any(isinstance(item, KediDurabilityMiddleware) for item in middleware)
