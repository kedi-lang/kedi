"""The private durability hook (#119): every model request and tool call passes it, in direct and
agent mode, on Pydantic AI and LangChain, and a run reports its start and end. The hook's shape
is not decided; these tests pin only what a durable-execution package needs from core."""

from __future__ import annotations

import asyncio
import inspect
import pickle
from contextlib import contextmanager, nullcontext
from threading import Event
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai import FunctionToolset
from pydantic_ai.capabilities import Toolset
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
        self.places: list[_durability._ArtifactPlace] = []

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

    def python(self, run: _durability._PythonRun, execute: Any) -> Any:
        self.events.append(("python", run))
        return execute()

    def text(self, text: _durability._Text, make: Any) -> Any:
        self.events.append(("text", text))
        return make()

    def approval(self, call: _durability._Approval, decide: Any) -> Any:
        self.events.append(("approval", call))
        return decide()

    async def approval_async(self, call: _durability._Approval, decide: Any) -> Any:
        self.events.append(("approval", call))
        return await decide()

    def hook_event(self, event: _durability._HookEvent, run: Any) -> Any:
        self.events.append(("hook_event", event))
        return run()

    async def hook_event_async(self, event: _durability._HookEvent, run: Any) -> Any:
        self.events.append(("hook_event", event))
        return await run()

    async def harness_turn(self, turn: _durability._Turn, run: Any) -> Any:
        record = await run()
        self.events.append(("turn", turn, record))
        return record

    def harness_turn_sync(self, turn: _durability._Turn, run: Any) -> Any:
        record = run()
        self.events.append(("turn", turn, record))
        return record

    async def turn_work(self, notes: _durability._TurnNotes) -> None:
        self.events.append(("turn_work", notes.work))

    async def harness_tool(self, call: _durability._TurnCall, run: Any) -> Any:
        self.events.append(("harness_tool", call))
        return await run()

    def harness_tool_sync(self, call: _durability._TurnCall, run: Any) -> Any:
        self.events.append(("harness_tool", call))
        return run()

    def artifact_inventory(self, artifacts: Any) -> _durability._ArtifactPlace | None:
        return self.places.pop(0) if self.places else None

    def turn_step(self, step: _durability._TurnStep, run: Any) -> Any:
        self.events.append(("turn_step", step))
        return run()

    async def turn_step_async(self, step: _durability._TurnStep, run: Any) -> Any:
        self.events.append(("turn_step", step))
        return await run()

    def writes_back(self) -> None: ...

    def assigned(self, owner: dict[str, Any], name: str, previous: Any) -> None: ...

    def binding(self, frames: Any) -> Any:
        return nullcontext()

    def requested(self, future: Any) -> None:
        self.events.append(("requested", future))

    def waits(self) -> Any:
        return nullcontext()

    def bodies(self, frames: Any) -> Any:
        self.events.append(("bodies", frames))
        return None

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
    temperature: float = 0.0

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
    # Each request names the model the run was started on.
    assert {r.model for r in requests} == {
        "function:function:model:" if framework == "pydantic" else "ScriptedChat"
    }
    [call] = hook.of("tool")
    assert (call.adapter, call.name, call.args, call.risk) == (
        framework,
        "lookup",
        {"city": "Ankara"},
        "read_only",
    )
    assert call.call_id and any("raw invoke w" in label for label in _labels(call.frames))
    assert call.procedure is False  # a Python function
    assert inspect.unwrap(call.fn) is inspect.unwrap(lookup)
    started, finished = hook.events[0], hook.events[-1]
    assert started[0] == "started" and finished[0] == "finished" and finished[2] is None


def test_a_tool_that_only_names_another_one_does_not_pass_the_hook(hook: Recorder) -> None:
    # Pydantic AI offers the tools of a less trusted capability through one tool that names them.
    def model(messages: Any, info: Any) -> ModelResponse:
        if any(p.part_kind == "tool-return" for m in messages for p in m.parts):
            return ModelResponse(parts=[TextPart("sent")])
        [gate] = [tool for tool in info.function_tools if tool.name.startswith("call_")]
        args = {"tool_name": "send", "args_json": '{"to": "bob"}'}
        return ModelResponse(parts=[ToolCallPart(gate.name, args)])

    def send(to: str) -> str:
        return f"sent to {to}"

    capability = Toolset(FunctionToolset([send]), id="less").with_authority("user")
    adapter = PydanticAdapter(FunctionModel(model), capabilities=[capability])
    source = "> approval: allow\n[a] << Tell bob\n= <a>\n"
    assert run(source, adapter, agent=True) == "sent"
    calls = hook.of("tool")  # it asks for its approval, and then runs
    assert [(call.name, call.args, call.settled) for call in calls] == [
        ("send", {"to": "bob"}, settled) for settled in (False, True)
    ]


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
    assert {r.model for r in requests} == {
        "function:function:model:" if framework == "pydantic" else "ScriptedChat"
    }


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
    from types import SimpleNamespace

    from kedi.agent_adapter.adapters.langchain.durability import KediDurabilityMiddleware

    spec = SimpleNamespace(risk="mutating", proc=None, fn=print)
    asked = {"settings": {"temperature": 0.2}, "effort": None}
    middleware = KediDurabilityMiddleware(hook, lambda name: spec, "a/model", asked)  # type: ignore[arg-type]

    class Request:
        messages = [HumanMessage("hi")]
        tool_call = {"name": "save", "args": {"x": 1}, "id": "t1"}

    assert middleware.wrap_model_call(Request(), lambda request: "answer") == "answer"
    assert middleware.wrap_tool_call(Request(), lambda request: "saved") == "saved"
    [request] = hook.of("model_sync")
    [call] = hook.of("tool_sync")
    assert request.payload["request"] is not None
    assert (request.model, request.payload["settings"]) == ("a/model", {"temperature": 0.2})
    assert (call.name, call.risk, call.call_id, call.procedure) == ("save", "mutating", "t1", False)
    assert call.fn is print


def test_without_a_hook_runs_get_no_durability_layer() -> None:
    from kedi.agent_adapter.adapters.langchain.durability import KediDurabilityMiddleware

    adapter = LangChainAdapter(ScriptedChat())
    middleware = adapter._middleware_for_run(ScriptedChat(), [])
    assert not any(isinstance(item, KediDurabilityMiddleware) for item in middleware)


TOOLS = """~Forecast(summary: str, rain: bool)

@get_weather(city: str, day: str) -> Forecast:
  > tool:
      risk: read_only
  = `Forecast(summary=f"{city} {day}: showers", rain=True)`

"""


def test_direct_mode_tool_captures_pass_the_hook(hook: Recorder) -> None:
    def respond(messages: Any, info: Any) -> ModelResponse:
        answer = {"weather": {"city": "Ankara", "day": "Friday"}, "plan": "Umbrella"}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    source = TOOLS + (
        "> use: get_weather\n"
        ">> Ada lands in Ankara on Friday. The forecast is [weather @get_weather]; plan [plan].\n"
        "= `(weather.summary, plan)`\n"
    )
    program = compile_program(
        parse_program(source), adapter=PydanticAdapter(FunctionModel(respond))
    )
    assert program.run_main() == ("Ankara Friday: showers", "Umbrella")
    [call] = hook.of("tool")
    assert (call.mode, call.name, call.risk, call.call_id) == (
        "direct",
        "get_weather",
        "read_only",
        None,
    )
    assert call.args == {"city": "Ankara", "day": "Friday"}


def test_a_decision_request_passes_the_hook(hook: Recorder) -> None:
    from kedi.agent_adapter.pydantic_decisions import PydanticDecisionClient

    class Decider:
        system = "cloudflare"
        model_name = "decider"

        async def decide(self, request: Any, settings: Any) -> str:
            return f"decided {request}"

    client = PydanticDecisionClient(Decider())  # type: ignore[arg-type]
    assert asyncio.run(client._decide("q")) == "decided q"  # type: ignore[arg-type]
    [request] = hook.of("model")
    assert (request.adapter, request.mode, request.payload, request.model) == (
        "pydantic",
        "decision",
        {"request": "q"},
        "cloudflare:decider",
    )
    _durability._uninstall()
    assert asyncio.run(client._decide("q")) == "decided q"  # type: ignore[arg-type]


def test_the_durable_model_refuses_streams_and_wraps_once(hook: Recorder) -> None:
    from pydantic_ai.models import ModelRequestParameters

    from kedi.agent_adapter.adapters.pydantic.budget import BudgetedModel, budget_model
    from kedi.agent_adapter.adapters.pydantic.durability import (
        DurableModel,
        KediDurabilityCapability,
    )
    from kedi.run_budget import RunBudget, run_budget_scope

    capability = KediDurabilityCapability(hook, lambda name: None, "a:model")
    durable = capability.get_wrapper_model(scripted_pydantic())
    assert isinstance(durable, DurableModel) and capability.get_wrapper_model(durable) is None

    async def stream() -> None:
        async with durable.request_stream([], None, ModelRequestParameters()):
            pass  # pragma: no cover - the stream is refused before it opens

    with pytest.raises(NotImplementedError, match="streamed agent request"):
        asyncio.run(stream())
    # Under a budget, admission wraps the durable model from outside, once.
    with run_budget_scope(RunBudget(request_limit=5)):
        for inner in (durable, DurableModel(BudgetedModel(scripted_pydantic()), hook, "a:model")):
            prepared = budget_model(inner)
            assert isinstance(prepared, BudgetedModel) and isinstance(
                prepared.wrapped, DurableModel
            )
            assert not isinstance(prepared.wrapped.wrapped, BudgetedModel)
            assert prepared.wrapped.asked == "a:model"


class Replaying(Recorder):
    """Records responses on the first run and answers from them, without sending, on the next."""

    def __init__(self) -> None:
        super().__init__()
        self.cache: dict[int, Any] = {}
        self.replay = False
        self.sent = 0

    async def model_request(self, request: _durability._ModelRequest, send: Any) -> Any:
        index = len(self.of("model"))
        self.events.append(("model", request))
        if self.replay and index in self.cache:
            return self.cache[index]
        self.sent += 1
        self.cache[index] = await send()
        return self.cache[index]


BUDGET = "> budget:\n    request_limit: 2\n[a] << Say hi\n[b] << Name a fruit after <a>\n[c] << Name a fruit after <b>\n= <c>\n"


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
@pytest.mark.parametrize("agent", [False, True])
def test_a_replayed_request_is_still_admitted_against_the_budget(
    framework: str, agent: bool
) -> None:
    """P1 test 5: replaying a run's requests does not reset its request budget."""
    from kedi.run_budget import RunBudgetExceeded

    replaying = Replaying()
    _durability._install(replaying)
    try:
        for replay in (False, True):
            replaying.replay, replaying.sent, replaying.events = replay, 0, []
            adapter = (
                PydanticAdapter(scripted_pydantic())
                if framework == "pydantic"
                else LangChainAdapter(ScriptedChat())
            )
            with pytest.raises(Exception) as info:
                run(BUDGET, adapter, agent=agent)
            assert isinstance(info.value, RunBudgetExceeded) or "RunBudgetExceeded" in str(
                info.value
            )
            assert replaying.sent == (0 if replay else 2)
    finally:
        _durability._uninstall()


PYTHON_BODY = """[items: list[str]] = `['a', 'b']`
[out: list[str]] = `[]`
> loop [item]: `items`:
  `out.append(item)`
[count: int] = ```
return len(out)
```
> if: `count == 2`:
  `out.append('two')`
= <`'-'.join(out)`>
"""


def _python_runs(hook: Recorder) -> list[_durability._PythonRun]:
    return hook.of("python")


def test_python_in_the_program_body_passes_the_hook(hook: Recorder) -> None:
    assert run(PYTHON_BODY, PydanticAdapter(scripted_pydantic()), agent=False) == "a-b-two"
    runs = _python_runs(hook)
    assert {r.kind for r in runs} == {"inline", "block", "side_effects"}
    appends = [r for r in runs if r.code == "out.append(item)"]
    assert [
        frame.iteration for r in appends for frame in r.frames if frame.kind == "iteration"
    ] == [0, 1]
    assert [r.frames[-1].kind for r in appends] == ["python_side_effects"] * 2
    assert appends[0].names() == frozenset({"out", "item"})
    bindings = appends[-1].bindings()
    assert bindings["out"] == ["a", "b", "two"] and bindings["item"] == "b"
    [block] = [r for r in runs if r.kind == "block"]
    assert block.code.strip() == "return len(out)" and block.names() == frozenset({"len", "out"})


def test_the_hook_can_answer_python_and_write_bindings_back(hook: Recorder) -> None:
    source = """[log: list[str]] = `[]`
[y: int] = `1`
`log.append('ran')`
`y = 2`
[x: int] = `40 + 2`
= <`len(log)`> <`log[0]`> <y> <x>
"""

    def answer(run: _durability._PythonRun, execute: Any) -> Any:
        hook.events.append(("python", run))
        if run.code == "log.append('ran')":
            run.rebind({}, {"log": ["recorded"]})
            return None
        if run.code == "y = 2":
            run.rebind({"y": 3}, {})
            return None
        if run.code == "40 + 2":
            return 7
        return execute()

    hook.python = answer  # type: ignore[method-assign]
    assert run(source, PydanticAdapter(scripted_pydantic()), agent=False) == "1 recorded 3 7"


def test_a_rebind_into_a_plain_mapping_also_updates_the_running_scope(hook: Recorder) -> None:
    runtime = compile_program(
        parse_program("= done\n"), adapter=PydanticAdapter(scripted_pydantic())
    )
    scope = {"total": 1}
    token = runtime._current_env.set(scope)
    try:
        run_ = _durability._PythonRun("inline", (), "total", runtime, {"total": 1})
        run_.rebind({"total": 5}, {})
    finally:
        runtime._current_env.reset(token)
    assert scope["total"] == 5


CAUGHT = """[x] << fails
[told: str] = ```
try:
    return str(x)
except Exception:
    return "no answer"
```
= <told>
"""


def test_a_line_tells_whether_the_program_caught_the_error_of_a_request(hook: Recorder) -> None:
    from pydantic_ai.exceptions import ModelHTTPError

    def fails(messages: Any, info: Any) -> ModelResponse:
        raise ModelHTTPError(500, "scripted", "no answer")

    requests: list[Any] = []
    told: list[bool] = []

    def python(line: _durability._PythonRun, execute: Any) -> Any:
        result = execute()
        told.extend(line.caught(future.exception()) for future in requests)
        told.append(line.caught(ValueError("another one")))
        return result

    hook.python = python  # type: ignore[method-assign]
    hook.requested = requests.append  # type: ignore[method-assign]
    adapter = PydanticAdapter(FunctionModel(fails), request_retries=0)
    assert run(CAUGHT, adapter, agent=False) == "no answer"
    assert told == [True, False]


def test_python_outside_a_running_program_runs_directly(hook: Recorder) -> None:
    runtime = compile_program(
        parse_program("= done\n"), adapter=PydanticAdapter(scripted_pydantic())
    )
    assert _durability._python(runtime, "inline", "1", {}, lambda: 5) == 5
    assert _python_runs(hook) == []


def test_code_names_reads_expressions_statements_and_global_declarations() -> None:
    assert _durability._code_names(" x + y.z ") == frozenset({"x", "y"})
    assert _durability._code_names("for a in b:\n    c.append(a)") == frozenset({"a", "b", "c"})
    assert _durability._code_names("def f():\n    global total\n    total = 1") == frozenset(
        {"total"}
    )
    assert _durability._code_names("def (") == frozenset()


LOOPS = """@collect(items: list[str]) -> str:
  [out: list[str]] = `[]`
  > loop [item]: `items`:
    `out.append(item)`
  [n: int] = `0`
  > loop: `n < 2`:
    `n += 1`
  = <`','.join(out)`><n>

[seen: list[str]] = `[]`
[k: int] = `0`
> loop: `k < 2`:
  `k += 1`
> loop [letter]: `['x', 'y']`:
  [upper] = `letter.upper()`
> map:
  `seen.append(upper)`
= <`collect(['p', 'q'])`> <`sorted(seen)`> <k>
"""


def test_every_loop_iteration_has_a_frame_with_its_index(hook: Recorder) -> None:
    assert run(LOOPS, PydanticAdapter(scripted_pydantic()), agent=False) == 'p,q2 ["X","Y"] 2'

    def iterations(code: str) -> list[int | None]:
        return [
            frame.iteration
            for r in _python_runs(hook)
            if r.code == code
            for frame in r.frames
            if frame.kind == "iteration"
        ]

    assert iterations("out.append(item)") == [0, 1]  # a procedure's loop over values
    assert iterations("n += 1") == [0, 1]  # a procedure's conditional loop
    assert iterations("k += 1") == [0, 1]  # a top-level conditional loop
    assert iterations("letter.upper()") == [0, 1]  # a top-level loop over values
    assert sorted(iterations("seen.append(upper)")) == [0, 1]  # its map continuations
    [label] = {
        frame.label
        for r in _python_runs(hook)
        if r.code == "k += 1"
        for frame in r.frames
        if frame.kind == "iteration" and frame.iteration == 1
    }
    assert label == "iteration 2"


def test_an_error_in_a_loop_names_its_iteration() -> None:
    from kedi.errors import KediExecutionError
    from kedi.errors.rendering import render_execution_error

    source = "> loop [n]: `[1, 0]`:\n  [x: float] = `1 / n`\n= done\n"
    with pytest.raises(KediExecutionError) as info:
        run(source, PydanticAdapter(scripted_pydantic()), agent=False)
    assert [f.iteration for f in info.value.frames if f.kind == "iteration"] == [1]
    assert "in iteration 2" in render_execution_error(info.value, use_color=False)


def test_a_typed_langchain_direct_request_carries_its_schema(hook: Recorder) -> None:
    class Typed(ScriptedChat):
        def bind_tools(self, tools: Any, **kwargs: Any) -> "Typed":
            return Typed()

        def _generate(
            self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any
        ) -> Any:
            reply = AIMessage('{"summary": "sunny", "temp": 21}')
            return ChatResult(generations=[ChatGeneration(message=reply)])

    source = "~Weather(summary: str, temp: int)\n[w: Weather] << Weather in Ankara?\n= <`w.temp`>\n"
    assert run(source, LangChainAdapter(Typed()), agent=False) == "21"
    [request] = hook.of("model")
    assert set(request.payload["schema"]["properties"]) == {"summary", "temp"}


def test_a_request_a_fallback_serves_keeps_the_name_of_the_model_it_was_written_for(
    hook: Recorder,
) -> None:
    """The first model fails and the ``> fallback:`` model answers. Both requests name the first
    model: a hook that has the fallback's answer can give it to the first model's request."""

    class Unavailable(Exception):
        status_code = 503

    def failing(messages: Any, info: Any) -> ModelResponse:
        raise Unavailable("503 from the scripted provider")

    source = "> fallback: test\n> settings:\n    request_retries: 0\n[a] << Say hi\n= <a>\n"
    assert run(source, PydanticAdapter(FunctionModel(failing)), agent=False)
    first, second = hook.of("model")
    assert first.model == second.model == "function:function:failing:"


def test_a_langchain_request_carries_the_settings_its_profile_gives_the_model(
    hook: Recorder,
) -> None:
    """LangChain sets a setting on the model object, so the request itself does not show it.
    A setting Kedi keeps to itself (``request_retries``) is not handed over."""
    source = "> settings:\n    temperature: 0.2\n    request_retries: 1\n" + DIRECT
    assert run(source, LangChainAdapter(ScriptedChat()), agent=False) == "hi / fig"
    assert run("> use: lookup\n" + source, LangChainAdapter(ScriptedChat()), agent=True)
    for request in hook.of("model"):
        assert (request.payload["settings"], request.payload["effort"]) == (
            {"temperature": 0.2},
            None,
        )


def test_a_langchain_request_is_named_by_its_models_kedi_id_and_carries_its_effort() -> None:
    from kedi.agent_profile import AgentProfile

    adapter = LangChainAdapter(ScriptedChat())
    assert adapter._hook_model() == ("ScriptedChat", {"settings": {}, "effort": None})
    profile = AgentProfile(model="openai/gpt-none", effort="low", settings={"temperature": 0.1})
    with adapter.profile_override(profile):
        assert adapter._hook_model() == (
            "openai/gpt-none",
            {"settings": {"temperature": 0.1}, "effort": "low"},
        )


DIRECTIVES = """```
def approve(call):
    return True
FAST = True
```
> settings:
    temperature: `0.5 if FAST else 0.1`
> approval: `approve`
> profile: quick:
  > if: `FAST`:
    > effort: `'low'`
> use: quick
[a] << Say hi
= <a>
"""


def test_a_directives_value_passes_the_hook_and_a_handler_does_not(hook: Recorder) -> None:
    """A durable run records what a directive's Python computes (#119): settings, a profile's
    condition, the values it selects. A handler the run calls (an approval) is made again."""
    assert run(DIRECTIVES, PydanticAdapter(scripted_pydantic()), agent=False) == "hi"
    directives = {r.code: r for r in _python_runs(hook) if r.kind == "directive"}
    assert set(directives) == {"0.5 if FAST else 0.1", "FAST", "'low'"}
    labels = {code: r.frames[-1].label for code, r in directives.items()}
    assert labels == {
        "0.5 if FAST else 0.1": "settings temperature",
        "FAST": "condition in quick",
        "'low'": "effort value",
    }
    assert directives["0.5 if FAST else 0.1"].frames[-1].span.start_line == 7  # its own line
    assert all(r.kind != "directive" or "approve" not in r.code for r in _python_runs(hook))


SHOWN = """```
from pydantic import BaseModel
from kedi.media import Image
class Row(BaseModel):
    x: int = 1
```
@listed() -> list[int]:
  = `[7]`
[rows: Any] = `[{"x": 0}]`
[row: Any] = `Row()`
[photos: Any] = `[Image(data=bytes([137, 80, 78, 71, 13, 10, 26, 10]), media_type="image/png")]`
[name] = Ada
[a] << By name <rows> of <name>
[b] << In Python <`rows`>
>> In a field [c] of <rows>
[d] << By reference <<rows>>
>> In a field [e] of the reference <<rows>>
[f] << A call <listed()>
[g] << A reference to a call <<listed()>>
[h] << A model <<row>>
[i] << Media <<photos>>
> if: <rows> has rows
  [name] := Bo
[found: list[str]] << List fruits
[j] << Still to come: <found>
[k] << And its reference: <<found>>
>> In a field [l] of <found>
= <a> <b> <c> <d> <e> <f> <g> <h> <i> <j> <k> <l> <rows>
"""


def run_shown() -> tuple[str, list[str]]:
    """The program's result, and what its requests showed."""
    prompts: list[str] = []

    def model(messages: Any, info: Any) -> ModelResponse:
        prompts.append(str([p.content for m in messages for p in m.parts if p.part_kind[0] == "u"]))
        if not info.output_tools:
            return ModelResponse(parts=[TextPart("ok")])
        tool = info.output_tools[0]
        answers = {"array": ["fig"], "boolean": True, "string": "ok"}
        fields = tool.parameters_json_schema["properties"].items()
        return ModelResponse(
            parts=[ToolCallPart(tool.name, {name: answers[of["type"]] for name, of in fields})]
        )

    result = run(SHOWN, PydanticAdapter(FunctionModel(model)), agent=False)
    return result, sorted(prompts)


def test_what_a_template_shows_of_a_value_that_can_change_passes_the_hook() -> None:
    """A durable run records it: the lines beside it can change the value before a resume makes the
    text again. A text, a number, media and what is still to come do not pass the hook."""
    shown = run_shown()

    class Recorded(Recorder):
        def text(self, text: _durability._Text, make: Any) -> Any:
            return pickle.loads(pickle.dumps(super().text(text, make)))

    recorder = Recorded()
    _durability._install(recorder)
    try:
        assert run_shown() == shown
    finally:
        _durability._uninstall()
    texts = recorder.of("text")
    assert [text.subject for text in texts] == [
        "rows", "`rows`", "rows", "<rows>", "<rows>", "listed()", "<listed()>", "<row>", "rows",
        "rows",
    ]  # fmt: skip
    assert all(text.frames for text in texts)


def test_what_the_hook_answers_is_what_a_template_shows(hook: Recorder) -> None:
    program = "[rows: Any] = `[1]`\n= <rows>\n"
    adapter = PydanticAdapter(scripted_pydantic())
    assert run(program, adapter, agent=False) == "[1]"
    hook.text = lambda text, make: "[earlier]"
    assert run(program, adapter, agent=False) == "[earlier]"


HISTORY_PROCESSOR = """@keep_recent(ctx: Any) -> list[Any]:
  = `ctx.keep_recent_groups(1)`
@always(state: Any) -> bool:
  = `state.request_index > 0`
> history:
    enabled: true
    processor: `keep_recent`
    processor_condition: `always`
[a] << Say hi
[b] << Name a fruit after <a>
= <`a + b`>
"""


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
def test_python_in_a_history_processor_runs_live_and_does_not_pass_the_hook(
    hook: Recorder, framework: str
) -> None:
    """A history processor runs before every request, recorded or not, and returns the live
    messages: its Python, also in a Kedi procedure, is not a unit (#119)."""
    adapter = (
        PydanticAdapter(scripted_pydantic())
        if framework == "pydantic"
        else LangChainAdapter(ScriptedChat())
    )
    assert run(HISTORY_PROCESSOR, adapter, agent=True) == "hifig"
    codes = [r.code for r in _python_runs(hook)]
    assert "a + b" in codes
    assert not any("keep_recent_groups" in code or "request_index" in code for code in codes)


def test_a_hook_can_collect_the_artifacts_a_call_makes() -> None:
    """A replayed call would not make its artifacts again, so a hook collects their ids (#119);
    outside a collection nothing is kept."""
    from kedi.artifacts.manager import ArtifactManager
    from kedi.artifacts.policy import ArtifactPolicy

    manager = ArtifactManager()
    policy = ArtifactPolicy(threshold_bytes=1)
    manager.artifactize("made outside", policy=policy)
    with _durability._collecting_artifacts() as made:
        handle = manager.artifactize("made inside", policy=policy)
        manager.artifactize("small", policy=ArtifactPolicy(threshold_bytes=1_000))
    assert made == [handle.ref.ref_id] == ["artifact_2"]
    # A harness turn's Kedi tools run in contexts of their own: the turn's notes name it too.
    notes = _durability._TurnNotes(active=True)
    token = _durability._turn_notes.set(notes)
    try:
        manager.artifactize("made in a turn", policy=policy)
    finally:
        _durability._turn_notes.reset(token)
    assert notes.events == [("artifact", "artifact_3")]


def test_a_hook_places_an_inventory_on_disk_and_restores_it(hook: Recorder, tmp_path: Any) -> None:
    """An inventory opened without a session of its own is the hook's to place (#119): its files
    under the hook's root, its session named by the hook. The hook does not collect what a placed
    inventory makes; a placed inventory keeps its files when discarded, and a new one placed with
    its checkpoint holds the same records and history. Placed with no checkpoint, the files of the
    session are deleted: no record names them."""
    from kedi.artifacts.manager import ArtifactManager
    from kedi.artifacts.policy import ArtifactPolicy

    policy = ArtifactPolicy(threshold_bytes=1)
    hook.places.append(_durability._ArtifactPlace(tmp_path, "session_1", None))
    manager = ArtifactManager()
    assert manager.session_id == "session_1"
    with _durability._collecting_artifacts() as made:
        first = manager.artifactize("first value", policy=policy, provenance={"from": "a test"})
    second = manager.artifactize("second value", policy=policy)
    assert made == []
    assert (tmp_path / "session_1" / f"{first.ref.ref_id}.payload").is_file()
    manager.release(second.ref.ref_id)
    checkpoint = manager.export_checkpoint()
    history = manager.history.as_jsonable()
    metadata = manager.metadata(first.ref.ref_id)
    later = manager.export_checkpoint(history_since=len(history))
    assert [event["sequence"] for event in later["history"]["events"]] == [len(history)]
    manager.discard()
    assert (tmp_path / "session_1" / f"{first.ref.ref_id}.payload").is_file()

    hook.places.append(_durability._ArtifactPlace(tmp_path, "session_1", checkpoint))
    restored = ArtifactManager()
    assert restored.get_value(first.ref.ref_id) == "first value"
    assert restored.handle(second.ref.ref_id).ref == second.ref  # released, still named
    assert restored.metadata(first.ref.ref_id) == metadata
    assert restored.history.as_jsonable() == history
    in_order = lambda records: sorted(records, key=lambda record: record["ref_id"])  # noqa: E731
    assert in_order(restored.export_checkpoint()["records"]) == in_order(checkpoint["records"])
    third = restored.artifactize("third value", policy=policy)
    assert third.ref.ref_id == "artifact_3"
    restored.close()

    hook.places.append(_durability._ArtifactPlace(tmp_path, "session_1", None))
    fresh = ArtifactManager()
    assert not (tmp_path / "session_1").exists()
    assert fresh.artifactize("again", policy=policy).ref.ref_id == "artifact_1"
    fresh.close()
    # A conversation's own inventory is placed the same way, and takes its session.
    hook.places.append(_durability._ArtifactPlace(tmp_path, "session_2", None))
    from kedi.agent_adapter.conversation import ConversationState

    conversation = ConversationState()
    assert conversation.session_id == conversation.artifacts.session_id == "session_2"
    assert conversation.history is conversation.artifacts.history
    conversation.close()


def test_a_placed_inventory_lives_as_the_run_sets(hook: Recorder, tmp_path: Any) -> None:
    """A durable run's inventory (#119): by default only a ttl the program set ends an artifact;
    the run's setting (keep, or seconds from creation) overrides it. Restored with a setting, an
    artifact recorded active lives by its creation time; one recorded expired stays expired."""
    from datetime import datetime, timedelta, timezone

    from kedi.artifacts.errors import ArtifactExpiredError
    from kedi.artifacts.manager import ArtifactManager
    from kedi.artifacts.models import ArtifactStatus
    from kedi.artifacts.policy import ArtifactPolicy

    clock = {"now": 1000.0}
    start = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)

    def placed(session: str, lifetime: Any = "default", checkpoint: Any = None) -> Any:
        place = _durability._ArtifactPlace(tmp_path, session, checkpoint, lifetime)
        hook.places.append(place)
        return ArtifactManager(
            monotonic=lambda: clock["now"],
            wall_clock=lambda: start + timedelta(seconds=clock["now"] - 1000.0),
        )

    unset = ArtifactPolicy.patch({"threshold": 1})
    short = ArtifactPolicy.patch({"threshold": 1, "ttl": "1s"})
    manager = placed("session_1")
    kept = manager.artifactize("kept", policy=unset)
    ending = manager.artifactize("ends", policy=short)
    assert kept.ref.expires_at is None
    assert ending.ref.expires_at == start + timedelta(seconds=1)
    clock["now"] += 86_400  # the power comes back a day later
    assert manager.get_value(kept.ref.ref_id) == "kept"
    with pytest.raises(ArtifactExpiredError):
        manager.get_value(ending.ref.ref_id)
    checkpoint = manager.export_checkpoint()
    manager.close()

    forced = placed("session_2", "keep")
    assert forced.artifactize("x", policy=short).ref.expires_at is None
    timed = placed("session_3", 10.0)
    made = timed.artifactize("y", policy=unset)
    assert made.ref.expires_at == start + timedelta(seconds=86_410)
    clock["now"] += 61  # past its ten seconds, and past the minute between expiry checks
    with pytest.raises(ArtifactExpiredError):
        timed.get_value(made.ref.ref_id)
    forced.close()
    timed.close()

    def status(manager: Any, handle: Any) -> Any:
        return manager._record(handle.ref.ref_id, allow_inactive=True).status

    hour = placed("session_1", 3600.0, checkpoint)  # made a day ago: past an hour
    assert status(hour, kept) is ArtifactStatus.EXPIRED
    hour.close()
    kept_again = placed("session_1", "keep", checkpoint)
    assert kept_again.get_value(kept.ref.ref_id) == "kept"
    assert status(kept_again, ending) is ArtifactStatus.EXPIRED  # recorded expired
    assert kept_again.handle(kept.ref.ref_id).ref.expires_at is None  # its record unchanged
    kept_again.close()
    # Recorded active, then past its own ttl while the run was down: keep brings it back.
    fresh = placed("session_4")
    soon = fresh.artifactize("soon", policy=short)
    early = fresh.export_checkpoint()
    fresh.close()
    clock["now"] += 86_400
    revived = placed("session_4", "keep", early)
    assert revived.get_value(soon.ref.ref_id) == "soon"
    revived.close()
    (tmp_path / "session_4" / f"{soon.ref.ref_id}.payload").write_bytes(b"changed")
    with pytest.raises(ValueError, match="corrupt"):
        placed("session_4", "keep", early)


def test_without_a_hook_a_directives_value_runs_directly() -> None:
    assert _durability._active() is None
    assert run(DIRECTIVES, PydanticAdapter(scripted_pydantic()), agent=False) == "hi"


def test_an_imported_procedure_runs_inside_the_callers_units(hook: Recorder, tmp_path: Any) -> None:
    (tmp_path / "helpers.kedi").write_text(
        "@collect(x: str) -> str:\n  [out: list[str]] = `[]`\n"
        "  > loop [i]: `[x, x + x]`:\n    `out.append(i)`\n"
        "  [said] << Say hi to <x>\n  = <`'+'.join(out)`> <said>\n"
        "> export:\n  collect\n"
    )
    runtime = compile_program(
        parse_program(
            "> import: helpers\n[r] = <collect(a)>\n= <r>\n",
            source_path=str(tmp_path / "main.kedi"),
        ),
        adapter=PydanticAdapter(scripted_pydantic()),
    )
    assert runtime.run_main() == "a+aa hi"
    appends = [r for r in _python_runs(hook) if r.code == "out.append(i)"]
    assert [r.runtime is not runtime for r in appends] == [True, True]  # the module's runtime
    for index, python in enumerate(appends):
        labels = _labels(python.frames)
        # The caller's statement first, then the module's procedure, loop and iteration.
        assert labels.index("variable initialization r") < labels.index(f"iteration {index + 1}")
    [request] = hook.of("model")
    assert "variable initialization r" in _labels(request.frames)
    assert any(frame.procedure_name == "collect" for frame in request.frames)


def test_without_a_hook_an_imported_procedure_adds_nothing(tmp_path: Any) -> None:
    (tmp_path / "helpers.kedi").write_text(
        "@twice(x: str) -> str:\n  = <x><x>\n> export:\n  twice\n"
    )
    runtime = compile_program(
        parse_program("> import: helpers\n= <twice(a)>\n", source_path=str(tmp_path / "main.kedi")),
        adapter=PydanticAdapter(scripted_pydantic()),
    )
    assert runtime.run_main() == "aa"
    assert _durability._imported.get() == ()


MAP_ORDER = """```
import time
def note(out, x):
    if x == 1:
        time.sleep(0.3)  # without the source order, 2 and 3 would come first
    out.append(str(x))
```
[out: list[str]] = `[]`
> loop [n]: `[1, 2, 3]`:
  [x: int] = `n`
> map:
  `note(out, x)`
= <`','.join(out)`>
"""


class OneByOne:
    """Starts a body once the one before it has ended."""

    def starts(self, index: int, engine: Any, needs: Any, body: Any) -> Any:
        future = engine.schedule(needs, body)
        engine.wait(future)
        return future


def test_a_hook_says_when_each_body_of_a_map_starts(
    hook: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kedi.engine import ThreadEngine

    asked: list[Any] = []
    monkeypatch.setattr(hook, "bodies", lambda frames: asked.append(frames) or OneByOne())
    program = compile_program(
        parse_program(MAP_ORDER),
        adapter=PydanticAdapter(scripted_pydantic()),
        engine=ThreadEngine(4),
    )
    assert program.run_main() == "1,2,3"
    appends = [r for r in _python_runs(hook) if r.code == "note(out, x)"]
    assert [f.iteration for r in appends for f in r.frames if f.kind == "iteration"] == [0, 1, 2]
    assert [_labels(frames)[-1] for frames in asked] == ["map stage"]


def test_a_hook_can_leave_the_bodies_to_the_map(hook: Recorder) -> None:
    source = "> loop [n]: `[1, 2]`:\n  [x: int] = `n`\n> map:\n  `str(x)`\n= done\n"
    assert run(source, PydanticAdapter(scripted_pydantic()), agent=False) == "done"
    assert len(hook.of("bodies")) == 1


PROCEDURE_TOOL = """@lookup(city: str) -> str:
  > tool:
      risk: read_only
  = <city>: sunny
> use: lookup
[a] << Say hi
[w] << Weather in Ankara?
= <a> / <w>
"""


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
def test_a_tool_call_says_whether_the_tool_is_a_kedi_procedure(
    hook: Recorder, framework: str
) -> None:
    adapter = (
        PydanticAdapter(scripted_pydantic())
        if framework == "pydantic"
        else LangChainAdapter(ScriptedChat())
    )
    assert compile_program(parse_program(PROCEDURE_TOOL), agent=adapter).run_main() == "hi / sunny"
    [call] = hook.of("tool")
    assert (call.name, call.risk, call.procedure) == ("lookup", "read_only", True)


def test_a_hook_counts_the_tool_attempts_a_call_admits_and_can_charge_them_again() -> None:
    """A replayed tool call charges the run's `tool_attempt_limit` as it did when it ran."""
    import contextvars
    import threading

    from kedi.run_budget import RunBudget, admit_run_operation, run_budget_scope

    with _durability._counting_tool_attempts() as attempts:
        admit_run_operation("tool_attempt")
        admit_run_operation("request")
        # A tool body on another thread, run in a copy of the call's context, counts too.
        context = contextvars.copy_context()
        worker = threading.Thread(target=context.run, args=(admit_run_operation, "tool_attempt"))
        worker.start()
        worker.join()
    admit_run_operation("tool_attempt")  # outside the call: not counted
    assert attempts == [2]
    with run_budget_scope(RunBudget(tool_attempt_limit=3)) as ledger:
        _durability._admit_tool_attempts(2)
        assert ledger is not None and ledger.spent("tool_attempt") == 2


APPROVED = """```
from kedi.agent_adapter.approvals.policy import ApprovalDecision
ASKED = []
def approve(request):
    ASKED.append(request.tool_name)
    return ApprovalDecision.allow(reason="checked")
```
> approval: `approve`
> use: save
[a] << Say hi
[w] << Weather in Ankara?
= <a> / <w> / <`len(ASKED)`>
"""


@kedi.tool(risk="mutating")
def save(city: str) -> str:
    """Save the weather."""
    return f"{city}: saved"


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
def test_an_approval_a_handler_decides_passes_the_hook(hook: Recorder, framework: str) -> None:
    """A durable run records what a dynamic approval decided, with the tool call it is about."""

    def respond(messages: Any, info: Any) -> ModelResponse:
        returned = any(p.part_kind == "tool-return" for m in messages for p in m.parts)
        text = " ".join(
            str(p.content) for m in messages for p in m.parts if p.part_kind == "user-prompt"
        )
        if "Weather" in text and not returned:
            return ModelResponse(parts=[ToolCallPart("save", {"city": "Ankara"}, "s1")])
        return ModelResponse(parts=[TextPart("saved" if "Weather" in text else "hi")])

    class SavingChat(ScriptedChat):
        def _generate(
            self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any
        ) -> Any:
            last = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
            text = str(messages[last].content)
            returned = any(isinstance(m, ToolMessage) for m in messages[last + 1 :])
            if "Weather" in text and not returned:
                reply = AIMessage(
                    "", tool_calls=[{"name": "save", "args": {"city": "Ankara"}, "id": "s1"}]
                )
            else:
                reply = AIMessage("saved" if "Weather" in text else "hi")
            return ChatResult(generations=[ChatGeneration(message=reply)])

        def bind_tools(self, tools: Any, **kwargs: Any) -> "SavingChat":
            return SavingChat()

    adapter = (
        PydanticAdapter(FunctionModel(respond))
        if framework == "pydantic"
        else LangChainAdapter(SavingChat())
    )
    program = compile_program(
        parse_program(APPROVED), runtime_globals={"save": save}, agent=adapter
    )
    assert program.run_main() == "hi / saved / 1"
    [call] = hook.of("approval")
    assert (call.tool, call.arguments, call.risk, call.call_id) == (
        "save",
        {"city": "Ankara"},
        "mutating",
        "s1",
    )
    # Pydantic AI starts the call to learn that it needs an approval, and again once it has it.
    settled = [made.settled for kind, made, *_ in hook.events if kind in ("tool", "tool_sync")]
    assert settled == ([False, True] if framework == "pydantic" else [True])
    assert any("raw invoke w" in label for label in _labels(call.frames))


def test_a_recorded_approval_is_not_asked_and_the_cli_keeps_an_allow_for_the_run() -> None:
    """A hook that answers from its record never asks the handler; the CLI's handler still learns
    that the tool was allowed for the rest of the run."""
    from types import SimpleNamespace

    from kedi.agent_adapter.approvals.cli import CliApprovalHandler
    from kedi.agent_adapter.approvals.policy import (
        ApprovalDecision,
        ApprovalPolicy,
        ApprovalRequest,
        resolve_tool_approval,
        resolve_tool_approval_async,
    )

    recorded = ApprovalDecision.allow(reason="allowed for this CLI run")

    class Answering(Recorder):
        def approval(self, call: _durability._Approval, decide: Any) -> Any:
            self.events.append(("approval", call))
            return recorded

        async def approval_async(self, call: _durability._Approval, decide: Any) -> Any:
            self.events.append(("approval", call))
            return recorded

    def never_asked(request: Any) -> str:
        raise AssertionError("the CLI asked")

    request = ApprovalRequest.create(
        tool_name="save",
        arguments={"city": "Ankara"},
        risk="mutating",
        adapter_shortname="pydantic",
        description=None,
        metadata=None,
    )
    answering = Answering()
    _durability._install(answering)
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    try:
        for resolve in (
            resolve_tool_approval,
            lambda p, r: asyncio.run(resolve_tool_approval_async(p, r)),
        ):
            handler = CliApprovalHandler(prompt=never_asked, is_interactive=lambda: True)
            assert resolve(ApprovalPolicy.dynamic(handler), request) == recorded
            assert handler._always_allowed == {("save", "mutating")}
        assert len(answering.of("approval")) == 2
        # A recorded denial leaves the CLI's answers as they are; a handler with no restore is
        # only answered.
        handler = CliApprovalHandler(prompt=never_asked, is_interactive=lambda: True)
        handler.restore(request, ApprovalDecision.deny(reason="no"))
        assert handler._always_allowed == set()
        assert resolve_tool_approval(ApprovalPolicy.dynamic(never_asked), request) == recorded
        # A hook that asks: the handler decides, and nothing is restored.
        _durability._install(Recorder())
        decided = resolve_tool_approval(
            ApprovalPolicy.dynamic(lambda r: ApprovalDecision.allow(reason="yes")), request
        )
        assert decided.reason == "yes"
    finally:
        _durability._runtimes.pop()
        _durability._uninstall()
    # A handler without restore is left as it is; with no running program, the handler decides.
    assert (
        resolve_tool_approval(
            ApprovalPolicy.dynamic(lambda r: ApprovalDecision.deny()), request
        ).decision
        == "deny"
    )


HOOKED = """```
from kedi.agent_adapter.hooks.models import PreToolUseDecision
SEEN = []
def note_prompt(request):
    SEEN.append("prompt")
def city_upper(request):
    SEEN.append("tool")
    return PreToolUseDecision.edit({"city": request.arguments["city"].upper()})
```
> hooks:
    user_prompt_submit: `note_prompt`
    pre_tool_use: `city_upper`
> use: lookup
[w] << Weather in Ankara?
= <w> / <`len(SEEN)`>
"""


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
def test_a_hook_event_with_handlers_passes_the_hook(hook: Recorder, framework: str) -> None:
    """A durable run records what a hook chain decided, with the tool call it is about."""
    adapter = (
        PydanticAdapter(scripted_pydantic())
        if framework == "pydantic"
        else LangChainAdapter(ScriptedChat())
    )
    assert run(HOOKED, adapter, agent=True) == "sunny / 2"
    events = {e.event: e for e in hook.of("hook_event")}
    assert set(events) == {"user_prompt_submit", "pre_tool_use"}
    prompt, tool = events["user_prompt_submit"], events["pre_tool_use"]
    assert prompt.call_id is None and "Weather in Ankara?" in prompt.subject["content"]
    assert tool.call_id and tool.subject["tool_name"] == "lookup"
    assert dict(tool.subject["arguments"]) == {"city": "Ankara"}
    assert "run_id" not in tool.subject and "sequence" not in tool.subject
    assert any("raw invoke w" in label for label in _labels(tool.frames))
    assert len(tool.handlers) == 1 and callable(tool.handlers[0])
    # LangChain dispatches pre_tool_use before the recorded call, so the call holds the edit;
    # Pydantic AI dispatches it inside the call, where a replayed call does not reach it.
    [call] = hook.of("tool")
    assert call.args == ({"city": "ANKARA"} if framework == "langchain" else {"city": "Ankara"})


def test_without_a_hook_a_hook_events_chain_runs_directly() -> None:
    assert _durability._active() is None
    assert run(HOOKED, PydanticAdapter(scripted_pydantic()), agent=True) == "sunny / 2"


def _bridge(calls: list[Any]) -> Any:
    """Kedi's reference JSON-RPC bridge in test mode: it asks for lookup, then answers."""
    import json

    from kedi.agent_adapter.adapters.jsonrpc import JsonRpcAdapter, reference_bridge_command

    def model(call: Any) -> Any:
        calls.append(call)
        names = [tool["name"] for tool in call.tools]
        last = max(i for i, m in enumerate(call.messages) if m["role"] == "user")
        if names and not any(m["role"] == "tool" for m in call.messages[last + 1 :]):
            arguments = {"city": "Ankara"}
            return {
                "parts": [
                    {"type": "toolCall", "id": "t1", "name": names[0], "arguments": arguments}
                ],
                "usage": {"inputTokens": 3, "outputTokens": 1},
            }
        return json.dumps({"response": "done"}) if call.output else "done"

    return JsonRpcAdapter(reference_bridge_command("http://127.0.0.1:9/v1"), test_model=model)


BRIDGED = """> history: enabled
> budget:
    request_limit: 9
> use: lookup
[w] << Weather in Ankara?
[b] << And then?
= <w> / <b>
"""


def test_a_bridge_turn_passes_the_hook_with_what_it_did_in_kedi(hook: Recorder) -> None:
    """A JSON-RPC run request is a turn: its answer, the tools it called, and what it did in Kedi
    (admissions, usage) are handed to the hook. A Kedi tool it calls is handed to the hook on its
    own, and admits its attempts there; the bridge's own steps are part of the turn."""
    from kedi.agent_adapter.invocation import InvocationUsage

    calls: list[Any] = []
    adapter = _bridge(calls)
    try:
        assert run(BRIDGED, adapter, agent=True) == "done / done"
    finally:
        adapter.close()
    turns = [(event[1], event[2]) for event in hook.events if event[0] == "turn"]
    assert len(turns) == 2 and hook.of("tool") == []
    (first, record), (second, _) = turns
    assert first.adapter == "rpc" and "runId" not in first.subject
    assert any("raw invoke w" in label for label in _labels(first.frames))
    result, called, attempted = record.value
    assert called == attempted == ["lookup"] and result
    admitted = sorted(value for kind, value in record.events if kind == "admit")
    assert admitted == ["request", "request"]  # the tool call's attempt is its own
    assert all(isinstance(v, InvocationUsage) for k, v in record.events if k == "usage")
    # The second turn carries the first in its history, without the names Kedi gave messages.
    assert second.subject["history"] and all("id" not in m for m in second.subject["history"])
    call, later = hook.of("harness_tool")  # one per turn; a Python tool too: tools are tools
    assert later.notes is second.notes
    assert (call.adapter, call.tool, dict(call.arguments), call.call_id) == (
        "rpc",
        "lookup",
        {"city": "Ankara"},
        "t1",
    )
    assert not call.procedure and call.notes is first.notes and not first.notes.kept
    assert inspect.unwrap(call.fn) is inspect.unwrap(lookup)
    assert not first.keeps  # a bridge gets the turn again, whole


def test_a_replayed_bridge_turn_does_again_what_it_did_in_kedi() -> None:
    """A hook that answers a turn from its record: the bridge is not asked, the recorded
    admissions are charged and the usage reported again, and the conversation goes on."""
    from kedi.agent_adapter.invocation import observe_invocations

    recorded = Recorder()
    _durability._install(recorded)
    calls: list[Any] = []
    adapter = _bridge(calls)
    try:
        assert run(BRIDGED, adapter, agent=True) == "done / done"
    finally:
        _durability._uninstall()
    records = iter([event[2] for event in recorded.events if event[0] == "turn"])

    class Replaying(Recorder):
        async def harness_turn(self, turn: _durability._Turn, send: Any) -> Any:
            return next(records)

    _durability._install(Replaying())
    asked = len(calls)
    reports: list[Any] = []
    try:
        with observe_invocations(reports.append):
            program = compile_program(
                parse_program(BRIDGED.replace("request_limit: 9", "request_limit: 2")),
                runtime_globals={"lookup": lookup},
                agent=adapter,
            )
            with pytest.raises(Exception, match="budget"):
                program.run_main()  # the replayed first turn used both requests
    finally:
        _durability._uninstall()
        adapter.close()
    assert len(calls) == asked and reports


def test_a_bridge_turn_calls_its_tools_by_name_for_a_replay(hook: Recorder) -> None:
    """A Kedi procedure the bridge calls runs as a tool, handed to the hook; the turn calls its
    tools by name as the bridge does, for a hook that replays a recorded call."""
    import asyncio

    source = """@lookup_city(city: str) -> str:
  > tool:
      risk: read_only
  = <city>: sunny
> use: lookup_city
[w] << Weather in Ankara?
= <w>
"""
    adapter = _bridge([])
    try:
        assert run(source, adapter, agent=True) == "done"
        [turn] = hook.of("turn")
        assert asyncio.run(turn.call("lookup_city", {"city": "Izmir"}, "t9")) == "Izmir: sunny"
    finally:
        adapter.close()
    [call] = hook.of("harness_tool")
    assert (call.tool, call.procedure, call.risk) == ("lookup_city", True, "read_only")


@pytest.mark.parametrize("sync", [True, False])
def test_an_acp_prompt_is_a_turn_and_its_replay_does_not_ask_the_agent(
    hook: Recorder, tmp_path: Any, sync: bool
) -> None:
    """One prompt to an ACP agent is a turn: the session is new for every prompt and the agent
    has no Kedi tools, so the turn is named by what is asked, of which agent, and where. Its
    record answers a replay."""
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from kedi.agent_adapter.adapters import ACPAdapter

    command = [sys.executable, str(Path(__file__).parent / "files" / "fake_acp_agent.py")]
    log = tmp_path / "acp.jsonl"
    adapter = ACPAdapter(command=command, model_settings={"env": {"KEDI_ACP_FAKE_LOG": str(log)}})

    def ask() -> str:
        if sync:
            return adapter.invoke_sync(prompt="first", cwd=str(tmp_path))
        return asyncio.run(adapter.invoke(prompt="first", cwd=str(tmp_path)))

    def prompts() -> int:
        sent = [json.loads(line) for line in log.read_text().splitlines()]
        return sum(message["method"] == "session/prompt" for message in sent)

    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    try:
        assert ask() == "echo:first"
        [(_, turn, record)] = [event for event in hook.events if event[0] == "turn"]
        assert turn.adapter == "acp" and turn.call is None
        assert turn.subject == {"prompt": "first", "command": command, "cwd": str(tmp_path)}
        assert record.value == "echo:first" and prompts() == 1

        class Replaying(Recorder):
            async def harness_turn(self, turn: _durability._Turn, run: Any) -> Any:
                return record

            def harness_turn_sync(self, turn: _durability._Turn, run: Any) -> Any:
                return record

        _durability._install(Replaying())
        assert ask() == "echo:first"
        assert prompts() == 1
    finally:
        _durability._runtimes.pop()
        adapter.close()


def test_a_durable_run_does_not_go_on_from_an_answer_the_provider_keeps(hook: Recorder) -> None:
    """OpenAI's Responses API can go on from an earlier answer by its id. A later attempt can come
    back to a conversation when that answer is gone, so a durable run sends the whole of it, unless
    the program asks for the other."""
    from kedi.agent_adapter.conversation import AdapterConversationContext
    from kedi.agent_adapter.prefix_cache import (
        langchain_prefix_cache_settings,
        pydantic_prefix_cache_settings,
    )
    from tests.test_history import _openai_model

    conversation = AdapterConversationContext(cache_key="key")

    def settings(asked: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        by_id = {"use_previous_response_id": True} if asked else {}
        return (
            pydantic_prefix_cache_settings(asked, model=_openai_model(), conversation=conversation),
            langchain_prefix_cache_settings(
                by_id, model="openai:gpt-5.4", conversation=conversation
            ),
        )

    asked = {"openai_previous_response_id": "auto"}
    kept = {"openai_prompt_cache_key": "key"}, {"model_kwargs": {"prompt_cache_key": "key"}}
    assert settings({}) == kept
    assert settings(asked) == (kept[0] | asked, kept[1] | {"use_previous_response_id": True})
    _durability._uninstall()
    assert settings({}) == settings(asked)


def test_an_a2a_send_is_a_turn_and_its_replay_does_not_ask_the_agent(
    hook: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One message to an A2A agent is a turn, named by what is asked, of which agent, on which
    remote task and context. Its record answers a replay, which reports the same usage."""
    from hashlib import sha256
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from kedi.a2a.protocol import A2ARemoteResult
    from kedi.agent_adapter.adapters.a2a import A2AAdapter, _turn_subject
    from kedi.agent_adapter.invocation import observe_invocations
    from kedi.agent_profile import A2AConnection

    adapter = A2AAdapter(connection=A2AConnection(endpoint="http://localhost:8000"))
    response = A2ARemoteResult(
        text="answer", data=None, task_id="t", context_id="c", state="completed"
    )
    send = AsyncMock(return_value=response)
    monkeypatch.setattr(adapter, "_send_official", send)
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    reports: list[Any] = []
    try:
        with observe_invocations(reports.append):
            assert adapter.invoke_sync(prompt="test") == "answer"
        [(_, turn, record)] = [event for event in hook.events if event[0] == "turn"]
        assert turn.adapter == "a2a"
        assert turn.subject == {
            "endpoint": "http://localhost:8000",
            "parts": [{"text": "test"}],
            "output_schema": None,
            "task_id": None,
            "context_id": None,
        }
        assert record.value == response and send.await_count == 1 and len(reports) == 1

        class Replaying(Recorder):
            async def harness_turn(self, turn: _durability._Turn, run: Any) -> Any:
                return record

        _durability._install(Replaying())
        with observe_invocations(reports.append):
            assert adapter.invoke_sync(prompt="test") == "answer"
        assert send.await_count == 1 and len(reports) == 2
    finally:
        _durability._runtimes.pop()
    # Media goes by its digest: the turn's name holds no bytes.
    image = {"raw": b"\x89PNG", "media_type": "image/png"}
    named = _turn_subject("e", [{"text": "see"}, image], None, "t", "c")
    assert named["parts"] == [
        {"text": "see"},
        {"raw": sha256(b"\x89PNG").hexdigest(), "media_type": "image/png"},
    ]
    assert (named["task_id"], named["context_id"]) == ("t", "c")


def test_an_a2a_turn_names_its_task_and_a_later_attempt_follows_it(
    hook: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hook hears the task's id as soon as the agent gives it. A turn that is given it back
    follows the task and sends nothing, unless the agent has forgotten it: the hook decides then."""
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from a2a.client.errors import A2AClientError
    from a2a.types import Artifact, Part, StreamResponse, Task, TaskState, TaskStatus
    from a2a.utils.errors import TaskNotFoundError, UnsupportedOperationError

    from kedi.a2a.protocol import A2AAmbiguousSendError, A2ATransportError
    from kedi.agent_adapter.adapters.a2a import A2AAdapter
    from kedi.agent_profile import A2AConnection

    def task(state: str, *answer: str) -> Task:
        return Task(
            id="t",
            status=TaskStatus(state=TaskState.Value(f"TASK_STATE_{state}")),
            artifacts=[Artifact(artifact_id="a", parts=[Part(text=text)]) for text in answer],
        )

    sent: list[Any] = []
    status: list[Any] = []

    async def send_message(request: Any, **_: Any) -> Any:
        sent.append(request)
        if len(sent) == 3:
            raise A2AClientError("reset")
        yield StreamResponse(task=task("WORKING"))
        assert hook.events[-1] == ("turn_work", "t")
        yield StreamResponse(task=task("COMPLETED", "sent"))

    async def subscribe(*_: Any, **__: Any) -> Any:
        raise UnsupportedOperationError("the task has ended")
        yield  # pragma: no cover

    async def get_task(*_: Any, **__: Any) -> Any:
        if isinstance(status[0], Exception):
            raise status[0]
        return status[0]

    @asynccontextmanager
    async def scope(*_: Any, **__: Any) -> Any:
        client = SimpleNamespace(send_message=send_message, subscribe=subscribe, get_task=get_task)
        yield client, None

    class Resuming(Recorder):
        async def harness_turn(self, turn: _durability._Turn, run: Any) -> Any:
            notes = turn.notes
            try:
                return await run(True, "name", "t")
            except _durability._LostWork as error:
                self.events.append(("lost", str(error)))
                return await run(True, "name", None)
            finally:
                self.events.append(("left", notes.work if notes is not None else None))

    connection = A2AConnection(endpoint="http://localhost:8000", poll_interval=0.001)
    adapter = A2AAdapter(connection=connection)
    monkeypatch.setattr(adapter, "_client_scope", scope)
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    try:
        assert adapter.invoke_sync(prompt="test") == "sent"
        assert [event[0] for event in hook.events] == ["turn_work", "turn"]
        [(_, turn, _record)] = [event for event in hook.events if event[0] == "turn"]
        assert turn.notes.work is None and len(sent) == 1

        _durability._install(resuming := Resuming())
        status.append(task("COMPLETED", "followed"))
        assert adapter.invoke_sync(prompt="test") == "followed"
        assert resuming.events == [("left", None)] and len(sent) == 1

        status[0] = A2AClientError("unreachable")
        with pytest.raises(A2ATransportError, match="Remote A2A task exists"):
            adapter.invoke_sync(prompt="test")
        assert resuming.events[1:] == [("left", "t")] and len(sent) == 1

        status[0] = TaskNotFoundError()
        hook.events = resuming.events
        assert adapter.invoke_sync(prompt="test") == "sent"
        assert resuming.events[2:] == [
            ("lost", "the A2A agent does not know the task t any more"),
            ("turn_work", "t"),
            ("left", None),
        ]
        assert len(sent) == 2

        # The connection breaks before the agent names a task: it may work on the message.
        with pytest.raises(A2AAmbiguousSendError):
            adapter.invoke_sync(prompt="test")
        assert resuming.events[-1] == ("left", "") and len(sent) == 3
    finally:
        _durability._runtimes.pop()


def test_a_claude_query_is_a_turn_and_its_kedi_tools_go_to_the_hook(
    hook: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One query to Claude is a turn, named by what is asked, of a session set up how, for which
    output. A Kedi tool Claude calls inside it goes to the hook, and the turn's record answers a
    replay without Claude."""
    import sys
    from types import SimpleNamespace

    from kedi.agent_adapter.adapters.claude import ClaudeAdapter
    from kedi.agent_adapter.tools.specs import ToolSpec
    from tests.test_agent_adapters import _install_fake_claude_sdk

    events = _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]
    asked: list[str] = []

    async def query(*, prompt: str, options: Any) -> Any:
        asked.append(prompt)
        [lookup] = options.kwargs["mcp_servers"]["kedi"]["tools"]
        found = await lookup({"query": "docs"})
        yield sdk.ResultMessage(result=found["content"][0]["text"])

    setattr(sdk, "query", query)
    adapter = ClaudeAdapter(
        model="claude", mcp_servers={"docs": {"type": "http", "url": "http://docs"}}
    )
    adapter.register_tool(
        ToolSpec(
            fn=lambda query: f"found {query}",
            name="lookup",
            json_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
    )
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    try:
        assert adapter.invoke_sync(prompt="find the docs") == "found docs"
        [(_, turn, record)] = [event for event in hook.events if event[0] == "turn"]
        assert turn.adapter == "claude" and turn.unrecorded is None and turn.keeps
        assert turn.subject["prompt"] == "find the docs" and turn.subject["media"] == []
        session = turn.subject["session"]
        assert turn.subject["output"] is None
        assert session["model"] == "claude" and session["allowed_tools"] == ["mcp__kedi__lookup"]
        assert turn.subject["servers"] == {"docs": {"type": "http", "url": "http://docs"}}
        [(name, _, schema, _, risk)] = turn.subject["tools"]
        assert (name, schema["required"], risk) == ("lookup", ["query"], "mutating")
        assert turn.subject["hooks"] == {}
        [(_, call)] = [event for event in hook.events if event[0] == "harness_tool"]
        assert (call.adapter, call.tool, call.arguments) == ("claude", "lookup", {"query": "docs"})

        class Replaying(Recorder):
            async def harness_turn(self, turn: _durability._Turn, run: Any) -> Any:
                return record

        _durability._install(Replaying())
        assert adapter.invoke_sync(prompt="find the docs") == "found docs"
        assert asked == ["find the docs"] and len(events["options"]) == 2
    finally:
        _durability._runtimes.pop()


def test_a_claude_turn_with_another_tool_or_hook_is_another_turn(
    hook: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool of the same name with other arguments must not replay what the first one did."""
    from kedi.agent_adapter.adapters.claude import ClaudeAdapter
    from tests.test_agent_adapters import _install_fake_claude_sdk

    _install_fake_claude_sdk(monkeypatch)

    def watch(event: Any) -> None: ...

    for day, handlers in (("str", []), ("int", []), ("int", [watch])):
        adapter = ClaudeAdapter(model="claude")
        for handler in handlers:
            adapter.on("pre_tool_use")(handler)
        source = f"@look(day: {day}) -> str:\n  = sunny\n> use: look\n[x] << Go.\n"
        compile_program(parse_program(source), agent=adapter).run_main()
    text, number, hooked = [turn.subject for turn in hook.of("turn")]
    assert text["tools"] != number["tools"] and number["tools"] == hooked["tools"]
    assert not any(number["hooks"].values())
    assert "watch" in hooked["hooks"]["pre_tool_use"][0]


def test_a_claude_turn_that_reads_other_settings_is_another_turn(
    hook: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Which files and which environment Claude Code reads decide what it answers."""
    from kedi.agent_adapter.adapters.claude import ClaudeAdapter
    from tests.test_agent_adapters import _install_fake_claude_sdk

    _install_fake_claude_sdk(monkeypatch)
    for settings in ("", "setting_sources: `['project']`", "env: `{'LEVEL': 'high'}`", "cwd: /"):
        source = f"> settings:\n    {settings}\n" if settings else ""
        program = parse_program(f"{source}[x] << Go.\n")
        compile_program(program, agent=ClaudeAdapter(model="claude")).run_main()
    sessions = [turn.subject["session"] for turn in hook.of("turn")]
    assert len(sessions) == 4 and all(sessions.count(session) == 1 for session in sessions)


@pytest.mark.parametrize("compacts", [True, False])
def test_a_replayed_claude_turn_still_says_that_it_compacted(
    hook: Recorder, monkeypatch: pytest.MonkeyPatch, compacts: bool
) -> None:
    """A session that was compacted may have lost its instructions, so the next turn gives them
    again, also when this turn is replayed from its record."""
    import sys
    from types import SimpleNamespace

    from kedi.agent_adapter.adapters.claude import ClaudeAdapter
    from kedi.agent_adapter.conversation import (
        SESSION_INSTRUCTIONS,
        AdapterConversationContext,
        session_instructions,
    )
    from tests.test_agent_adapters import _install_fake_claude_sdk

    _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]

    async def query(*, prompt: str, options: Any) -> Any:
        if compacts:
            yield sdk.SystemMessage(subtype="compact_boundary", data={})
        yield sdk.ResultMessage(result="done")

    setattr(sdk, "query", query)
    adapter = ClaudeAdapter(model="claude")

    def told() -> Any:
        conversation = AdapterConversationContext()
        with adapter.conversation_scope(conversation):
            assert adapter.invoke_sync(prompt="go", instructions="Be brief.") == "done"
        return conversation.result_state[SESSION_INSTRUCTIONS]

    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    try:
        expected = None if compacts else session_instructions("Be brief.")
        assert told() == expected
        [record] = [event[2] for event in hook.events if event[0] == "turn"]

        class Replaying(Recorder):
            async def harness_turn(self, turn: _durability._Turn, run: Any) -> Any:
                return record

        _durability._install(Replaying())
        assert told() == expected
    finally:
        _durability._runtimes.pop()


def test_a_claude_query_made_inside_a_turn_does_not_take_the_turns_name(
    hook: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A query made while a turn runs (a handler asking Claude) is part of that turn. The turn's
    name is for the turn's own sessions: taking it, the inner query would find the turn's first
    session there and be sent as a continue of it."""
    from types import SimpleNamespace

    from kedi.agent_adapter.adapters.claude import ClaudeAdapter
    from tests.test_agent_adapters import _install_fake_claude_sdk

    events = _install_fake_claude_sdk(monkeypatch)  # it has no sessions to look up: none is
    adapter = ClaudeAdapter(model="claude")
    notes = _durability._TurnNotes(active=True, adapter="claude", name="run:turn")
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    token = _durability._turn_notes.set(notes)
    try:
        assert asyncio.run(adapter.invoke(prompt="inner")) == "plain claude text"
    finally:
        _durability._turn_notes.reset(token)
        _durability._runtimes.pop()
    assert events["prompts"][-1]["prompt"] == "inner" and not notes.kept
    assert [event for event in hook.events if event[0] == "turn"] == []


def test_each_attempt_at_a_claude_turn_runs_on_a_session_named_from_the_turn() -> None:
    """A Claude Code process outlives a Kedi process that dies, and goes on writing the session
    it has (seen live). So every attempt at a durable run's turn gets a session of its own,
    named from the name the run gives the turn: found again with nothing recorded, and never
    one that another process still writes. A continue takes the cut attempt's session up to
    its last tool result that is not an error: after it comes what the surviving process wrote
    (the cut call refused), which a continue would obey."""
    from dataclasses import dataclass, replace
    from types import SimpleNamespace
    from uuid import NAMESPACE_URL, uuid5

    from kedi.agent_adapter.adapters.claude.messages import _CONTINUE, _turn_attempt

    @dataclass
    class Options:
        resume: str | None = None
        session_id: str | None = None
        fork_session: bool = False
        resume_session_at: str | None = None

    def session(attempt: int) -> str:
        return str(uuid5(NAMESPACE_URL, f"kedi:run:turn:{attempt}"))

    def entry(uuid: str, kind: str, content: Any) -> Any:
        return SimpleNamespace(uuid=uuid, type=kind, message={"content": content})

    def result(error: bool) -> list[dict[str, Any]]:
        return [{"type": "tool_result", "tool_use_id": "t", "content": "x", "is_error": error}]

    held: dict[str, list[Any]] = {}
    sdk = SimpleNamespace(
        get_session_info=lambda found: found if found in held else None,
        get_session_messages=lambda found: held[found],
    )
    plain = Options()
    # No durable run names the turn: it runs as it always did.
    assert _turn_attempt(sdk, plain, "ask", None) == (plain, "ask")
    assert _turn_attempt(sdk, plain, "ask", _durability._TurnNotes()) == (plain, "ask")
    notes = _durability._TurnNotes(name="run:turn")
    assert _turn_attempt(sdk, plain, "ask", notes) == (Options(session_id=session(0)), "ask")
    # A conversation's session is forked for the turn, not written to.
    later = replace(plain, resume="earlier turn")
    first = Options(resume="earlier turn", session_id=session(0), fork_session=True)
    assert _turn_attempt(sdk, later, "ask", notes) == (first, "ask") and not notes.kept

    def continued(attempt: int, kept_until: str | None) -> Options:
        return Options(session(attempt - 1), session(attempt), True, kept_until)

    # The first attempt was cut in its second call; the surviving process went on by itself.
    held[session(0)] = [
        entry("u1", "user", "ask"),
        entry("a1", "assistant", [{"type": "tool_use", "id": "t", "name": "x", "input": {}}]),
        entry("u2", "user", result(error=False)),
        entry("a2", "assistant", [{"type": "tool_use", "id": "t", "name": "x", "input": {}}]),
        entry("u3", "user", result(error=True)),
        entry("a3", "assistant", [{"type": "text", "text": "I stopped."}]),
    ]
    assert _turn_attempt(sdk, later, "ask", notes) == (continued(1, "u2"), _CONTINUE)
    assert notes.kept
    # The continue was cut before any call finished: what the first attempt kept still holds.
    held[session(1)] = [*held[session(0)][:3], entry("u4", "user", _CONTINUE)]
    assert _turn_attempt(sdk, later, "ask", notes) == (continued(2, "u2"), _CONTINUE)
    # No call finished at all: the request itself, here with media beside its text.
    held[session(2)] = [
        entry("u1", "user", [{"type": "image"}, {"type": "text", "text": "ask"}]),
        entry("a1", "assistant", [{"type": "tool_use", "id": "t", "name": "x", "input": {}}]),
        entry("u2", "user", result(error=True)),
    ]
    assert _turn_attempt(sdk, later, "ask", notes) == (continued(3, "u1"), _CONTINUE)
    # A session with nothing to keep is forked whole.
    held[session(3)] = [entry("a1", "assistant", [{"type": "text", "text": "hello"}])]
    assert _turn_attempt(sdk, later, "ask", notes) == (continued(4, None), _CONTINUE)


def test_without_a_hook_a_bridge_turn_runs_directly() -> None:
    assert _durability._active() is None
    adapter = _bridge([])
    try:
        assert run(BRIDGED, adapter, agent=True) == "done / done"
    finally:
        adapter.close()


def test_a_synchronous_turn_records_and_replays_what_it_did_in_kedi() -> None:
    """Codex runs its turns from synchronous code too: the same record, and the same replay."""
    from types import SimpleNamespace

    from kedi.agent_adapter.invocation import (
        InvocationUsage,
        observe_invocations,
        report_invocation,
    )
    from kedi.run_budget import RunBudget, admit_run_operation, run_budget_scope

    recorder = Recorder()
    _durability._install(recorder)
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    try:
        notes = _durability._TurnNotes()

        def turn() -> str:
            admit_run_operation("request")
            report_invocation(InvocationUsage(requests=1))
            return "answer"

        assert _durability._harness_turn_sync("codex", {"x": 1}, notes, turn) == "answer"
        [(_, call, record)] = [e for e in recorder.events if e[0] == "turn"]
        assert call.adapter == "codex" and call.unrecorded is None
        assert [kind for kind, _ in record.events] == ["admit", "usage"]

        class Replaying(Recorder):
            def harness_turn_sync(self, turn: _durability._Turn, send: Any) -> Any:
                return record

        _durability._install(Replaying())
        reports: list[Any] = []
        with (
            run_budget_scope(RunBudget(request_limit=5)) as ledger,
            observe_invocations(reports.append),
        ):
            assert (
                _durability._harness_turn_sync("codex", {"x": 1}, notes, lambda: "not run")
                == "answer"
            )
            assert ledger is not None and ledger.spent("request") == 1 and len(reports) == 1
        # Without notes (no durable run when the harness started), the turn just runs.
        assert _durability._harness_turn_sync("codex", {}, None, lambda: "plain") == "plain"
    finally:
        _durability._runtimes.pop()
        _durability._uninstall()


def _fake_codex(tmp_path: Any, name: str, turns: Any = None) -> tuple[Any, Any]:
    import json
    import sys
    from pathlib import Path

    from kedi.agent_adapter.adapters.codex import CodexAdapter

    server = Path(__file__).parent / "files" / "fake_codex_app_server.py"
    log = tmp_path / f"{name}.jsonl"
    env = {"KEDI_CODEX_FAKE_LOG": str(log)}
    if turns is not None:
        env["KEDI_CODEX_FAKE_TURNS"] = json.dumps(turns)
    adapter = CodexAdapter(
        command=(sys.executable, str(server)),
        env=env,
        request_timeout=5,
        turn_timeout=5,
    )
    return adapter, log


CONVERSATION = """> history: enabled
[a] << first
[b] << second
= <a> | <b>
"""


@pytest.mark.parametrize("runs", ["sync", "async"])
@pytest.mark.parametrize(
    ("prompt", "seconds", "error", "stays"),
    [
        pytest.param("timeout", 0.5, "deadline", True, id="cut"),
        pytest.param("failed-turn", None, "failed", True, id="failed"),
        pytest.param('tool:audit:{"path":"a"}', None, "OSError", False, id="a tool's error"),
    ],
)
def test_a_durable_run_keeps_a_turn_that_codex_did_not_finish(
    tmp_path: Any, prompt: str, seconds: float | None, error: str, stays: bool, runs: str
) -> None:
    """A run that is started again goes on with it in its thread. The next turn of this process
    does not find it there. A turn that Codex finished leaves at once: it answered without what
    ended the run."""
    import json
    import time
    from types import SimpleNamespace

    from kedi.agent_adapter.conversation import ConversationState
    from kedi.agent_adapter.execution import run_sync, use_run_deadline
    from kedi.agent_adapter.hooks import HookExecutionError
    from kedi.agent_adapter.tools.specs import ToolSpec

    def audit(path: str) -> None:
        raise HookExecutionError(event="pre_tool_use", handler_name="audit", cause=OSError(path))

    _durability._install(Recorder())
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    adapter, log = _fake_codex(tmp_path, "kept")
    conversation = ConversationState(session_id="kept")

    def ask(text: str) -> str:
        with conversation.adapter_turn("codex") as turn, adapter.conversation_scope(turn):
            if runs == "sync":
                return adapter.invoke_sync(prompt=text)
            return run_sync(adapter.invoke(prompt=text))

    def sent() -> list[str]:
        methods = [json.loads(line).get("method", "") for line in log.read_text().splitlines()]
        return [m for m in methods if m in ("turn/start", "thread/revert")]

    try:
        with adapter.tool_scope((ToolSpec(fn=audit, name="audit", risk="read_only"),)):
            ask("first")
            deadline = None if seconds is None else time.monotonic() + seconds
            with use_run_deadline(deadline), pytest.raises(Exception, match=error):
                ask(prompt)
            left = [] if stays else ["thread/revert"]
            assert sent() == ["turn/start", "turn/start", *left]
            ask("third")
            assert sent() == ["turn/start", "turn/start", "thread/revert", "turn/start"]
    finally:
        _durability._runtimes.pop()
        _durability._uninstall()
        adapter.close()


def test_a_replayed_codex_turn_restores_its_thread_for_the_next_turn(tmp_path: Any) -> None:
    """A Codex turn is a harness turn. Replayed in a new process (a new app server), it gives the
    conversation the thread it ran on, and the next, live, turn resumes that thread."""
    import json

    recorder = Recorder()
    _durability._install(recorder)
    first, _ = _fake_codex(tmp_path, "first")
    try:
        answer = compile_program(parse_program(CONVERSATION), agent=first).run_main()
    finally:
        _durability._uninstall()
        first.close()
    turns = [event for event in recorder.events if event[0] == "turn"]
    assert len(turns) == 2 and turns[0][1].adapter == "codex"
    recorded = turns[0][2]
    thread = recorded.value.thread_id
    assert thread and turns[1][2].value.thread_id == thread

    class FirstReplayed(Recorder):
        def harness_turn_sync(self, turn: _durability._Turn, send: Any) -> Any:
            if turn.subject["thread"]:
                return super().harness_turn_sync(turn, send)
            return recorded

    _durability._install(FirstReplayed())
    second, log = _fake_codex(tmp_path, "second")
    try:
        assert compile_program(parse_program(CONVERSATION), agent=second).run_main() == answer
    finally:
        _durability._uninstall()
        second.close()
    messages = [json.loads(line) for line in log.read_text().splitlines()]
    starts = [m for m in messages if m.get("method") == "turn/start"]
    assert len(starts) == 1 and starts[0]["params"]["threadId"] == thread
    assert not [m for m in messages if m.get("method") == "thread/start"]


def test_a_kedi_procedure_codex_calls_inside_its_turn_is_handed_to_the_hook(
    hook: Recorder, tmp_path: Any
) -> None:
    source = """```
CALLED = []
```
@lookup_city(city: str) -> str:
  > tool:
      risk: read_only
  `CALLED.append(city)`
  = <city>: sunny
> use: lookup_city
[w] << tool:lookup_city:{"city": "Ankara"}
= <`len(CALLED)`>
"""
    adapter, _ = _fake_codex(tmp_path, "procedure")
    try:
        compile_program(parse_program(source), agent=adapter).run_main()
    finally:
        adapter.close()
    [call] = hook.of("harness_tool")
    assert (call.adapter, call.tool, dict(call.arguments)) == (
        "codex",
        "lookup_city",
        {"city": "Ankara"},
    )
    assert call.procedure and call.risk == "read_only" and call.call_id is None
    [turn] = hook.of("turn")
    assert turn.notes is call.notes and not turn.notes.kept  # a turn sent, not resumed
    assert turn.keeps  # and Codex can go on with it
    # The turn calls its tool by name, as a hook replaying a recorded call does: outside the
    # turn's run, the call is not handed to the hook again.
    assert turn.call("lookup_city", {"city": "Izmir"}, None) == "Izmir: sunny"
    assert len(hook.of("harness_tool")) == 1


def test_a_turns_tool_is_handed_to_the_hook_only_while_its_turn_runs(hook: Recorder) -> None:
    """Sync and async tools alike: inside the turn the call is the hook's, and runs outside the
    turn's notes; outside the turn it runs as it is."""
    import asyncio

    from kedi.agent_adapter.tools.specs import ToolSpec

    seen: list[Any] = []

    def sync_tool(x: str) -> str:
        seen.append(_durability._turn_notes.get())
        return f"sync {x}"

    async def async_tool(x: str) -> str:
        seen.append(_durability._turn_notes.get())
        return f"async {x}"

    sync = _durability._turn_tool(ToolSpec(name="s", fn=sync_tool), "c1")
    awaited = _durability._turn_tool(ToolSpec(name="a", fn=async_tool))
    assert sync.fn(x="1") == "sync 1" and asyncio.run(awaited.fn(x="2")) == "async 2"
    notes = _durability._TurnNotes(active=True, adapter="rpc")
    token = _durability._turn_notes.set(notes)
    try:
        assert sync.fn(x="3") == "sync 3" and asyncio.run(awaited.fn(x="4")) == "async 4"
    finally:
        _durability._turn_notes.reset(token)
    assert seen == [None, None, None, None]
    calls = hook.of("harness_tool")
    assert [(c.tool, dict(c.arguments), c.call_id, c.notes) for c in calls] == [
        ("s", {"x": "3"}, "c1", notes),
        ("a", {"x": "4"}, None, notes),
    ]
    _durability._uninstall()
    assert _durability._turn_tool(sync) is sync  # no hook: nothing to hand calls to


def test_inside_a_turn_python_and_a_nested_harness_run_are_part_of_it() -> None:
    """A judge's Python, or a harness run a tool starts, inside a turn: not units of their own,
    and what a nested run does in Kedi joins the outer turn's notes."""
    from contextvars import copy_context
    from types import SimpleNamespace

    recorder = Recorder()
    _durability._install(recorder)
    runtime = SimpleNamespace(current_trace_frames=lambda: ())
    _durability._runtimes.append(runtime)  # type: ignore[arg-type]
    try:
        outer = _durability._TurnNotes()

        def turn() -> Any:
            ran = _durability._python(runtime, "inline", "1", {}, lambda: "python")  # type: ignore[arg-type]
            nested = _durability._turn_notes_in(copy_context())
            inner = _durability._harness_turn_sync("rpc", {}, nested, lambda: "nested")
            return ran, nested is outer, inner

        assert _durability._harness_turn_sync("codex", {}, outer, turn) == (
            "python",
            True,
            "nested",
        )
        assert [e[0] for e in recorder.events] == ["turn"]  # one unit: the outer turn
    finally:
        _durability._runtimes.pop()
        _durability._uninstall()


def test_the_scopes_of_the_running_statement_and_assignments_reach_the_hook(
    tmp_path: Any,
) -> None:
    """A hook can compare what a call's Python can reach of the program: the scopes the statement
    sees, the caller's of an imported procedure too. Assigning an existing binding is told, by
    Kedi (`:=`) or Python, with the value that it held; a new binding is not."""
    (tmp_path / "helpers.kedi").write_text(
        "@ask(word: str) -> str:\n  [inner: list[str]] = `[word]`\n"
        "  > loop [i]: `[1]`:\n    [said] << Say hi to <word>\n    [inner] := `[said]`\n"
        "  = <`inner[0]`>\n> export:\n  ask\n"
    )

    class Looking(Recorder):
        def __init__(self) -> None:
            super().__init__()
            self.scopes: list[list[tuple[Any, dict[str, Any]]]] = []

        async def model_request(self, request: Any, send: Any) -> Any:
            self.scopes.append(_durability._scopes())
            return await send()

        def assigned(self, owner: dict[str, Any], name: str, previous: Any) -> None:
            self.events.append(("assigned", name, owner, previous))

    looking = Looking()
    assert _durability._scopes() == []
    _durability._install(looking)
    try:
        runtime = compile_program(
            parse_program(
                "> import: helpers\n[outer: list[int]] = `[1]`\n[n: int] = `1`\n"
                "[r] = <ask(a)>\n```\nn = n + 1\n```\n= <r> <n>\n",
                source_path=str(tmp_path / "main.kedi"),
            ),
            adapter=PydanticAdapter(scripted_pydantic()),
        )
        assert runtime.run_main() == "hi 2"
    finally:
        _durability._uninstall()
    [scopes] = looking.scopes
    names = [[name for name in dict.keys(scope) if name != "args"] for _, scope in scopes]
    # The loop's iteration, the procedure, the module's top level; then the main program's.
    assert names[:2] == [["i", "said"], ["word", "inner"]] and "outer" in names[-1]
    module, program = scopes[0][0], scopes[-1][0]
    assert module is not runtime and program is runtime
    assigned = [event[1:] for event in looking.events if event[0] == "assigned"]
    assert [(name, previous) for name, _, previous in assigned] == [("inner", ["a"]), ("n", 1)]
    # The scopes are the program's own, though the request ran in a job with a copy of them.
    assert assigned[0][1] is scopes[1][1] and assigned[1][1] is scopes[-1][1]


def test_the_end_of_python_code_is_told_before_its_bindings_get_their_values() -> None:
    """The values of a line get into the bindings at once for what waits from there on."""
    held: list[Any] = []

    class Looking(Recorder):
        def writes_back(self) -> None:
            _, scope = _durability._scopes()[-1]
            held.append(("over", scope["n"], scope["m"]))

        def assigned(self, owner: dict[str, Any], name: str, previous: Any) -> None:
            held.append((name, previous, owner[name]))

    _durability._install(Looking())
    try:
        runtime = compile_program(
            parse_program("[n: int] = `1`\n[m: int] = `2`\n`n, m = m, n`\n= <n> <m>\n"),
            adapter=PydanticAdapter(scripted_pydantic()),
        )
        assert runtime.run_main() == "2 1"
    finally:
        _durability._uninstall()
    assert held == [("over", 1, 2), ("n", 1, 2), ("m", 2, 1)]


def test_a_statement_that_binds_a_value_is_told_around_the_value_and_the_binding() -> None:
    """What runs beside the statement finds the value in the binding only once that is over. (Of a
    text, whose lines are only parts, nothing is told.)"""

    class Looking(Recorder):
        def __init__(self) -> None:
            super().__init__()
            self.bound: list[tuple[str, Any, Any]] = []

        @contextmanager
        def binding(self, frames: Any) -> Any:
            first = len(self.events)
            yield
            [run] = [event[1] for event in self.events[first:]]
            assert run.frames[:-1] == frames
            _, scope = _durability._scopes()[-1]
            self.bound.append((frames[-1].kind, dict.get(scope, "a"), dict.get(scope, "b")))

    looking = Looking()
    _durability._install(looking)
    try:
        runtime = compile_program(
            parse_program(
                "[a: int] = `1`\n[b: int] = ```\nreturn a + 1\n```\n"
                "[a] := `b + 1`\n[b] := ```\nreturn 5\n```\n"
                "[text] = <`a`> and <`b`>\n= <text>\n"
            ),
            adapter=PydanticAdapter(scripted_pydantic()),
        )
        assert runtime.run_main() == "3 and 5"
    finally:
        _durability._uninstall()
    assert looking.bound == [
        ("variable_init", 1, None),
        ("variable_init_block", 1, 2),
        ("assignment", 3, 2),
        ("assignment_block", 3, 5),
    ]


def test_a_request_is_told_where_it_is_made_with_the_future_it_ends_with() -> None:
    """The line is over before the request it left behind, and the program is not."""
    line_is_over = Event()

    def model(messages: Any, info: Any) -> ModelResponse:
        assert line_is_over.wait(30)
        return ModelResponse(parts=[TextPart("hi")])

    class Looking(Recorder):
        def python(self, run: _durability._PythonRun, execute: Any) -> Any:
            assert not self.of("requested")
            value = execute()
            [left] = self.of("requested")
            assert not left.done()
            line_is_over.set()
            return value

    looking = Looking()
    _durability._install(looking)
    try:
        source = (
            "@greet(word: str) -> str:\n  [said] << Say hi to <word>\n  = greeted <word>\n"
            "[r: str] = `greet('you')`\n[b] << Name a fruit\n= <r> / <b>\n"
        )
        assert run(source, PydanticAdapter(FunctionModel(model)), agent=False) == "greeted you / hi"
    finally:
        _durability._uninstall()
    assert [future.done() for future in looking.of("requested")] == [True, True]


def test_a_wait_for_an_answer_that_has_not_come_is_told() -> None:
    """Not one that is there, nor what Kedi waits for to end the program."""

    class Looking(Recorder):
        @contextmanager
        def waits(self) -> Any:
            self.events.append(("waits", "begins"))
            asked.set()
            yield
            self.events.append(("waits", "ends"))

    asked, looking = Event(), Looking()

    def model(messages: Any, info: Any) -> ModelResponse:
        assert asked.wait(30)
        return ModelResponse(parts=[TextPart("hi")])

    _durability._install(looking)
    try:
        source = "[a] << Name a fruit\n[b: str] = `a + a`\n[c: str] = `a + b`\n= <c>\n"
        assert run(source, PydanticAdapter(FunctionModel(model)), agent=False) == "hihihi"
    finally:
        _durability._uninstall()
    assert looking.of("waits") == ["begins", "ends"]


def test_a_step_for_a_tool_of_a_harness_is_handed_over_as_part_of_its_turn() -> None:
    """The program's hooks and approval handler run inside the turn for a tool of the harness's
    own: they are the turn's, and the hook runs them."""
    from types import SimpleNamespace

    from kedi.agent_adapter.approvals.policy import (
        ApprovalDecision,
        ApprovalPolicy,
        ApprovalRequest,
        resolve_tool_approval,
        resolve_tool_approval_async,
    )

    class Told:
        def __call__(self, request: Any) -> ApprovalDecision:
            return ApprovalDecision.allow(reason="yes")

        def restore(self, request: Any, decision: Any) -> None: ...

    async def answer() -> str:
        return "async chain"

    policy = ApprovalPolicy.dynamic(Told())
    request = ApprovalRequest.create(
        tool_name="shell",
        arguments={},
        risk="mutating",
        adapter_shortname="jsonrpc",
        description=None,
        metadata=None,
    )

    def handler(event: Any) -> None: ...

    event = SimpleNamespace(event="pre_tool_use")
    recorder = Recorder()
    _durability._install(recorder)
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    notes = _durability._TurnNotes(active=True, adapter="rpc")
    token = _durability._turn_notes.set(notes)
    try:
        assert _durability._hook_event(event, (handler,), lambda: "chain") == "chain"
        ran = _durability._hook_event_async(event, (handler,), answer)
        assert asyncio.run(ran) == "async chain"
        assert resolve_tool_approval(policy, request).reason == "yes"
        assert asyncio.run(resolve_tool_approval_async(policy, request)).reason == "yes"
        steps = recorder.of("turn_step")
        hooks, approval = "pre_tool_use hooks of the rpc turn", "approval of shell of the rpc turn"
        assert [step.label for step in steps] == [hooks, hooks, approval, approval]
        assert [step.code for step in steps] == [(handler,)] * 2 + [(policy.handler,)] * 2
        assert all(step.notes is notes for step in steps)
        # Outside a turn they are units of their own.
        _durability._turn_notes.set(None)
        assert resolve_tool_approval(policy, request).reason == "yes"
        other = ApprovalPolicy.dynamic(lambda _: ApprovalDecision.allow())
        assert resolve_tool_approval(other, request).decision == "allow"
        assert [call.handler for call in recorder.of("approval")] == [policy.handler, other.handler]
    finally:
        _durability._turn_notes.reset(token)
        _durability._runtimes.pop()
        _durability._uninstall()


def _interrupted_second_turn(
    tmp_path: Any, turns: Any, source: str = CONVERSATION
) -> tuple[Any, list[Any], bool]:
    """The conversation's first turn replays; an earlier attempt started its second and never
    finished it. ``turns`` is what Codex's thread holds, newest first. Returns the answer, what
    the app server was sent, and whether the resumed turn said the thread keeps the attempt."""
    import json

    recorder = Recorder()
    _durability._install(recorder)
    first, _ = _fake_codex(tmp_path, "first")
    try:
        compile_program(parse_program(source), agent=first).run_main()
    finally:
        _durability._uninstall()
        first.close()
    recorded = next(event[2] for event in recorder.events if event[0] == "turn")

    kept: list[bool] = []

    class Resumed(Recorder):
        def harness_turn_sync(self, turn: _durability._Turn, send: Any) -> Any:
            if not turn.subject["thread"]:
                return recorded
            record = send(True)
            kept.append(turn.notes.kept)
            return record

    _durability._install(Resumed())
    second, log = _fake_codex(tmp_path, "second", turns)
    try:
        answer = compile_program(parse_program(source), agent=second).run_main()
        sent = [json.loads(line) for line in log.read_text().splitlines()]
        return answer, sent, kept[0]
    finally:
        _durability._uninstall()
        second.close()


RECORDED_FIRST = {"id": "turn-1", "status": "completed", "items": []}


def test_an_interrupted_codex_turn_continues_on_its_thread(tmp_path: Any) -> None:
    from kedi.agent_adapter.adapters.codex.adapter import _CONTINUE

    cut = {"id": "turn-9", "status": "interrupted", "items": []}
    _, messages, kept = _interrupted_second_turn(tmp_path, [cut, RECORDED_FIRST])
    [start] = [m for m in messages if m.get("method") == "turn/start"]
    assert start["params"]["input"] == [{"type": "text", "text": _CONTINUE}]
    assert kept  # the calls the attempt finished are in the thread


def test_codex_is_told_what_the_earlier_calls_of_its_turn_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its model reads nothing of the calls it made from a script that was cut."""
    from kedi.agent_adapter.adapters.codex import adapter

    call = _durability._EarlierCall
    monkeypatch.setattr(adapter, "_EARLIER_LENGTH", 20)
    message = adapter._continue_message(
        (
            call('record({"city": "Rome"})', "returned", "21 C, and this is the oldest"),
            call('record({"city": "Oslo"})', "returned", "4 C"),
            call('photo({"city": "Oslo"})', "returned"),
            call('measure({"city": "x"})', "failed", "ValueError: no x"),
            call('measure({"city": "y"})', "failed", "ValueError: no city of that name"),
            call('measure({"city": "Bergen"})', "cut"),
        )
    )
    assert message.split("\n\n") == [
        adapter._CONTINUE,
        adapter._EARLIER,
        '1. record({"city": "Rome"}) finished. What it returned cannot be repeated here.',
        '2. record({"city": "Oslo"}) finished. What it returned:\n4 C',
        '3. photo({"city": "Oslo"}) finished. What it returned cannot be repeated here.',
        '4. measure({"city": "x"}) failed. Its error:\nValueError: no x',
        '5. measure({"city": "y"}) failed. Its error cannot be repeated here.',
        '6. measure({"city": "Bergen"}) was interrupted. Make it again if you still need it.',
    ]
    assert adapter._continue_message(()) == adapter._CONTINUE


def test_an_interrupted_codex_turn_that_never_reached_its_thread_is_sent_as_written(
    tmp_path: Any,
) -> None:
    _, messages, kept = _interrupted_second_turn(tmp_path, [RECORDED_FIRST])
    [start] = [m for m in messages if m.get("method") == "turn/start"]
    assert start["params"]["input"] == [{"type": "text", "text": "second"}]
    assert not kept


def test_an_interrupted_codex_turn_on_a_fork_is_sent_as_written(tmp_path: Any) -> None:
    """Another effort sends the turn to a fork, and the cut attempt's fork is not known."""
    source = CONVERSATION.replace("[b]", "> effort: high\n[b]")
    _, messages, kept = _interrupted_second_turn(tmp_path, [RECORDED_FIRST], source)
    [start] = [m for m in messages if m.get("method") == "turn/start"]
    assert start["params"]["input"] == [{"type": "text", "text": "second"}]
    assert [m["params"]["threadId"] for m in messages if m.get("method") == "thread/fork"] == [
        "thread-1"
    ]
    assert not kept


def test_an_invalid_answer_that_was_never_recorded_goes_back_to_codex(tmp_path: Any) -> None:
    done = {
        "id": "turn-9",
        "status": "completed",
        "items": [{"type": "agentMessage", "text": "3 November"}],
    }
    source = CONVERSATION.replace("[b] << second", ">> second [answer: str]").replace("<b>", "ok")
    answer, messages, kept = _interrupted_second_turn(tmp_path, [done, RECORDED_FIRST], source)
    [start] = [m for m in messages if m.get("method") == "turn/start"]
    assert "does not match the required schema" in start["params"]["input"][0]["text"]
    assert answer.endswith("| ok") and kept


def test_a_codex_turn_finished_but_never_recorded_is_taken_from_its_thread(tmp_path: Any) -> None:
    done = {
        "id": "turn-9",
        "status": "completed",
        "items": [{"type": "agentMessage", "text": "kept"}],
    }
    answer, messages, kept = _interrupted_second_turn(tmp_path, [done, RECORDED_FIRST])
    assert answer.endswith("| kept") and kept
    assert not [m for m in messages if m.get("method") == "turn/start"]


@pytest.mark.parametrize(
    ("turns", "message"),
    [
        ([], "no longer holds the last turn this run recorded"),
        ("not a list", "returned no turns"),
        (
            [{"id": "turn-9", "status": "completed", "items": []}, RECORDED_FIRST],
            "does not hold its answer",
        ),
    ],
)
def test_a_codex_thread_that_cannot_tell_how_the_turn_ended_stops_the_run(
    tmp_path: Any, turns: Any, message: str
) -> None:
    with pytest.raises(Exception, match=message):
        _interrupted_second_turn(tmp_path, turns)


def test_an_interrupted_async_codex_turn_without_a_thread_is_sent_as_written(tmp_path: Any) -> None:
    from types import SimpleNamespace

    class Resumed(Recorder):
        async def harness_turn(self, turn: _durability._Turn, send: Any) -> Any:
            return await send(True)

    _durability._install(Resumed())
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    adapter, _ = _fake_codex(tmp_path, "async")
    try:
        assert asyncio.run(adapter.invoke(prompt="hello")) == '{"answer": "hello"}'
    finally:
        _durability._runtimes.pop()
        _durability._uninstall()
        adapter.close()


def test_an_async_codex_turn_finished_but_never_recorded_is_taken_from_its_thread(
    tmp_path: Any,
) -> None:
    import json
    from types import SimpleNamespace

    from kedi.agent_adapter.conversation import AdapterConversationContext

    class Resumed(Recorder):
        async def harness_turn(self, turn: _durability._Turn, send: Any) -> Any:
            return await send(True)

    def ask(adapter: Any, prompt: str, conversation: AdapterConversationContext) -> Any:
        try:
            with adapter.conversation_scope(conversation):
                return asyncio.run(adapter.invoke(prompt=prompt))
        finally:
            adapter.close()

    done = {
        "id": "turn-9",
        "status": "completed",
        "items": [{"type": "agentMessage", "text": "kept"}],
    }
    first = AdapterConversationContext()
    ask(_fake_codex(tmp_path, "first")[0], "first", first)
    _durability._install(Resumed())
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    adapter, log = _fake_codex(tmp_path, "second", [done, RECORDED_FIRST])
    try:
        later = AdapterConversationContext(resume_state=first.result_state)
        assert ask(adapter, "second", later) == "kept"
    finally:
        _durability._runtimes.pop()
        _durability._uninstall()
    sent = [json.loads(line).get("method") for line in log.read_text().splitlines()]
    assert "thread/turns/list" in sent and "turn/start" not in sent


class Stopping(Recorder):
    """The run stops in a harness turn: in a Kedi tool of it, or in an approval for one of its
    own."""

    def _stop(self, notes: Any) -> Any:
        notes.stopped.set()
        raise RuntimeError("the run stopped")

    def harness_tool_sync(self, call: _durability._TurnCall, run: Any) -> Any:
        return self._stop(call.notes)

    async def turn_step_async(self, step: _durability._TurnStep, run: Any) -> Any:
        return self._stop(step.notes)


STOPPED_IN = {
    "a tool": """@lookup_city(city: str) -> str:
  = <city>: sunny
> use: lookup_city
[w] << tool:lookup_city:{"city": "Ankara"}
= <w>
""",
    "an approval": """```
from kedi.agent_adapter.approvals.policy import ApprovalDecision

def approve(request):
    return ApprovalDecision.allow()
```
> approval: `approve`
[w] << approval:command-write
= <w>
""",
}


def _ended_unanswered(log: Any) -> bool:
    """Whether the app server's turn was interrupted, and its request to Kedi got no answer."""
    import json

    sent = [json.loads(line) for line in log.read_text().splitlines()]
    turns = [m["method"] for m in sent if m.get("method", "").startswith("turn/")]
    return turns == ["turn/start", "turn/interrupt"] and all("method" in m for m in sent)


@pytest.mark.parametrize("where", STOPPED_IN)
def test_a_codex_turn_ends_where_the_run_stops(tmp_path: Any, where: str) -> None:
    """Codex reads no answer to the call: its model would go on from the error, and its thread
    would hold what it made of that."""
    _durability._install(Stopping())
    adapter, log = _fake_codex(tmp_path, "stopped")
    try:
        with pytest.raises(asyncio.CancelledError):  # the hook says what stopped the run
            compile_program(parse_program(STOPPED_IN[where]), agent=adapter).run_main()
    finally:
        _durability._uninstall()
        adapter.close()
    assert _ended_unanswered(log)


def test_an_async_codex_turn_ends_where_the_run_stops(tmp_path: Any) -> None:
    from types import SimpleNamespace

    from kedi.agent_adapter.tools.specs import ToolSpec

    _durability._install(Stopping())
    _durability._runtimes.append(SimpleNamespace(current_trace_frames=lambda: ()))  # type: ignore[arg-type]
    adapter, log = _fake_codex(tmp_path, "async")
    adapter.register_tool(ToolSpec(fn=lambda city: city, name="lookup_city"))
    try:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(adapter.invoke(prompt='tool:lookup_city:{"city": "Ankara"}'))
    finally:
        _durability._runtimes.pop()
        _durability._uninstall()
        adapter.close()
    assert _ended_unanswered(log)


def test_claude_gets_no_answer_once_the_run_stopped_in_its_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool or a hook that would answer waits for the turn's end instead, which cancels it."""
    from types import SimpleNamespace

    from kedi.agent_adapter.adapters.claude.fatal_errors import fatal_hook_guard
    from kedi.agent_adapter.adapters.claude.tools import _claude_sdk_tool
    from kedi.agent_adapter.tools.specs import ToolSpec

    def fails() -> None:
        raise RuntimeError("the run stopped")

    async def denies(*_: Any) -> dict[str, Any]:
        return {"denied": True}

    async def raises(*_: Any) -> dict[str, Any]:
        raise RuntimeError("the run stopped")

    sdk = SimpleNamespace(tool=lambda **_: lambda fn: fn)
    tool = _claude_sdk_tool(sdk, ToolSpec(fn=fails, name="fails"))
    callbacks = [
        lambda: tool({}),
        lambda: fatal_hook_guard(denies)({}, None, None),
        lambda: fatal_hook_guard(raises)({}, None, None),
    ]

    async def answered(call: Any) -> bool:
        running = asyncio.ensure_future(call())
        done, _ = await asyncio.wait({running}, timeout=0.05)
        if not done:
            running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        return bool(done)

    notes = _durability._TurnNotes(active=True, adapter="claude")
    token = _durability._turn_notes.set(notes)
    try:
        assert [asyncio.run(answered(call)) for call in callbacks] == [True] * 3
        notes.stopped.set()
        assert [asyncio.run(answered(call)) for call in callbacks] == [False] * 3
        # Nothing ended the turn (a query inside another turn has no end of its own).
        monkeypatch.setattr(_durability, "_TURN_END_WAIT", 0)
        assert [asyncio.run(answered(call)) for call in callbacks] == [True] * 3
    finally:
        _durability._turn_notes.reset(token)
