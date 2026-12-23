"""A job that waits for another one lets it run.

An engine runs a bounded number of jobs at a time. One of them can come to wait for the answer of
another in the middle of its code: a tool of its request makes a request, Python in a map's body
reads an answer. When all of them did, what they waited for never got a worker, and the program hung.
"""

from __future__ import annotations

import asyncio
import contextvars
import random
import re
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.engine import JobManagerEngine, ThreadEngine, waiting
from kedi.lang import compile_program, parse_program
from kedi.promise import KediPromise
from kedi.realtime.streams import KediStream, StreamBuffer

DEADLINE = 20
WORKERS = 2


def within_deadline(run: Callable[[], Any]) -> Any:
    """What ``run`` returns; one that hangs fails the test."""
    ended: list[Any] = []

    def main() -> None:
        try:
            ended.append(run())
        except Exception as error:  # noqa: BLE001 - handed to the test
            ended.append(error)

    thread = threading.Thread(target=main, daemon=True)
    thread.start()
    thread.join(DEADLINE)
    assert ended, "it hangs"
    if isinstance(ended[0], Exception):
        raise ended[0]
    return ended[0]


class Model:
    """Calls the tool a prompt names, and then answers with what that returned. It answers any
    other prompt with ``re <prompt>``. ``most``: how many of its requests were open at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open = 0
        self.most = 0

    def _count(self, change: int) -> None:
        with self._lock:
            self._open += change
            self.most = max(self.most, self._open)

    @staticmethod
    def _call(prompt: str) -> tuple[str, str] | None:
        found = re.search(r"Call (\w+)\((\w+)\)$", prompt)
        return (found[1], found[2]) if found else None

    def pydantic(self) -> PydanticAdapter:
        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self._count(1)
            await asyncio.sleep(0.01)
            self._count(-1)
            last = messages[-1].parts[-1]
            text = str(getattr(last, "content", ""))
            if last.part_kind == "tool-return":
                return ModelResponse(parts=[TextPart(text)])
            if call := self._call(text):
                return ModelResponse(parts=[ToolCallPart(call[0], {"x": call[1]})])
            return ModelResponse(parts=[TextPart(f"re {text}")])

        return PydanticAdapter(FunctionModel(respond))

    def langchain(self) -> LangChainAdapter:
        model = self

        class Scripted(BaseChatModel):
            @property
            def _llm_type(self) -> str:
                return "scripted"

            def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
                return self

            async def _agenerate(
                self,
                messages: list[BaseMessage],
                stop: Any = None,
                run_manager: Any = None,
                **_: Any,
            ) -> ChatResult:
                model._count(1)
                await asyncio.sleep(0.01)
                model._count(-1)
                return self._generate(messages)

            def _generate(
                self,
                messages: list[BaseMessage],
                stop: Any = None,
                run_manager: Any = None,
                **_: Any,
            ) -> ChatResult:
                text = str(messages[-1].text)
                message = AIMessage(text if messages[-1].type == "tool" else f"re {text}")
                if messages[-1].type != "tool" and (call := model._call(text)):
                    message = AIMessage(
                        "", tool_calls=[{"name": call[0], "args": {"x": call[1]}, "id": text}]
                    )
                return ChatResult(generations=[ChatGeneration(message=message)])

        return LangChainAdapter(Scripted())


CALLS = """> use: lookup
[a] << Call lookup(1)
[b] << Call lookup(2)
[c] << Call lookup(3)
"""
PROGRAMS = {
    # The tool of each call asks the model something itself.
    "a_request_in_a_tool": (
        "> approval: allow\n"
        "@lookup(x: str) -> str:\n"
        "  [f] << fruit <x>\n"
        "  = <f>\n" + CALLS + "= <a>, <b>, <c>\n",
        "re fruit 1, re fruit 2, re fruit 3",
    ),
    # The tool reads an answer that the program asked for after the calls.
    "a_later_answer_in_a_tool": (
        "> approval: allow\n"
        "@lookup(x: str) -> str:\n"
        "  = <late> <x>\n" + CALLS + "[late] << late\n= <a>, <b>, <c>\n",
        "re late 1, re late 2, re late 3",
    ),
    # Python in a map's body reads an answer that comes after another one.
    "a_chain_in_a_map": (
        "[a] << first\n"
        "[b] << second <a>\n"
        "[seen: list[str]] = `[]`\n"
        "> loop [i]: `range(5)`:\n"
        "  [z] = <i>\n"
        "> map:\n"
        "  [c] << <z> <b>\n"
        "  `seen.append(c)`\n"
        "= <`', '.join(sorted(seen))`>\n",
        ", ".join(f"re {i} re second re first" for i in range(5)),
    ),
    "a_chain_in_nested_maps": (
        "[a] << first\n"
        "[b] << second <a>\n"
        "[seen: list[str]] = `[]`\n"
        "> loop [i]: `range(3)`:\n"
        "  [z] = <i>\n"
        "> map:\n"
        "  > loop [j]: `range(3)`:\n"
        "    [c] << <z> <j> <b>\n"
        "  > map:\n"
        "    `seen.append(c)`\n"
        "= <`', '.join(sorted(seen))`>\n",
        ", ".join(f"re {i} {j} re second re first" for i in range(3) for j in range(3)),
    ),
    # The turns after the second one can start, but have to wait for it.
    "a_conversation": (
        "> history: enabled\n"
        "[a] << first\n"
        "[b] << second <a>\n"
        "[c] << third\n"
        "[d] << fourth\n"
        "[e] << fifth\n"
        "= <b>, <c>, <d>, <e>\n",
        "re second re first, re third, re fourth, re fifth",
    ),
}


@pytest.fixture(params=["threads", "job_manager"])
def engine(request: pytest.FixtureRequest) -> Iterator[ThreadEngine]:
    made = (
        ThreadEngine(WORKERS)
        if request.param == "threads"
        else JobManagerEngine(WORKERS, initial_concurrency=1)
    )
    yield made
    # Without waiting for jobs that hang: they fail the test that has them.
    made._pool.shutdown(wait=False)


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
@pytest.mark.parametrize("name", PROGRAMS)
def test_a_program_whose_jobs_all_wait_goes_on(
    name: str, backend: str, engine: ThreadEngine
) -> None:
    source, answer = PROGRAMS[name]
    model = Model()
    program = compile_program(parse_program(source), agent=getattr(model, backend)(), engine=engine)
    assert within_deadline(program.run_main) == answer
    assert model.most <= WORKERS


def test_an_answer_that_all_iterations_wait_for_keeps_the_others_closed() -> None:
    engine = ThreadEngine(WORKERS)
    asked, answer = threading.Event(), threading.Event()
    opened: list[int] = []

    def ask() -> str:
        asked.set()
        assert answer.wait(DEADLINE)
        return "late"

    def iteration(index: int) -> str:
        opened.append(index)
        return engine.wait(late)

    late = engine.schedule([], ask)
    jobs = [engine.schedule([], partial(iteration, index)) for index in range(20)]
    assert asked.wait(DEADLINE)
    time.sleep(0.05)
    # One more would only wait as well, and hold a thread for it.
    assert len(opened) < WORKERS
    answer.set()
    assert [job.result(DEADLINE) for job in jobs] == ["late"] * 20
    engine.shutdown()


def test_what_a_running_job_waits_for_goes_first() -> None:
    engine = ThreadEngine(1)
    order: list[str] = []
    queued = threading.Event()

    def first() -> str:
        assert queued.wait(DEADLINE)
        return engine.wait(answer)

    def named(name: str) -> str:
        order.append(name)
        return name

    job = engine.schedule([], first)
    others = [engine.schedule([], partial(named, name)) for name in ("x", "y")]
    source = engine.schedule([], partial(named, "source"))
    # Through a value made of the answer, whose own job is not ready yet.
    answer = KediPromise(engine.schedule([source], partial(named, "answer")), None).map(str)._future
    queued.set()
    assert job.result(DEADLINE) == "answer"
    assert [other.result(DEADLINE) for other in others] == ["x", "y"]
    assert order == ["source", "answer", "x", "y"]
    engine.shutdown()


def test_another_job_starts_when_all_wait_for_something_unknown() -> None:
    engine = ThreadEngine(WORKERS)
    events: list[Future[str]] = [Future(), Future()]
    jobs = [engine.schedule([], partial(engine.wait, event)) for event in events]

    def settle() -> None:
        for event in events:
            event.set_result("told")

    # Nobody can tell that they wait for this one.
    engine.schedule([], settle)
    assert [job.result(DEADLINE) for job in jobs] == ["told", "told"]
    engine.shutdown()


def test_a_job_that_waits_for_its_own_tools_work_keeps_its_place() -> None:
    engine = ThreadEngine(1)
    own: Future[str] = Future()
    waits = threading.Event()

    def tool() -> str:
        waits.set()
        with waiting(own):  # such as the end of a subagent
            return own.result(DEADLINE)

    def request() -> str:
        return tools.submit(contextvars.copy_context().run, tool).result(DEADLINE)

    tools = ThreadPoolExecutor(1)
    job = engine.schedule([], request)
    assert waits.wait(DEADLINE)
    other = engine.schedule([], lambda: "other")
    time.sleep(0.05)
    assert not other.running() and not other.done()
    own.set_result("own")
    assert (job.result(DEADLINE), other.result(DEADLINE)) == ("own", "other")
    tools.shutdown()
    engine.shutdown()


def test_without_a_thread_a_job_and_the_one_that_waits_for_it_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = ThreadEngine(1)
    queued = threading.Event()

    def first() -> str:
        assert queued.wait(DEADLINE)
        return engine.wait(answer)

    job = engine.schedule([], first)
    answer = engine.schedule([], lambda: "answer")
    start = threading.Thread.start

    def refuse(thread: threading.Thread) -> None:
        if thread.name == "kedi-llm-beside":
            raise RuntimeError("can't start new thread")
        start(thread)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", refuse)
        queued.set()
        for future in (job, answer):
            with pytest.raises(RuntimeError, match="can't start new thread"):
                future.result(DEADLINE)
    assert engine.schedule([], lambda: "next").result(DEADLINE) == "next"
    engine.shutdown()


def test_an_engine_that_shuts_down_ends_its_jobs_and_takes_no_more() -> None:
    engine = ThreadEngine(1)
    gate: Future[None] = Future()
    started = threading.Event()

    def first() -> str:
        started.set()
        return engine.wait(later)

    later = engine.schedule([gate], lambda: "never")
    job = engine.schedule([], first)
    queued = engine.schedule([], lambda: "queued")
    assert started.wait(DEADLINE)
    closer = threading.Thread(target=engine.shutdown)
    closer.start()
    while not engine._closed:
        time.sleep(0.001)
    gate.set_result(None)
    closer.join(DEADLINE)
    with pytest.raises(RuntimeError, match="cannot schedule new jobs after shutdown"):
        job.result(DEADLINE)
    assert queued.result(DEADLINE) == "queued"
    with pytest.raises(RuntimeError, match="cannot schedule new jobs after shutdown"):
        engine.schedule([], lambda: "late").result(DEADLINE)


def test_a_job_that_reads_a_stream_lets_the_call_write_it() -> None:
    engine = ThreadEngine(1)
    buffer, queued = StreamBuffer(), threading.Event()

    def read() -> list[str]:
        assert queued.wait(DEADLINE)
        return list(stream.chunks())

    def write() -> dict[str, str]:
        for chunk in ("Once ", "upon"):
            buffer.publish(chunk)
        buffer.end()
        return {"story": "Once upon"}

    job = engine.schedule([], read)
    stream = KediStream(engine.schedule([], write), "story", buffer, "text")
    queued.set()
    assert job.result(DEADLINE) == ["Once ", "upon"]
    engine.shutdown()


@pytest.mark.parametrize("seed", range(6))
def test_jobs_that_wait_for_any_earlier_ones_all_end(seed: int) -> None:
    """Waits and dependencies in any shape, as long as nothing waits for itself."""
    rand = random.Random(seed)
    engine = ThreadEngine(rand.choice([1, 2, 3]))
    jobs: list[Future[int]] = []

    def job(waited: list[Future[int]], inner: bool) -> int:
        with waiting(*waited):
            total = sum(each.result() for each in waited)
        if inner:  # inline when nothing holds it back, or else as a job of its own
            total += engine.wait(engine.schedule(waited, lambda: 1))
        return total + 1

    for index in range(150):
        some = [jobs[rand.randrange(index)] for _ in range(rand.randrange(3))] if index else []
        waited = [jobs[rand.randrange(index)] for _ in range(rand.randrange(2))] if index else []
        inner = rand.random() < 0.3
        jobs.append(engine.schedule(some, partial(job, waited, inner)))
    assert within_deadline(lambda: min(each.result() for each in jobs)) == 1
    engine.shutdown()
