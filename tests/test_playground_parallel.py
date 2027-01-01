"""The program's values at a worker with one Python stack, also in parallel lines (#497)."""

from __future__ import annotations

import asyncio
import copy
import json
import queue
import re
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from typing import Any

import pytest

from kedi.engine import ThreadEngine
from kedi.errors import KediExecutionError
from kedi.executors import DefaultExecutor, PlaygroundExecutor
from kedi.executors.playground import _refuse_overwriting
from kedi.lang import compile_program, parse_program
from kedi.promise import KediPromise
from kedi.utils import AttrDict

from .mock_adapter import MockAdapter

PROCEDURE = "__kedi_playground_procedure__"
FUNCTION = "__kedi_playground_function__"
REFERENCE = "__kedi_playground_ref__"


class ProcedureFailed(RuntimeError):
    pass


class StackWorker:
    """A worker in the shape of kedi-notebook's: JSON messages, one thread, one Python stack."""

    def __init__(self) -> None:
        self.namespace: dict[str, Any] = {}
        self.functions: dict[str, Callable[..., Any]] = {}
        self.stack: list[str] = []
        """The code of each request in progress, innermost last."""
        self.failure: BaseException | None = None
        self._in: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._out: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._asking = threading.Lock()
        threading.Thread(target=self._serve, daemon=True).start()

    def request(self, payload: Mapping[str, Any], *, timeout: float) -> Mapping[str, Any]:
        assert self._asking.acquire(blocking=False), "two messages at a time"
        try:
            if self.failure is not None:
                raise self.failure
            self._in.put(json.dumps(payload))
            return json.loads(self._out.get(timeout=timeout))
        finally:
            self._asking.release()

    def _serve(self) -> None:
        while True:
            self._out.put(json.dumps(self._handle(self._receive())))

    def _receive(self) -> dict[str, Any]:
        return json.loads(self._in.get())

    def _handle(self, request: dict[str, Any]) -> dict[str, Any]:
        self.stack.append(request["code"])
        try:
            return {"ok": True, **self._run(request)}
        except Exception as error:  # noqa: BLE001 - the worker's boundary
            name = "KediProcedureError" if isinstance(error, ProcedureFailed) else None
            return {"ok": False, "errorType": name or type(error).__name__, "error": str(error)}
        finally:
            self.stack.pop()

    def _run(self, request: dict[str, Any]) -> dict[str, Any]:
        sent, names = request["env"], request["syncNames"]
        self.namespace.update({name: self._decode(value) for name, value in sent.items()})
        action, code = request["action"], request["code"]
        if action == "call_function":
            before = {name: self._encode(self.namespace.get(name)) for name in names}
            function = self.functions[request["function"][REFERENCE]]
            result = function(*request["args"], **request["kwargs"])
        elif action in ("evaluate_inline", "evaluate_type_expression"):
            before, result = sent, eval(code, self.namespace)
            if action == "evaluate_type_expression":
                return {"type": {"kind": "builtin", "name": result.__name__}}
        else:
            before, result = sent, exec(code, self.namespace)
        after = {
            name: self._encode(self.namespace[name]) for name in names if name in self.namespace
        }
        changed = {n: v for n, v in after.items() if n not in before or before[n] != v}
        return {"result": self._encode(result), "env": changed}

    def _decode(self, value: Any) -> Any:
        if isinstance(value, dict) and set(value) == {PROCEDURE}:
            return lambda *args, **kwargs: self._call(value[PROCEDURE], args, kwargs)
        return copy.deepcopy(value)

    def _encode(self, value: Any) -> Any:
        if not callable(value):
            return json.loads(json.dumps(value))
        name = getattr(value, "__name__", "function")
        self.functions[name] = value
        parameters = [{"name": "i", "kind": "POSITIONAL_OR_KEYWORD"}]
        return {FUNCTION: {"handle": name, "name": name, "parameters": parameters}}

    def _call(self, procedure: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        snapshot = dict(self.namespace)
        call = {"procedure": procedure, "args": list(args), "kwargs": kwargs}
        self._out.put(json.dumps({"ok": True, "call": call}))
        while (reply := self._receive())["operation"] != "procedure_result":
            self._out.put(json.dumps(self._handle(reply)))
        self.namespace.clear()
        self.namespace.update(snapshot)
        if not reply["ok"]:
            raise ProcedureFailed(reply["error"])
        return reply["result"]


class Answers(MockAdapter):
    """Answers with the question's number, each question after the time the test gives it."""

    def __init__(self, seconds: Callable[[int], float] = lambda number: 0.0) -> None:
        super().__init__()
        self.seconds = seconds

    def produce_sync(self, *, template: str, output_schema: Any = None, **kwargs: Any) -> Any:
        number = int(re.findall(r"\d+", template)[0])
        if "Question" in template:
            time.sleep(self.seconds(number))
        return AttrDict({name: f"answer {number}" for name in output_schema or {}})


def _run(source: str, *, within: float = 20, **options: Any) -> Any:
    """The program's result; a program that hangs fails the test instead of blocking it."""
    outcome: dict[str, Any] = {}

    def run() -> None:
        try:
            options.setdefault("adapter", Answers())
            outcome["result"] = compile_program(parse_program(source), **options).run_main()
        except BaseException as error:  # noqa: BLE001 - raised again below
            outcome["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(within)
    assert not thread.is_alive(), "the program hangs"
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


ASK = """\
@ask(i: int) -> str:
  >> Question <`i`> gets [answer].
  = <answer>

"""
LINES = """\
[out: list] = `[]`

> loop [i]: `list(range({count}))`:
  >> Prepare <`i`> as [ready].
> map:
  {line}

= `out`
"""


@pytest.fixture(params=[DefaultExecutor, lambda: PlaygroundExecutor(StackWorker(), timeout=10)])
def executor(request: pytest.FixtureRequest) -> Any:
    return request.param()


@pytest.mark.parametrize("workers", [1, 2, 8])
@pytest.mark.parametrize("sooner", ["first", "last"])
def test_each_line_gets_the_answer_to_its_own_call(
    executor: Any, workers: int, sooner: str
) -> None:
    line = '[got: str] = `f"{i} got {ask(i)}"`\n  `out.append(got)`'
    seconds = (lambda i: 0.02 * i) if sooner == "first" else (lambda i: 0.02 * (8 - i))

    out = _run(
        ASK + LINES.format(count=8, line=line),
        adapter=Answers(seconds),
        executor=executor,
        engine=ThreadEngine(workers),
    )

    assert sorted(out) == [f"{i} got answer {i}" for i in range(8)]


def test_a_change_in_every_line_is_kept(executor: Any) -> None:
    out = _run(LINES.format(count=40, line="`out.append(i)`"), executor=executor)

    assert sorted(out) == list(range(40))


def test_waiting_lines_overlap() -> None:
    together = threading.Barrier(4, timeout=5)

    class Together(Answers):
        def produce_sync(self, *, template: str, **kwargs: Any) -> Any:
            if "Question" in template:
                together.wait()
            return super().produce_sync(template=template, **kwargs)

    line = "[got: str] = `ask(i)`\n  `out.append(got)`"
    out = _run(
        ASK + LINES.format(count=4, line=line),
        adapter=Together(),
        executor=PlaygroundExecutor(StackWorker(), timeout=10),
        engine=ThreadEngine(8),
    )

    assert sorted(out) == [f"answer {i}" for i in range(4)]


@pytest.mark.parametrize("change", ["out.append(ask(i))", "out += [ask(i)]"])
def test_a_change_around_a_call_never_loses_another_silently(change: str) -> None:
    """The copy in the worker is from before the call, and other lines changed the list since."""
    source = ASK + LINES.format(count=4, line=f"`{change}`")
    seconds = lambda i: 0.1  # noqa: E731

    assert len(_run(source, adapter=Answers(seconds), executor=DefaultExecutor())) == 4
    with pytest.raises(KediExecutionError, match="'out' got another value before this Python"):
        _run(
            source,
            adapter=Answers(seconds),
            executor=PlaygroundExecutor(StackWorker(), timeout=10),
            engine=ThreadEngine(4),
        )


def test_a_change_around_a_call_is_kept_when_nobody_else_changes_the_value(executor: Any) -> None:
    source = ASK + (
        "[out: list] = `[]`\n[count: int] = `0`\n"
        "> loop [i]: `[1, 2]`:\n  `out.append(ask(i))`\n  `count += len(ask(i))`\n\n"
        "= `(out, count)`\n"
    )

    assert list(_run(source, executor=executor)) == [["answer 1", "answer 2"], 16]


def test_a_name_bound_anew_keeps_the_last_value_written(executor: Any) -> None:
    source = (
        "[last: list] = `[]`\n@note() -> int:\n  `last.append(1)`\n  = `2`\n\n"
        "`last = [note()]`\n= `last`\n"
    )

    assert _run(source, executor=executor) == [2]


def test_a_procedure_that_writes_the_same_value_again_is_no_conflict() -> None:
    source = (
        "[out: list] = `[]`\n@reset() -> int:\n  `out = list(out)`\n  `out.append(1)`\n"
        "  `out.pop()`\n  = `2`\n\n`out.append(reset())`\n= `out`\n"
    )

    assert _run(source, executor=PlaygroundExecutor(StackWorker(), timeout=10)) == [2]


ITEMS = """\
[seen: list] = `[]`
[count: int] = `0`

> loop [i]: `[1, 2, 3]`:
  >> Question <`i`> gets [answer].
{lines}
= `(sorted(seen), count)`
"""


@pytest.mark.parametrize(
    "lines",
    [
        "  > if: `i > 0`:\n    `count += 1`\n    `seen.append(answer)`\n\n",
        "> map:\n  `count += 1`\n  `seen.append(answer)`\n\n",
    ],
    ids=["loop", "map"],
)
def test_an_answer_the_code_does_not_name_is_not_replaced_by_an_older_one(
    executor: Any, lines: str
) -> None:
    """The worker still holds the answer of an earlier item under the same name."""
    seen, count = _run(ITEMS.format(lines=lines), executor=executor)

    assert seen == ["answer 1", "answer 2", "answer 3"]
    # Overlapping `> map:` lines may lose a `count += 1`; the bridge runs one block at a time.
    if not (isinstance(executor, DefaultExecutor) and "> map:" in lines):
        assert count == 3


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("answer += '!'", "answer 1!"),
        ("answer = 'mine'", "mine"),
        ("from os import sep as answer", "/"),
        ("del count", "answer 1"),
    ],
)
def test_code_that_changes_an_answer(executor: Any, change: str, expected: str) -> None:
    source = "[count: int] = `0`\n>> Question 1 gets [answer].\n```\n{}\n```\n= <answer>\n"

    assert _run(source.format(change), executor=executor) == expected


def test_an_answer_that_is_still_to_come_counts_as_another_value() -> None:
    owner = {"out": KediPromise(Future(), "out")}

    with pytest.raises(RuntimeError, match="'out' got another value"):
        _refuse_overwriting("out.append(ask(1))", "out", [1], [], owner)
    _refuse_overwriting("out = [ask(1)]", "out", [1], [], owner)


def test_types_are_resolved_within_the_turn_that_writes_back() -> None:
    source = "[out: `list`] = `[]`\n`out.append(1)`\n= `out`\n"

    assert _run(source, executor=PlaygroundExecutor(StackWorker(), timeout=10)) == [1]


class ToolUser(Answers):
    """Question 1 calls the request's tool, once the worker runs ``before`` or, without it, once
    "Prepare" is asked. That is answered when the tool's own procedure is asked for."""

    def __init__(self, worker: StackWorker, before: str | None = None) -> None:
        super().__init__()
        self.worker = worker
        self.before = before
        self.prepares = threading.Event()

    def produce_sync(self, *, template: str, **kwargs: Any) -> Any:
        if "Question 1" in template:
            if self.before is None:
                assert self.prepares.wait(10)
            else:
                _wait_until(lambda: self.before in self.worker.stack)
            tool = next(tool for tool in self.scoped_tools if tool.name in ("double", "consult"))
            tool.fn(i=2)
        if "Question 2" in template:
            time.sleep(0.3)  # another line comes to its own call meanwhile
        if "Prepare" in template:
            self.prepares.set()
            _wait_until(lambda: self.worker.stack[:1] == [""])  # the tool's call
        return super().produce_sync(template=template, **kwargs)


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


READ = """\
```
def double(i):
    return i * 2

def consult(i):
    return ask(i)
```

@ask(i: int) -> str:
  >> Question <`i`> gets [answer].
  = <answer>

@read() -> str:
  = <x>

[one: int] = `1`

> approval: allow
> use: {tool}
>> Question <one> gets [x].
"""


def test_a_procedure_can_read_an_answer_whose_tool_needs_the_worker() -> None:
    worker = StackWorker()
    source = READ.format(tool="double") + "[y: str] = `read()`\n= <y>\n"

    result = _run(
        source,
        adapter=None,
        agent=ToolUser(worker, before="read()"),
        executor=PlaygroundExecutor(worker, timeout=10),
        engine=ThreadEngine(4),
    )

    assert result == "answer 1"


def test_the_main_line_lets_a_background_requests_call_finish_first() -> None:
    """On top of it, the main line would wait for the request, and the request for its tool."""
    worker = StackWorker()
    source = (
        READ.format(tool="consult")
        + ">> Prepare 5 as [ready].\n[y: str] = `read() + ready[:0]`\n= <y>\n"
    )

    result = _run(
        source,
        adapter=None,
        agent=ToolUser(worker),
        executor=PlaygroundExecutor(worker, timeout=10),
        engine=ThreadEngine(4),
    )

    assert result == "answer 1"


def test_lines_that_wait_for_each_other_fail_instead_of_hanging() -> None:
    """A map line's Python runs on top of the tool's call and reads the answer it is needed for."""
    worker = StackWorker()
    source = (
        READ.format(tool="consult")
        + "[out: list] = `[]`\n> loop [i]: `[5]`:\n  >> Prepare <`i`> as [ready].\n"
        + "> map:\n  [y: str] = `read() + ready[:0]`\n  `out.append(y)`\n\n= `out`\n"
    )

    with pytest.raises(KediExecutionError) as raised:
        _run(
            source,
            adapter=None,
            agent=ToolUser(worker),
            executor=PlaygroundExecutor(worker, timeout=10),
            engine=ThreadEngine(4),
        )

    assert "Neither could ever go on" in str(raised.value)
    assert _settled(worker)


def _settled(worker: StackWorker) -> bool:
    _wait_until(lambda: not worker.stack)
    return True


class Gate(MockAdapter):
    """Each question waits until the test opens it, and then answers or raises."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: queue.SimpleQueue[int] = queue.SimpleQueue()
        self.open: dict[int, queue.SimpleQueue[Any]] = {i: queue.SimpleQueue() for i in range(9)}

    def produce_sync(self, *, template: str, output_schema: Any = None, **kwargs: Any) -> Any:
        number = int(re.findall(r"\d+", template)[0])
        self.asked.put(number)
        answer = self.open[number].get(timeout=10)
        if isinstance(answer, BaseException):
            raise answer
        return AttrDict({name: answer for name in output_schema or {}})


class Lines:
    """Python run by hand on threads of its own, each waiting for its question."""

    def __init__(self) -> None:
        self.gate, self.worker = Gate(), StackWorker()
        self.executor = PlaygroundExecutor(self.worker, timeout=10)
        self.rt = compile_program(
            parse_program(ASK + "= `1`\n"), adapter=self.gate, executor=self.executor
        )
        self.rt.run_main()
        self.ended: dict[int, Any] = {}
        self.threads: dict[int, threading.Thread] = {}

    def start(self, number: int, code: str = "ask({})") -> None:
        def run() -> None:
            try:
                self.ended[number] = self.evaluate(code.format(number))
            except BaseException as error:  # noqa: BLE001 - looked at by the test
                self.ended[number] = error

        self.threads[number] = threading.Thread(target=run, daemon=True)
        self.threads[number].start()
        assert self.gate.asked.get(timeout=10) == number

    def evaluate(self, code: str) -> Any:
        return self.executor.evaluate_inline(self.rt, code, {})

    def end(self, number: int) -> Any:
        self.threads[number].join(10)
        assert not self.threads[number].is_alive(), "the line hangs"
        return self.ended[number]


def test_a_call_waits_until_the_ones_above_it_are_done() -> None:
    lines = Lines()
    lines.start(1)
    lines.start(2)
    lines.gate.open[1].put("one")
    lines.threads[1].join(0.2)
    assert lines.threads[1].is_alive()
    lines.gate.open[2].put("two")

    assert (lines.end(1), lines.end(2)) == ("one", "two")


@pytest.mark.parametrize("first", [1, 2])
def test_a_line_that_leaves_its_call_ends_it_in_the_worker(first: int) -> None:
    lines = Lines()
    lines.start(1, code="[ask({})]")
    lines.start(2, code="[ask({})]")
    second = 3 - first
    lines.gate.open[first].put(KeyboardInterrupt())

    assert isinstance(lines.end(first), KeyboardInterrupt)
    # The one below stays in the worker until the one above is done.
    assert lines.worker.stack == (["[ask(1)]", "[ask(2)]"] if first == 1 else ["[ask(1)]"])
    lines.gate.open[second].put("answer")
    assert lines.end(second) == ["answer"]
    assert lines.worker.stack == []
    assert lines.evaluate("1 + 1") == 2


def test_a_line_that_leaves_its_call_lets_the_python_at_work_finish() -> None:
    lines = Lines()
    at_work, go_on = threading.Event(), threading.Event()
    lines.worker.namespace["work"] = lambda: (at_work.set(), go_on.wait(10))[1]
    lines.start(1)
    worked: list[Any] = []
    busy = threading.Thread(target=lambda: worked.append(lines.evaluate("work()")), daemon=True)
    busy.start()
    assert at_work.wait(10)
    lines.gate.open[1].put(KeyboardInterrupt())
    lines.threads[1].join(0.2)
    assert lines.threads[1].is_alive()
    go_on.set()

    assert isinstance(lines.end(1), KeyboardInterrupt)
    busy.join(10)
    assert worked == [True]
    assert lines.worker.stack == []


def test_python_that_calls_again_after_its_line_left_is_ended_too() -> None:
    lines = Lines()
    lines.worker.namespace["twice"] = _call_twice(lines.worker)
    lines.start(1, code="twice(lambda: ask({}))")
    lines.gate.open[1].put(KeyboardInterrupt())

    assert isinstance(lines.end(1), KeyboardInterrupt)
    assert lines.worker.stack == []
    assert lines.gate.asked.empty()


def _call_twice(worker: StackWorker) -> Callable[..., Any]:
    def twice(call: Callable[[], Any]) -> Any:
        try:
            return call()
        except ProcedureFailed:
            return call()

    return twice


def test_every_waiting_line_ends_when_the_worker_does() -> None:
    lines = Lines()
    for number in (1, 2, 3):
        lines.start(number)
    lines.worker.failure = ConnectionError("the worker is gone")
    lines.gate.open[1].put("one")
    lines.gate.open[3].put("three")

    assert [str(lines.end(number)) for number in (1, 3)] == ["the worker is gone"] * 2
    lines.gate.open[2].put("two")
    assert isinstance(lines.end(2), ConnectionError)
    with pytest.raises(ConnectionError):
        lines.evaluate("1 + 1")


def test_a_worker_that_ends_before_a_left_call_does_keeps_no_turn() -> None:
    lines = Lines()
    lines.start(1)
    lines.worker.failure = ConnectionError("the worker is gone")
    lines.gate.open[1].put(KeyboardInterrupt())

    assert isinstance(lines.end(1), KeyboardInterrupt)
    with pytest.raises(ConnectionError):
        lines.evaluate("1 + 1")


def test_python_on_an_event_loops_thread_does_not_wait_for_background_calls() -> None:
    """The call it would wait for may need that loop for its request."""
    worker = StackWorker()
    executor = PlaygroundExecutor(worker, timeout=10)
    seen: list[Any] = []
    in_time: list[bool] = []

    async def evaluate() -> None:
        seen.append(executor.evaluate_inline(rt, "1 + 1", {}))

    class OnLoop(ToolUser):
        def produce_sync(self, *, template: str, **kwargs: Any) -> Any:
            if "Question 2" in template:
                thread = threading.Thread(target=lambda: asyncio.run(evaluate()), daemon=True)
                thread.start()
                thread.join(5)
                in_time.append(not thread.is_alive())
            return super().produce_sync(template=template, **kwargs)

    source = READ.format(tool="consult") + ">> Prepare 5 as [ready].\n= <ready>\n"
    rt = compile_program(
        parse_program(source),
        adapter=None,
        agent=OnLoop(worker),
        executor=executor,
        engine=ThreadEngine(4),
    )

    assert rt.run_main() == "answer 5"
    assert (seen, in_time) == ([2], [True])
