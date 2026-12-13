from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kedi.agent_adapter import PydanticAdapter
from kedi.agent_adapter.execution import use_async_owner_loop
from kedi.candidates import candidate_prefix, candidate_scope, current_span_trace, span_trace
from kedi.lang import compile_program, parse_program

TARGET = "kedi:group:main:solve.pick"
SOURCE = """@solve(n: int) -> int:
  >> First [a: int] from <n>.
  > optimize: pick:
    >> Pick [b: int] for <a>.
  = `b`
= `solve(2)`
"""


def test_candidate_propagates_through_engine_and_run_sync(monkeypatch):
    seen = []

    def model(name):
        async def answer(messages, info):
            trace = current_span_trace()
            seen.append((name, trace, str(messages)))
            (tool,) = info.output_tools
            (key,) = tool.parameters_json_schema["properties"]
            return ModelResponse(parts=[ToolCallPart(tool.name, {key: 3})])

        return FunctionModel(answer)

    monkeypatch.setattr(
        PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: model(name)
    )
    program = parse_program(SOURCE)
    line = program.procedures[0].optimize_spans[0].template_lines[0]
    line.optimized_prompt_prefix = "saved"
    runtime = compile_program(program, adapter=PydanticAdapter(model("default")))
    prefix = "literal <x> [new] # \\"
    try:
        with candidate_scope({TARGET: prefix}), span_trace(TARGET, model="chosen") as trace:
            assert runtime.run_main() == 3
        assert [(name, t) for name, t, _ in seen] == [("default", None), ("chosen", trace)]
        assert "literal <x>" not in seen[0][2]
        (call,) = trace.calls
        assert prefix in call.prompt and "saved" not in call.prompt and "for 3" in call.prompt
        assert call.output == "{'b': 3}"
        with candidate_scope({TARGET: ""}), span_trace(TARGET) as baseline:
            runtime.run_main()
        assert "saved" not in baseline.calls[0].prompt
        assert seen[-1][:2] == ("default", baseline)
        runtime.run_main()
        assert "saved" in seen[-1][2] and seen[-1][1] is None
        assert line.optimized_prompt_prefix == "saved"
    finally:
        asyncio.run(runtime.aclose())


def test_concurrent_candidate_scopes_are_isolated():
    barrier = Barrier(2)

    def read(prefix):
        with candidate_scope({TARGET: prefix}):
            barrier.wait(timeout=5)
            return candidate_prefix(TARGET, None)

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(read, ["one", "two"])) == ["one", "two"]


@pytest.mark.asyncio
async def test_candidate_raw_trace_on_host_loop_and_cancellation():
    loop = asyncio.get_running_loop()

    async def answer(messages, info):
        assert asyncio.get_running_loop() is loop
        return ModelResponse(parts=[TextPart("ok")])

    runtime = compile_program(
        parse_program("""@solve():
  > optimize: pick:
    >> Check this.
  = done
= <solve()>
"""),
        adapter=PydanticAdapter(FunctionModel(answer)),
    )
    try:
        with use_async_owner_loop(), pytest.raises(asyncio.CancelledError):
            with candidate_scope({TARGET: "new"}), span_trace(TARGET) as trace:
                assert await asyncio.to_thread(runtime.run_main) == "done"
                assert trace.calls[0].output == "ok"
                raise asyncio.CancelledError
        assert candidate_prefix(TARGET, None) is None
        assert loop.is_running()
    finally:
        await runtime.aclose()


def test_failed_call_is_traced_and_scope_resets():
    async def answer(messages, info):
        raise ValueError("bad answer")

    runtime = compile_program(
        parse_program(SOURCE.replace("  >> First [a: int] from <n>.", "  [a: int] = `n`")),
        adapter=PydanticAdapter(FunctionModel(answer)),
    )
    try:
        with (
            pytest.raises(Exception, match="bad answer"),
            candidate_scope({TARGET: "new"}),
            span_trace(TARGET) as trace,
        ):
            runtime.run_main()
        assert "bad answer" in trace.calls[0].error
        assert candidate_prefix(TARGET, None) is None
    finally:
        asyncio.run(runtime.aclose())


def test_nested_traces_restore_target():
    from kedi.groups import group_member, group_scope

    program = parse_program(SOURCE)
    group = program.groups["solve.pick"]
    with (
        group_scope(
            module="main",
            qualified_name="solve.pick",
            kind="optimize",
            body=group.body,
            canonical=group.canonical,
        ),
        group_member(group.body[0]),
    ):
        with span_trace(TARGET) as outer:
            assert current_span_trace() is outer
            with span_trace("other"):
                assert current_span_trace() is None
            assert current_span_trace() is outer
        assert current_span_trace() is None


def test_trace_snapshots_outputs_before_program_mutation():
    async def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"nums": [1, 2]})])

    runtime = compile_program(
        parse_program("""@solve() -> int:
  > optimize: pick:
    >> List [nums: list[int]]
  `nums.clear()`
  = `len(nums)`
= `solve()`
"""),
        adapter=PydanticAdapter(FunctionModel(respond)),
    )
    try:
        with span_trace(TARGET) as trace:
            assert runtime.run_main() == 0
        assert str(trace.calls[0].output) == "{'nums': [1, 2]}"
    finally:
        asyncio.run(runtime.aclose())


@pytest.mark.parametrize("mode", ["early_fields", "codemode"])
def test_trace_snapshots_fields_before_publishing_promises(mode):
    from threading import Event

    from pydantic_ai.models.function import DeltaToolCall

    cleared = Event()

    async def stream(messages, info):
        yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='{"nums":[1,2], ')}
        assert await asyncio.to_thread(cleared.wait, 5)
        yield {0: DeltaToolCall(json_args='"b":7}')}

    async def submit(messages, info):
        if len(messages) == 1:
            code = "await submit_output_field('nums', [1, 2])\nawait submit_output_field('b', 7)"
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        assert await asyncio.to_thread(cleared.wait, 5)
        return ModelResponse(parts=[TextPart("")])

    if mode == "early_fields":
        settings = "> settings:\n  early_fields: enabled\n"
        model = FunctionModel(stream_function=stream)
    else:
        settings = "> codemode:\n  submit_outputs: enabled\n"
        model = FunctionModel(submit)
    runtime = compile_program(
        parse_program(
            settings
            + """@solve() -> int:
  > optimize: pick:
    >> List [nums: list[int]] and [b: int]
  `nums.clear()`
  `cleared.set()`
  = `b`
= `solve()`
"""
        ),
        agent=PydanticAdapter(model),
        runtime_globals={"cleared": cleared},
    )
    try:
        with span_trace(TARGET) as trace:
            assert runtime.run_main() == 7
        assert trace.calls[0].output == "{'nums': [1, 2], 'b': 7}"
    finally:
        asyncio.run(runtime.aclose())
