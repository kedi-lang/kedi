"""Counts and limits are positive integers: IntEnum counts are valid, booleans and fractions are not."""

from enum import IntEnum

import pytest

import kedi
from kedi.agent_adapter import A2AAdapter, WebGPUAdapter
from kedi.agent_adapter.request.budget import ModelRequestBudgetLimits
from kedi.core.engines import shared_thread_engine
from kedi.engine import ThreadEngine
from kedi.lang import compile_program, parse_program


class Count(IntEnum):
    ONE = 1


@pytest.mark.parametrize(
    "build",
    [
        lambda: kedi.SubagentUsageLimits(request_limit=Count.ONE, input_tokens_limit=Count.ONE),
        lambda: kedi.context(loop_iteration_limit=Count.ONE),
        lambda: compile_program(parse_program("= ok"), loop_iteration_limit=Count.ONE),
        lambda: kedi.parallel(max_workers=Count.ONE),
        lambda: ThreadEngine(max_workers=Count.ONE).shutdown(),
        lambda: ModelRequestBudgetLimits(request_limit=Count.ONE, output_reserve_tokens=Count.ONE),
        lambda: WebGPUAdapter(object(), model="test", max_tool_steps=Count.ONE),
        lambda: A2AAdapter(max_response_bytes=Count.ONE),
    ],
)
def test_integer_subclasses_are_valid_counts(build) -> None:
    build()


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, float("nan"), float("inf")])
def test_counts_and_limits_reject_non_positive_or_non_integer_values(bad: object) -> None:
    for field in (
        "request_limit",
        "tool_calls_limit",
        "input_tokens_limit",
        "output_tokens_limit",
        "total_tokens_limit",
    ):
        with pytest.raises(ValueError, match=field):
            kedi.SubagentUsageLimits(**{field: bad})
    for field in ("context_limit_tokens", "cumulative_input_tokens", "request_limit"):
        with pytest.raises(ValueError, match=field):
            ModelRequestBudgetLimits(**{field: bad})
    if bad != 0:  # zero output reserve is allowed
        with pytest.raises(ValueError, match="output_reserve_tokens"):
            ModelRequestBudgetLimits(output_reserve_tokens=bad)
    with pytest.raises(ValueError, match="loop_iteration_limit"):
        kedi.configure(loop_iteration_limit=bad)
    with pytest.raises(ValueError, match="loop_iteration_limit"):
        compile_program(parse_program("= ok"), loop_iteration_limit=bad)
    with pytest.raises(ValueError, match="max_response_bytes"):
        A2AAdapter(max_response_bytes=bad)
    with pytest.raises(ValueError, match="max_tool_steps"):
        WebGPUAdapter(object(), model="test", max_tool_steps=bad)
    with pytest.raises(ValueError, match="max_workers"):
        kedi.parallel(max_workers=bad)
    with pytest.raises(ValueError, match="max_workers"):
        ThreadEngine(max_workers=bad)


@pytest.mark.parametrize("field", ["request_limit", "tool_calls_limit"])
def test_subagent_request_and_tool_counts_are_required(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        kedi.SubagentUsageLimits(**{field: None})


def test_an_invalid_pool_size_cannot_reuse_an_existing_engine() -> None:
    shared_thread_engine(1)
    for bad in (True, 1.0):
        with pytest.raises(ValueError, match="max_workers"):
            shared_thread_engine(bad)  # ty: ignore[invalid-argument-type]
