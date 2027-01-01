"""Codex gets an answer that does not validate back, once by default, as a framework's agent does.

"3 November 2026" for a date ended the run at once (#496, item 23).
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from typing import Annotated, Any, cast

import pytest
from pydantic import AfterValidator, TypeAdapter

from kedi.agent_adapter import CodexAdapter
from kedi.agent_adapter.adapters.codex.app_server import CodexAppServerClient, CodexTurnResult
from kedi.agent_adapter.subagents import (
    SubagentExecutionRequest,
    SubagentOutputState,
    SubagentUsageLimits,
)
from kedi.agent_profile import AgentProfile
from kedi.errors import KediValueExecutionError
from kedi.lang import compile_program, parse_program


class _Client:
    """Gives ``answers`` in order, one for each turn of a run."""

    def __init__(self, *answers: Any) -> None:
        self.answers = [json.dumps(answer) for answer in answers]
        self.corrections: list[str] = []

    def run_stateless_turn_sync(self, **kwargs: Any) -> CodexTurnResult:
        answer = self.answers.pop(0)
        while (correction := kwargs["follow_up"](answer)) is not None:
            self.corrections.append(correction)
            answer = self.answers.pop(0)
        return CodexTurnResult(text=answer, turn={}, thread_id="thread")

    async def run_conversation_turn(self, **kwargs: Any) -> CodexTurnResult:
        return self.run_stateless_turn_sync(**kwargs)

    def close(self) -> None:
        pass

    async def aclose(self) -> None:
        pass


def _codex(client: _Client, **options: Any) -> CodexAdapter:
    return CodexAdapter(model="gpt-test", client=cast(CodexAppServerClient, client), **options)


def _launch(client: _Client, **options: Any) -> Any:
    source = "```\nfrom datetime import date\n```\n>> The launch is on [day: date].\n= `day`\n"
    return compile_program(parse_program(source), agent=_codex(client, **options)).run_main()


def test_an_invalid_answer_goes_back_with_what_is_wrong() -> None:
    client = _Client({"day": "3 November 2026"}, {"day": "2026-11-03"})

    assert _launch(client) == date(2026, 11, 3)
    [correction] = client.corrections
    assert "day: " in correction and "matches the schema" in correction


@pytest.mark.parametrize("retries", [0, 1, 2])
def test_the_run_fails_once_its_corrections_are_used(retries: int) -> None:
    client = _Client(*[{"day": "soon"}] * 3)

    with pytest.raises(KediValueExecutionError, match="valid date"):
        _launch(client, output_retries=retries)
    assert len(client.corrections) == retries


def _even(value: int) -> int:
    if value % 2:
        raise ValueError("must be even")
    return value


def test_a_childs_answer_is_corrected_by_its_schema_and_its_type() -> None:
    good = {"task_summary": "Counted.", "final_result": 4}
    client = _Client({"final_result": 4}, {**good, "final_result": 3}, good)
    adapter = _codex(client, output_retries=2)
    state = SubagentOutputState(TypeAdapter(Annotated[int, AfterValidator(_even)]))
    request = SubagentExecutionRequest(
        profile=AgentProfile(name="counter"),
        tools=(),
        instructions=None,
        approval_ceiling=(),
        usage_limits=SubagentUsageLimits(),
        output_state=state,
    )
    schema = {
        "type": "object",
        "properties": {"task_summary": {"type": "string"}, "final_result": {"type": "integer"}},
        "required": ["task_summary", "final_result"],
    }
    with adapter.subagent_scope(request):
        result = asyncio.run(adapter.produce_subagent(template="Count.", output_schema=schema))

    assert (result, state.typed_output) == (good, 4)
    missing, odd = client.corrections
    assert "'task_summary' is a required property" in missing
    assert "must be even" in odd
