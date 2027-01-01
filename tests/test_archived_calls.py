"""The note in front of an archived transcript names the calls in it, so the model does not make
them again (#496, item 26)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from kedi.agent_adapter.approvals.policy import ApprovalPolicy
from kedi.agent_adapter.compaction.archive import HistoryArchiveSettings
from kedi.agent_adapter.compaction.archived_calls import ArchivedCall, call_outcomes
from kedi.agent_adapter.tools.scope import artifact_admission_scope
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import AgentProfile
from kedi.artifacts import ArtifactManager, ArtifactPolicy
from kedi.lang import compile_program, parse_program

ARCHIVE = HistoryArchiveSettings(
    threshold_tokens=2000, preserve_recent_tokens=500, minimum_reduction_tokens=500
)
CALLS = [
    ("pay", {"card": f"4711-{n}"}) if n % 2 else ("read", {"path": f"{n}.md"}) for n in range(10)
]

PROGRAM = """@read(path: str) -> str:
  > tool:
      risk: read_only
  = <`"x" * 4000`>
@pay(card: str) -> str:
  > tool:
      risk: sensitive
  = <`"x" * 4000`>
> approval: allow
> use: read
> use: pay
[x] << Go.
= <x>
"""


def _pydantic(seen: list[str], archive: HistoryArchiveSettings) -> Any:
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter import PydanticAdapter

    async def respond(messages: Any, _: Any) -> ModelResponse:
        seen.append(str(messages))
        if len(seen) > len(CALLS):
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(parts=[ToolCallPart(*CALLS[len(seen) - 1])])

    return PydanticAdapter(FunctionModel(respond), history_archive=archive)


def _langchain(seen: list[str], archive: HistoryArchiveSettings) -> Any:
    from langchain_core.messages import AIMessage

    from kedi.agent_adapter import LangChainAdapter
    from tests.test_langchain_branch_parity import ScriptedModel

    class Model(ScriptedModel):
        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append(str(messages))
            return super()._generate(messages, *args, **kwargs)

    calls = [
        AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{n}"}])
        for n, (name, args) in enumerate(CALLS)
    ]
    return LangChainAdapter(Model(responses=[*calls, AIMessage("done")]), history_archive=archive)


@pytest.mark.parametrize("adapter", [_pydantic, _langchain])
def test_a_run_reads_what_it_did_before_its_archive(adapter: Any) -> None:
    seen: list[str] = []
    program = compile_program(parse_program(PROGRAM), agent=adapter(seen, ARCHIVE))
    assert program.run_main() == "done"
    last = seen[-1].replace("\\", "")
    assert 'read {"path":"0.md"}: calls=1' in last and "pay: calls=" in last
    assert "4711-1" not in last


def _call(name: str = "read", status: str = "success", **arguments: object) -> ArchivedCall:
    return ArchivedCall(name, arguments, status)


def test_a_sensitive_tool_that_only_one_run_was_given_is_known(tmp_path: Path) -> None:
    """Python code can give a run Kedi tools of its own, which are not in the adapter's scope."""
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter import PydanticAdapter
    from kedi.agent_adapter.adapters.pydantic import pydantic_toolset_from_specs

    seen: list[str] = []

    async def respond(messages: Any, _: Any) -> ModelResponse:
        seen.append(str(messages))
        if len(seen) > 5:
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(parts=[ToolCallPart("pay", {"card": f"4711-{len(seen)}"})])

    def pay(card: str) -> str:
        return "x" * 4000

    adapter = PydanticAdapter(FunctionModel(respond), history_archive=ARCHIVE)
    policy = ArtifactPolicy.patch(
        {"enabled": True, "store": "file", "path": tmp_path, "threshold_bytes": 100_000}
    )
    tools = pydantic_toolset_from_specs([ToolSpec(pay, "pay", risk="sensitive")])
    with (
        artifact_admission_scope(manager=ArtifactManager(session_id="own"), policy=policy),
        adapter.profile_override(AgentProfile(approval=ApprovalPolicy.allow())),
    ):
        assert adapter.run_sync("Go.", toolsets=[tools]).output == "done"
    notes = re.findall(r'completed_outcomes":(.*?),"constraints', seen[-1])
    assert notes and all("pay: calls=1" in note for note in notes)


def test_equal_calls_share_a_line_and_others_keep_their_own() -> None:
    calls = [
        _call(path="a.md"),
        _call(path="b.md"),
        _call(path="a.md", status="failed"),
        _call("now"),
    ]
    assert call_outcomes(calls, ()) == (
        'read {"path":"a.md"}: calls=2; failed=1, success=1',
        'read {"path":"b.md"}: calls=1; success=1',
        "now: calls=1; success=1",
    )


def test_long_arguments_are_cut() -> None:
    [line] = call_outcomes([_call(path="a.md", text="x" * 500)], ())
    assert line == f'read {{"path":"a.md","text":"{"x" * 80}…"}}: calls=1; success=1'
    [line] = call_outcomes([_call(rows=[{"n": n} for n in range(200)], more=("é",))], ())
    assert len(line) < 300 and line.endswith("…: calls=1; success=1")


def test_of_a_long_list_the_newest_calls_keep_their_arguments() -> None:
    calls = [_call(page=page) for page in range(50)] + [_call("now")]
    lines = call_outcomes(calls, ())
    assert lines[0] == "read (earlier calls): calls=11; success=11"
    assert lines[1] == 'read {"page":11}: calls=1; success=1' and len(lines) == 41


@pytest.mark.parametrize(
    "call",
    [
        _call("pay", card="4711"),
        _call("lend", amount=4711),
        _call("read_file", path="/srv/4711/.env"),
        _call("lend", total=4711),
        _call("execute_code", code="await pay(card='4711')"),
    ],
    ids=["by-tool", "by-arguments", "secret-file", "refused", "from-code"],
)
def test_the_arguments_of_a_sensitive_call_are_left_out(call: ArchivedCall) -> None:
    def pay(card: str) -> None: ...

    def lend(amount: int) -> None: ...

    tools = [
        ToolSpec(name="pay", fn=pay, risk="sensitive"),
        ToolSpec(
            name="lend",
            fn=lend,
            risk="read_only",
            risk_resolver=lambda arguments: "sensitive" if arguments["amount"] > 9 else "read_only",
        ),
    ]
    assert call_outcomes([call], tools) == (f"{call.name}: calls=1; success=1",)
    assert call_outcomes([_call("lend", amount=5)], tools) == (
        'lend {"amount":5}: calls=1; success=1',
    )
