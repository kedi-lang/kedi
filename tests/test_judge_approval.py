"""Approval judges (#389): `> approval: judge` decides risky tool calls."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi import InteractiveSession, SessionDumpError
from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.agent_adapter.approvals.policy import ApprovalRequest
from kedi.agent_profile.guards import JudgeApproval
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.lang.parser import KediParseError
from tests.telemetry_helpers import installed_recording_backend

JUDGE = """> judge: safe_action:
    > question: Is this tool call bounded and reversible?
    > verdict: bool
"""
RUN = """@run(command: str) -> str:
  > tool:
    risk: mutating
  = ran <command>
@look(path: str) -> str:
  > tool:
    risk: read_only
  = saw <path>
"""


class _Model:
    """Judges a call unsafe when it holds `rm -rf`; as the agent, calls the tool it is told to."""

    def __init__(self, call: tuple[str, dict[str, Any]], *, judge_fails: bool = False) -> None:
        self.call = call
        self.judge_fails = judge_fails
        self.subjects: list[dict[str, Any]] = []
        self.results: list[str] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0].name
        last = messages[-1].parts[-1]
        if "verdict" in info.output_tools[0].parameters_json_schema.get("properties", {}):
            if self.judge_fails:
                raise RuntimeError("judge model down")
            content = last.content
            document = next(part for part in content if isinstance(part, str) and "{" in part)
            subject = json.loads(document[document.index("{") : document.rindex("}") + 1])
            self.subjects.append(subject)
            safe = "rm -rf" not in json.dumps(subject)
            verdict = {"verdict": safe, "reason": "bounded" if safe else "destructive"}
            return ModelResponse(parts=[ToolCallPart(tool, verdict)])
        if isinstance(last, ToolReturnPart):
            self.results.append(str(last.content))
            return ModelResponse(parts=[ToolCallPart(tool, {"answer": "done"})])
        return ModelResponse(parts=[ToolCallPart(*self.call)])


def _run(source: str, model: _Model, **adapter: Any) -> Any:
    runtime = compile_program(
        parse_program(source), adapter=PydanticAdapter(FunctionModel(model), **adapter)
    )
    try:
        return runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())


def _agent(approval: str, body: str = ">> Do the task [answer]\n= <answer>\n") -> str:
    return (
        JUDGE + RUN + f"> agent: pydantic\n> approval: {approval}\n> use: run\n> use: look\n" + body
    )


def test_a_passing_judge_allows_a_risky_call() -> None:
    model = _Model(("run", {"command": "ls"}))
    assert _run(_agent("safe_action"), model) == "done"
    assert model.results == ["ran ls"]
    assert model.subjects == [{"tool": "run", "arguments": {"command": "ls"}, "risk": "mutating"}]


def test_a_failing_judge_denies_and_the_model_reads_why() -> None:
    model = _Model(("run", {"command": "rm -rf /"}))
    assert _run(_agent("safe_action"), model) == "done"
    assert model.results == ["Tool 'run' was denied: judge safe_action: destructive"]


def test_a_read_only_call_needs_no_judge() -> None:
    model = _Model(("look", {"path": "README.md"}))
    assert _run(_agent("safe_action"), model) == "done"
    assert (model.results, model.subjects) == (["saw README.md"], [])


def test_the_judge_reads_the_description_and_the_model_reason() -> None:
    model = _Model(("run", {"command": "ls", "reason": "list the files"}))
    source = _agent("safe_action").replace(
        "  > tool:\n    risk: mutating\n",
        "  > tool:\n    risk: mutating\n    description: Runs a shell command\n",
        1,
    )
    assert _run("> settings:\n    tool_reason: enabled\n" + source, model) == "done"
    assert model.subjects == [
        {
            "tool": "run",
            "arguments": {"command": "ls"},
            "risk": "mutating",
            "description": "Runs a shell command",
            "reason": "list the files",
        }
    ]


_TASK = "@task() -> str:\n    > use: run\n    >> Do the task [answer]\n    = <answer>\n"


@pytest.mark.parametrize(
    "placement",
    [
        "> agent: pydantic\n> approval: `safe_action`\n> use: run\n>> Do the task [answer]\n"
        "= <answer>\n",
        # Ahead of a procedure, the approval waits for the judge, in backticks or not.
        "> agent: pydantic\n> approval: `safe_action`\n" + _TASK + "= <task()>\n",
        "> agent: pydantic\n> approval: safe_action\n" + _TASK + "= <task()>\n",
        "> profile: careful:\n    > agent: pydantic\n    > approval: `safe_action`\n"
        "> use: careful\n" + _TASK + "= <task()>\n",
        "> agent: pydantic\n@task() -> str:\n    > approval: safe_action\n    > use: run\n"
        "    >> Do the task [answer]\n    = <answer>\n= <task()>\n",
        "> capability: careful:\n    > approval: safe_action\n    > use: run\n"
        "> agent: pydantic\n> use: careful\n>> Do the task [answer]\n= <answer>\n",
    ],
)
def test_an_approval_judge_holds_wherever_approval_is_written(placement: str) -> None:
    model = _Model(("run", {"command": "rm -rf /"}))
    assert _run(JUDGE + RUN + placement, model) == "done"
    assert model.results == ["Tool 'run' was denied: judge safe_action: destructive"]


def test_an_approval_judge_holds_a_harness_native_tool_call() -> None:
    from kedi.agent_adapter.adapters.claude.hooks import _claude_pre_tool_use_hook
    from kedi.agent_adapter.approvals.policy import ApprovalPolicy
    from kedi.agent_profile import AgentProfile

    # Under `> agent: claude` the judge names its own direct adapter and model.
    model = _Model(("Write", {}))
    runtime = compile_program(
        parse_program(
            JUDGE.replace(
                "> judge: safe_action:\n",
                "> judge: safe_action:\n    > adapter: pydantic\n    > model: test\n",
            )
        ),
        adapter=PydanticAdapter(FunctionModel(model)),
    )
    runtime.run_main()
    judge = runtime._globals_env["safe_action"]
    profile = AgentProfile(approval=ApprovalPolicy.dynamic(JudgeApproval(judge)))

    async def call() -> dict[str, Any]:
        return await _claude_pre_tool_use_hook(profile=profile, tools=())(
            {"tool_name": "Bash", "tool_input": {"command": "rm -rf /"}}, None, None
        )

    original = PydanticAdapter._resolve_model
    try:
        PydanticAdapter._resolve_model = lambda self, name, package_model=None: FunctionModel(model)  # type: ignore[method-assign]
        decision = asyncio.run(call())["hookSpecificOutput"]
    finally:
        PydanticAdapter._resolve_model = original  # type: ignore[method-assign]
        asyncio.run(runtime.aclose())
    assert decision["permissionDecision"] == "deny"
    assert "judge safe_action: destructive" in decision["permissionDecisionReason"]
    assert model.subjects[0]["tool"] == "Bash"


def test_a_judge_that_cannot_decide_stops_the_run() -> None:
    model = _Model(("run", {"command": "ls"}), judge_fails=True)
    with pytest.raises(Exception, match="judge model down"):
        _run(_agent("safe_action"), model)
    assert model.results == []


def test_an_approval_judge_records_its_mechanism() -> None:
    model = _Model(("run", {"command": "ls"}))
    with installed_recording_backend() as backend:
        _run(_agent("safe_action"), model)
    approval = next(span for span in backend.finished_spans if span.name == "await approval run")
    assert approval.attributes["kedi.approval.mechanism"] == "judge"
    assert approval.attributes["kedi.approval.state"] == "allowed"


def test_an_approval_judge_does_not_wait_behind_a_busy_engine() -> None:
    from kedi.engine import ThreadEngine

    model = _Model(("run", {"command": "ls"}))
    runtime = compile_program(
        parse_program(_agent("safe_action")),
        adapter=PydanticAdapter(FunctionModel(model)),
        engine=ThreadEngine(max_workers=1),
    )
    result: dict[str, Any] = {}
    worker = threading.Thread(target=lambda: result.update(value=runtime.run_main()), daemon=True)
    worker.start()
    worker.join(30)
    try:
        # The only engine worker waits for the agent run; the judge must not queue behind it.
        assert result.get("value") == "done"
    finally:
        asyncio.run(runtime.aclose())


def test_a_session_with_an_approval_judge_is_not_saved(tmp_path: Any) -> None:
    session = InteractiveSession(adapter=PydanticAdapter(FunctionModel(_Model(("run", {})))))
    session.execute(JUDGE + "> agent: pydantic\n> approval: safe_action\n")
    with pytest.raises(SessionDumpError, match="dynamic approval handlers are process-local"):
        session.dump(tmp_path / "session.json")


def test_an_approval_judge_is_equal_by_its_judge() -> None:
    runtime = compile_program(
        parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(_Model(("run", {}))))
    )
    judge = runtime._globals_env["safe_action"]
    assert JudgeApproval(judge) == JudgeApproval(judge)
    assert hash(JudgeApproval(judge)) == hash(JudgeApproval(judge))
    assert JudgeApproval(judge) != object()
    assert repr(JudgeApproval(judge).__qualname__) == "'safe_action'"
    asyncio.run(runtime.aclose())


def test_a_judge_without_a_reason_still_denies() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"verdict": False, "reason": ""})]
        )

    runtime = compile_program(parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(respond)))
    try:
        decision = JudgeApproval(runtime._globals_env["safe_action"])(
            ApprovalRequest.create(
                tool_name="run",
                arguments={},
                risk="mutating",
                adapter_shortname=None,
                description=None,
                metadata=None,
            )
        )
    finally:
        asyncio.run(runtime.aclose())
    assert (decision.decision, decision.reason) == ("deny", "judge safe_action")


# What the parser and the runtime check


def _parse_error(source: str) -> str:
    with pytest.raises(KediParseError) as caught:
        parse_program(source)
    return "\n".join(f"{d.code}: {d.message}" for d in caught.value.diagnostics)


APPROVERS = (
    "```\ndef handler(request):\n    return None\n```\n"
    "> import: decisions:\n  Probability\n"
    "> judge: needs(policy: str):\n    > question: q\n    > verdict: bool\n"
    "> judge: loose:\n    > question: q\n    > verdict: Probability\n"
    "@p():\n    = x\n"
)


@pytest.mark.parametrize(
    ("approval", "message"),
    [
        ("p", "K-APPROVAL-JUDGE: approval: 'p' is a procedure, not a judge"),
        ("needs", "K-APPROVAL-ARGS: approval: judge 'needs' takes arguments approval cannot give"),
        ("loose", "K-APPROVAL-THRESHOLD: approval: judge 'loose' needs a > threshold:"),
        ("allow now", "K-APPROVAL-VALUE: approval directive must be 'allow', 'deny', a judge's"),
    ],
)
def test_the_parser_checks_what_an_approval_names(approval: str, message: str) -> None:
    for scope in (
        f"> approval: {approval}\n",
        f"@q():\n    > if: `True`:\n        > approval: {approval}\n    = x\n",
        f"> profile: s:\n    > if: `True`:\n        > approval: {approval}\n",
    ):
        assert message in _parse_error(APPROVERS + scope)


@pytest.mark.parametrize("name", ["allow", "deny", "edit"])
def test_a_judge_cannot_take_an_approval_word(name: str) -> None:
    message = _parse_error(f"> judge: {name}:\n    > question: q\n    > verdict: bool\n")
    assert f"K-JUDGE-NAME: judge name {name!r} is an approval word" in message


@pytest.mark.parametrize(
    ("approval", "message"),
    [
        ("missing", "approval: no judge named 'missing'"),
        ("`needs`", "approval: judge 'needs' takes arguments approval cannot give"),
        ("handler", "a Python handler goes in backticks: > approval: `handler`"),
    ],
)
def test_an_approval_checks_its_judge_when_it_runs(approval: str, message: str) -> None:
    source = APPROVERS + RUN + f"> agent: pydantic\n> approval: {approval}\n"
    with pytest.raises(KediExecutionError, match=message):
        _run(source, _Model(("run", {})))
