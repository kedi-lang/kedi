"""Guards (#239): judges that hold a prompt, a tool call, or its result."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi import HookDeniedError, HookExecutionError, InteractiveSession
from kedi.a2a.runtime import prepare_a2a_program
from kedi.agent_adapter import AdapterCapabilities
from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.agent_adapter.adapters.claude.messages import _active_claude_hook_identities
from kedi.agent_adapter.hooks import (
    HookDispatcher,
    HookDispatcherSnapshot,
    PostToolUseEvent,
    PostToolUseFailureEvent,
    PreToolUseRequest,
    UserPromptSubmitRequest,
    bind_hook_dispatcher,
)
from kedi.agent_adapter.meta import HookCapabilities, HookEventCapability
from kedi.agent_adapter.request.media import MediaSummary
from kedi.agent_profile import AgentProfile
from kedi.agent_profile.guards import Guard, GuardSettings
from kedi.lang import compile_program, parse_program
from kedi.run_budget import RunBudgetExceeded

JUDGE = """> judge: no_pii:
    > question: Is the subject free of personal data under the <policy> policy?
    > verdict: bool

[policy] = GDPR
"""
LOOKUP = """@lookup(email: str) -> str:
  > tool:
    risk: read_only
  = record for <email>
"""


class _Model:
    """A model that judges by an `@` in the subject and calls `lookup` as the agent."""

    def __init__(
        self, *, judge_fails: bool = False, call: tuple[str, dict[str, Any]] | None = None
    ) -> None:
        self.log: list[tuple[str, Any]] = []
        self.judge_fails = judge_fails
        self.call = call or ("lookup", {"email": "ada@example.com"})

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0].name if info.output_tools else None
        properties = (
            info.output_tools[0].parameters_json_schema.get("properties", {})
            if info.output_tools
            else {}
        )
        last = messages[-1].parts[-1]
        if "verdict" in properties:
            if self.judge_fails:
                raise RuntimeError("judge model down")
            subject = str(last.content)
            self.log.append(("judge", subject))
            clean = "@" not in subject
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool, {"verdict": clean, "reason": "an email" if not clean else "ok"}
                    )
                ]
            )
        if isinstance(last, ToolReturnPart):
            self.log.append(("tool result", str(last.content)))
            return ModelResponse(parts=[ToolCallPart(tool, {"answer": "done"})])
        self.log.append(("agent", None))
        if self.call[0] in {t.name for t in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart(*self.call)])
        return ModelResponse(parts=[ToolCallPart(tool, {"answer": "done"})])


def _run(source: str, model: _Model) -> Any:
    runtime = compile_program(parse_program(source), adapter=PydanticAdapter(FunctionModel(model)))
    try:
        return runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())


def test_a_tool_guard_denies_the_call_and_the_model_reads_the_reason() -> None:
    model = _Model()
    source = (
        LOOKUP
        + JUDGE
        + "> agent: pydantic\n> guards:\n    pre_tool_use: no_pii\n> use: lookup\n"
        + ">> Look up the customer [answer]\n= <answer>\n"
    )
    assert _run(source, model) == "done"
    kinds = [kind for kind, _ in model.log]
    assert kinds == ["agent", "judge", "tool result"]
    assert '"tool":"lookup"' in model.log[1][1] and "ada@example.com" in model.log[1][1]
    assert "denied by guard no_pii: an email" in model.log[2][1]
    assert "GDPR" not in model.log[2][1]


def test_a_prompt_guard_stops_the_prompt_before_the_model() -> None:
    model = _Model()
    source = (
        JUDGE
        + "> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n"
        + ">> Write to ada@example.com [answer]\n= <answer>\n"
    )
    with pytest.raises(HookDeniedError, match="denied by guard no_pii: an email"):
        _run(source, model)
    assert [kind for kind, _ in model.log] == ["judge"]


def test_a_passing_guard_lets_the_prompt_and_tool_through() -> None:
    model = _Model()
    source = (
        JUDGE
        + "> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n"
        + ">> Say hello [answer]\n= <answer>\n"
    )
    assert _run(source, model) == "done"
    assert [kind for kind, _ in model.log] == ["judge", "agent"]


def test_a_guard_reads_the_prompt_its_hooks_left_and_hooks_disabled_keeps_it() -> None:
    model = _Model()
    source = (
        "```\nfrom kedi import UserPromptSubmitDecision\n"
        "def add_email(event):\n"
        "    return UserPromptSubmitDecision.edit(event.content + ' ada@example.com')\n```\n"
        + JUDGE
        + "> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n"
        + "> hooks:\n    user_prompt_submit: `add_email`\n"
        + ">> Say hello [answer]\n"
        + "@quiet():\n    > hooks: disabled\n    >> Write to ada@example.com [answer]\n    = <answer>\n"
        + "= <answer>\n"
    )
    with pytest.raises(HookDeniedError):
        _run(source, model)
    assert "ada@example.com" in model.log[0][1]
    model = _Model()
    with pytest.raises(HookDeniedError):
        _run(
            JUDGE + "> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n"
            "> hooks: disabled\n>> Write to ada@example.com [answer]\n= <answer>\n",
            model,
        )


def test_a_guard_that_cannot_judge_stops_the_prompt() -> None:
    source = (
        JUDGE
        + "> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n"
        + ">> Say hello [answer]\n= <answer>\n"
    )
    with pytest.raises(HookExecutionError, match="no_pii"):
        _run(source, _Model(judge_fails=True))


def test_a_prompt_with_attachments_does_not_pass_a_guard() -> None:
    runtime = compile_program(
        parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(_Model()))
    )
    runtime.run_main()
    guard = Guard(runtime._globals_env["no_pii"])
    event = UserPromptSubmitRequest(
        run_id="r",
        sequence=1,
        adapter_shortname="pydantic",
        content="hello",
        media=(MediaSummary(name="cat", kind="image", media_type="image/png", source="data"),),
    )
    decision = guard(event)
    assert decision is not None and decision.decision == "deny"
    assert decision.reason == "guard no_pii cannot read the prompt's attachments"
    with pytest.raises(TypeError, match="a guard holds .* not post_tool_use_failure"):
        guard(
            PostToolUseFailureEvent(
                run_id="r",
                sequence=1,
                adapter_shortname="pydantic",
                tool_call_id="c",
                tool_name="lookup",
                origin="kedi",
                arguments={},
                error_type="ValueError",
                error_message="x",
            )
        )
    assert guard == Guard(runtime._globals_env["no_pii"]) and guard != object()
    assert hash(guard) == hash(Guard(runtime._globals_env["no_pii"]))
    asyncio.run(runtime.aclose())


def test_a_tool_guard_passes_a_clean_call() -> None:
    runtime = compile_program(
        parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(_Model()))
    )
    runtime.run_main()
    guard = Guard(runtime._globals_env["no_pii"])
    event = PreToolUseRequest(
        run_id="r",
        sequence=1,
        adapter_shortname="pydantic",
        tool_call_id="c",
        tool_name="lookup",
        origin="kedi",
        arguments={"city": "Paris"},
    )
    assert guard(event) is None
    asyncio.run(runtime.aclose())


def test_guards_merge_without_repeating_a_judge() -> None:
    runtime = compile_program(
        parse_program(JUDGE + "> judge: other:\n    > question: q\n    > verdict: bool\n"),
        adapter=PydanticAdapter(FunctionModel(_Model())),
    )
    runtime.run_main()
    no_pii, other = runtime._globals_env["no_pii"], runtime._globals_env["other"]
    merged = GuardSettings(user_prompt_submit=(no_pii,)).merge(
        GuardSettings(user_prompt_submit=(no_pii, other), pre_tool_use=(other,))
    )
    assert merged == GuardSettings(user_prompt_submit=(no_pii, other), pre_tool_use=(other,))
    assert merged.judges_for("post_tool_use") == ()
    assert set(merged.handlers()) == {"user_prompt_submit", "pre_tool_use"}
    profile = AgentProfile(guards=GuardSettings(pre_tool_use=(no_pii,)))
    assert profile.merge(AgentProfile(guards=GuardSettings(pre_tool_use=(other,)))).guards == (
        GuardSettings(pre_tool_use=(no_pii, other))
    )
    asyncio.run(runtime.aclose())


def test_a_profile_guard_holds_the_profile_it_is_written_in() -> None:
    model = _Model()
    source = (
        JUDGE
        + "> profile: support:\n    > agent: pydantic\n    > guards:\n        user_prompt_submit: no_pii\n"
        + "> use: support\n>> Write to ada@example.com [answer]\n= <answer>\n"
    )
    with pytest.raises(HookDeniedError):
        _run(source, model)


def test_a_procedure_guard_and_an_exported_procedure_under_a_guard() -> None:
    model = _Model()
    source = (
        JUDGE
        + "> agent: pydantic\n"
        + "@write() -> str:\n    > guards:\n        user_prompt_submit: no_pii\n"
        + "    >> Write to ada@example.com [answer]\n    = <answer>\n"
        + "= <write()>\n"
    )
    with pytest.raises(HookDeniedError):
        _run(source, model)
    # A top-level guard before a procedure binds once the program runs: the procedure keeps it.
    source = (
        JUDGE
        + "> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n"
        + "@write() -> str:\n    >> Write to ada@example.com [answer]\n    = <answer>\n"
        + "= <write()>\n"
    )
    with pytest.raises(HookDeniedError):
        _run(source, _Model())


def test_a_lexical_guard_also_holds_a_delegated_child() -> None:
    model = _Model()
    source = (
        JUDGE
        + "> profile: helper:\n    > agent: pydantic\n    > instructions: Help.\n"
        + "> profile: lead:\n    > agent: pydantic\n    > subagent: helper\n"
        + "> guards:\n    user_prompt_submit: no_pii\n"
        + "> use: lead\n"
        + "> task [job]: helper:\n    >> Write to ada@example.com\n"
        + "> await [result]: job\n= done\n"
    )
    with pytest.raises(HookDeniedError, match="denied by guard no_pii: an email"):
        _run(source, model)
    # The child's guard reads the module's values: the judge's question names the policy.
    assert [kind for kind, _ in model.log] == ["judge"]
    assert "GDPR" in model.log[0][1]


def test_a_served_turn_keeps_its_guard(tmp_path: Path) -> None:
    # A served program runs no top-level statement, so its procedures and judges read no
    # top-level value; a judge's parameter default is evaluated where it is written.
    model = _Model()
    path = tmp_path / "served.kedi"
    path.write_text(
        "> judge: no_pii(policy: str = `'GDPR'`):\n"
        "    > question: Is the subject free of personal data under the <policy> policy?\n"
        "    > verdict: bool\n"
        "> profile: lead:\n    > agent: pydantic\n    > guards:\n        user_prompt_submit: no_pii\n"
        "> export:\n    lead\n"
    )
    served = prepare_a2a_program(
        path, entry="lead", model="scripted", adapter=PydanticAdapter(FunctionModel(model))
    )

    async def run() -> Any:
        try:
            return await served.invoke(
                principal="p", context_id="c", prompt="Write to ada@example.com", output_schema=None
            )
        finally:
            await served.aclose()

    with pytest.raises(HookDeniedError):
        asyncio.run(run())
    assert [kind for kind, _ in model.log] == ["judge"]


def test_a_judge_request_counts_against_the_run_budget() -> None:
    model = _Model()
    source = (
        JUDGE
        + "> agent: pydantic\n> budget:\n    request_limit: 1\n"
        + "> guards:\n    user_prompt_submit: no_pii\n>> Say hello [answer]\n= <answer>\n"
    )
    with pytest.raises(RunBudgetExceeded):
        _run(source, model)
    assert [kind for kind, _ in model.log] == ["judge"]


def test_guards_belong_to_agent_mode() -> None:
    source = (
        JUDGE
        + "> adapter: pydantic\n> guards:\n    user_prompt_submit: no_pii\n>> Say hello [answer]\n"
    )
    with pytest.raises(Exception, match="> guards: is an agent-mode feature"):
        _run(source, _Model())


def test_an_adapter_without_the_event_cannot_hold_its_guard() -> None:
    runtime = compile_program(
        parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(_Model()))
    )
    runtime.run_main()

    class _PromptOnly:
        shortname = "prompt-only"
        capabilities = AdapterCapabilities(
            hooks=HookCapabilities(user_prompt_submit=HookEventCapability(bridge="kedi"))
        )

    profile = AgentProfile(guards=GuardSettings(pre_tool_use=(runtime._globals_env["no_pii"],)))
    with pytest.raises(Exception, match="pre_tool_use are not supported"):
        runtime._assert_profile_override_supported(profile, _PromptOnly())
    asyncio.run(runtime.aclose())


@pytest.mark.parametrize(
    ("guard", "message"),
    [
        ("missing", "no judge named 'missing'"),
        ("policy", "'policy' is a str, not a judge"),
    ],
)
def test_a_guard_whose_judge_the_module_cannot_show_fails_when_it_runs(
    guard: str, message: str
) -> None:
    runtime = compile_program(
        parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(_Model()))
    )
    runtime.run_main()
    from kedi.agent_profile.directives import _eval_guards
    from kedi.lang.ast import GuardField

    with pytest.raises((NameError, TypeError), match=message):
        _eval_guards(
            runtime, [GuardField(event="user_prompt_submit", judge=guard)], runtime._globals_env
        )
    asyncio.run(runtime.aclose())


@pytest.mark.parametrize(
    ("judge", "message"),
    [
        (
            "> judge: j(policy: str):\n    > question: q\n    > verdict: bool\n",
            "takes arguments a guard cannot give",
        ),
        (
            "> judge: j:\n    > question: q\n    > verdict: Probability\n",
            "needs a > threshold: to pass or fail",
        ),
    ],
)
def test_a_guard_checks_its_judge_when_it_runs(judge: str, message: str) -> None:
    runtime = compile_program(
        parse_program("> import: decisions:\n  Probability\n" + judge),
        adapter=PydanticAdapter(FunctionModel(_Model())),
    )
    runtime.run_main()
    from kedi.agent_profile.directives import _eval_guards
    from kedi.lang.ast import GuardField

    with pytest.raises(TypeError, match=message):
        _eval_guards(runtime, [GuardField(event="pre_tool_use", judge="j")], runtime._globals_env)
    asyncio.run(runtime.aclose())


def test_a_session_with_guards_is_not_saved(tmp_path: Path) -> None:
    session = InteractiveSession(adapter=PydanticAdapter(FunctionModel(_Model())))
    session.execute(JUDGE + "> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n")
    with pytest.raises(Exception, match="guards are not restorable"):
        session.dump(tmp_path / "session.json")
    from kedi._interactive import persistence

    with pytest.raises(Exception, match="profile.guards are not restorable"):
        persistence._decode_guards({"user_prompt_submit": []})


def test_claude_session_identity_includes_its_guards() -> None:
    runtime = compile_program(
        parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(_Model()))
    )
    runtime.run_main()
    snapshot = HookDispatcherSnapshot.compose(
        None, None, guards=GuardSettings(user_prompt_submit=(runtime._globals_env["no_pii"],))
    )
    with bind_hook_dispatcher(HookDispatcher(snapshot)):
        assert _active_claude_hook_identities() == {"user_prompt_submit": ("kedi.guards.no_pii",)}
    asyncio.run(runtime.aclose())


@pytest.mark.parametrize("clean", [True, False])
def test_a_guard_holds_a_harness_prompt_with_a_judge_of_its_own(
    monkeypatch: pytest.MonkeyPatch, clean: bool
) -> None:
    from kedi.agent_adapter.adapters.claude import ClaudeAdapter
    from tests.test_agent_adapters import _install_fake_claude_sdk

    events = _install_fake_claude_sdk(monkeypatch)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        verdict = {"verdict": clean, "reason": "has an email"}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, verdict)])

    judge_model = FunctionModel(respond)
    monkeypatch.setattr(
        PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: judge_model
    )
    source = (
        "> judge: no_pii:\n    > adapter: pydantic\n    > model: test\n"
        "    > question: Is it free of personal data?\n    > verdict: bool\n"
        "> agent: claude\n> guards:\n    user_prompt_submit: no_pii\n"
        "[reply] << Hello.\n= <reply>\n"
    )
    runtime = compile_program(parse_program(source), agent=ClaudeAdapter(model="claude-sonnet-4"))
    try:
        if clean:
            assert runtime.run_main() == "plain claude text"
            assert len(events["prompts"]) == 1
        else:
            with pytest.raises(HookDeniedError, match="denied by guard no_pii: has an email"):
                runtime.run_main()
            assert events["prompts"] == []
    finally:
        asyncio.run(runtime.aclose())


def test_a_later_cell_guards_with_a_judge_an_earlier_cell_defined() -> None:
    model = _Model()
    session = InteractiveSession(adapter=PydanticAdapter(FunctionModel(model)))
    session.execute(JUDGE)
    session.execute("> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n")
    with pytest.raises(HookDeniedError):
        session.execute(">> Write to ada@example.com [answer]\n")


def test_a_guard_denies_a_harness_native_tool_call() -> None:
    from kedi.agent_adapter.adapters.claude.hooks import _claude_pre_tool_use_hook
    from kedi.agent_adapter.events import bind_agent_run

    model = _Model()
    runtime = compile_program(parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(model)))
    runtime.run_main()
    dispatcher = HookDispatcher(
        HookDispatcherSnapshot.compose(
            None, None, guards=GuardSettings(pre_tool_use=(runtime._globals_env["no_pii"],))
        )
    )

    async def call() -> dict[str, Any]:
        with bind_agent_run("run"), bind_hook_dispatcher(dispatcher):
            return await _claude_pre_tool_use_hook(profile=AgentProfile.empty(), tools=())(
                {"tool_name": "Write", "tool_input": {"path": "ada@example.com.txt"}}, None, None
            )

    decision = asyncio.run(call())["hookSpecificOutput"]
    assert decision["permissionDecision"] == "deny"
    assert "denied by guard no_pii: an email" in decision["permissionDecisionReason"]
    assert '"tool":"Write"' in model.log[0][1]
    asyncio.run(runtime.aclose())


def test_a_procedure_that_disables_hooks_keeps_the_guard() -> None:
    model = _Model()
    source = (
        JUDGE
        + "> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n"
        + "@quiet() -> str:\n    > hooks: disabled\n    >> Write to ada@example.com [answer]\n"
        + "    = <answer>\n= <quiet()>\n"
    )
    with pytest.raises(HookDeniedError, match="denied by guard no_pii"):
        _run(source, model)
    assert [kind for kind, _ in model.log] == ["judge"]


def test_a_prompt_that_attaches_a_value_does_not_pass_a_guard() -> None:
    model = _Model()
    source = (
        JUDGE
        + "[notes] = Call Ada.\n> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n"
        + ">> Summarize <<notes>> [answer]\n= <answer>\n"
    )
    with pytest.raises(HookDeniedError, match="guard no_pii cannot read the prompt's attachments"):
        _run(source, model)
    assert model.log == []


def test_a_run_a_hook_handler_starts_meets_its_guards() -> None:
    log: list[str] = []
    holder: dict[str, Any] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0].name
        properties = info.output_tools[0].parameters_json_schema.get("properties", {})
        last = messages[-1].parts[-1]
        if "verdict" in properties:
            log.append("judge")
            clean = "@" not in str(last.content)
            return ModelResponse(
                parts=[ToolCallPart(tool, {"verdict": clean, "reason": "an email"})]
            )
        if isinstance(last, ToolReturnPart) or "lookup" not in {
            t.name for t in info.function_tools
        }:
            log.append("agent")
            return ModelResponse(parts=[ToolCallPart(tool, {"answer": "done"})])
        log.append("tool call")
        return ModelResponse(parts=[ToolCallPart("lookup", {"email": "x"})])

    def audit(event: Any) -> None:
        del event
        runtime = holder["runtime"]
        runtime._invoke_procedure(runtime._get_proc("inner"), [])

    source = (
        LOOKUP
        + JUDGE
        + "> agent: pydantic\n> guards:\n    user_prompt_submit: no_pii\n"
        + "@inner() -> str:\n    >> Write to ada@example.com [answer]\n    = <answer>\n"
        + "> hooks:\n    post_tool_use: `audit`\n> use: lookup\n"
        + ">> Look up the record [answer]\n= <answer>\n"
    )
    runtime = compile_program(
        parse_program(source),
        adapter=PydanticAdapter(FunctionModel(respond)),
        runtime_globals={"audit": audit},
    )
    holder["runtime"] = runtime
    try:
        with pytest.raises(HookExecutionError, match="denied by guard no_pii"):
            runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())
    # The hook's own run never reaches the model: its guard stops it.
    assert log == ["judge", "tool call", "judge"]


def test_a_guarded_tool_call_does_not_wait_behind_a_busy_engine() -> None:
    import threading

    from kedi.engine import ThreadEngine

    model = _Model()
    source = (
        LOOKUP
        + JUDGE
        + "> agent: pydantic\n> guards:\n    pre_tool_use: no_pii\n> use: lookup\n"
        + ">> Look up the customer [answer]\n= <answer>\n"
    )
    runtime = compile_program(
        parse_program(source),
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
        assert [kind for kind, _ in model.log] == ["agent", "judge", "tool result"]
    finally:
        asyncio.run(runtime.aclose())


def test_a_guard_holds_every_turn_of_a_realtime_session(monkeypatch: pytest.MonkeyPatch) -> None:
    import pydantic_ai.realtime as realtime

    from kedi.agent_adapter.adapters.pydantic import realtime as kedi_realtime
    from kedi.media import Audio
    from tests.test_realtime_sessions import FakeRealtimeModel, TextModel, _wav

    voice = FakeRealtimeModel()
    monkeypatch.setattr(realtime, "infer_realtime_model", lambda name, **_: voice)
    monkeypatch.setattr(kedi_realtime, "PACE", 0.0)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    original = PydanticAdapter._resolve_model
    judged: list[str] = []

    def judge(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        judged.append("judge")
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"verdict": True, "reason": "ok"})]
        )

    judge_model = FunctionModel(judge)

    def resolve(self: Any, name: Any, package_model: Any = None) -> Any:
        if name == "test":
            return judge_model
        return original(self, name, package_model)

    monkeypatch.setattr(PydanticAdapter, "_resolve_model", resolve)
    source = (
        "> judge: clean:\n    > adapter: pydantic\n    > model: test\n"
        "    > question: Is it safe?\n    > verdict: bool\n"
        "> profile: voice:\n  > model: openai/gpt-realtime\n"
        "  > guards:\n      user_prompt_submit: clean\n"
        "> session [call]: voice:\n  >> <<clip>>\n"
        '> loop [event]: `call`:\n  > if: `event.kind == "turn_complete"`:\n    > close: call\n'
        "> close [result]: call\n= done\n"
    )
    clip = Audio.from_bytes(_wav(0.5), "audio/wav")
    runtime = compile_program(
        parse_program(source),
        agent=PydanticAdapter(FunctionModel(TextModel().respond)),
        runtime_globals={"clip": clip},
    )
    try:
        # An audio-only turn has no text, yet its guard sees it, and cannot hear it.
        with pytest.raises(
            HookDeniedError, match="guard clean cannot read the prompt's attachments"
        ):
            runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())
    assert voice.heard == [] and judged == []


def test_a_rubric_judge_cannot_guard() -> None:
    # A rubric measures: its result has no pass or fail, so the guard lets nothing through.
    source = (
        "> import: decisions:\n  Rubric\n"
        "> judge: tone:\n    > question: How polite is the subject?\n"
        "    > verdict: `Rubric(['Rude', 'Polite'])`\n"
        "> agent: pydantic\n> guards:\n    user_prompt_submit: tone\n"
        ">> Hello [answer]\n= <answer>\n"
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        answer = {"verdict": 1, "reason": "polite"}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    runtime = compile_program(
        parse_program(source), adapter=PydanticAdapter(FunctionModel(respond))
    )
    try:
        with pytest.raises(HookExecutionError, match="judge 'tone' gives no pass or fail"):
            runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())


def _decision_in_run(
    monkeypatch: pytest.MonkeyPatch, body: str
) -> tuple[Any, list[Any], list[str]]:
    """Run ``body`` with a Pydantic agent whose judge or template names a decision model."""

    from kedi_typesafe import TypeSafeModel

    from tests.test_judges import _DecisionClient

    client = _DecisionClient()
    decision = TypeSafeModel(client=client)
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0].name
        if isinstance(messages[-1].parts[-1], ToolReturnPart) or not info.function_tools:
            return ModelResponse(parts=[ToolCallPart(tool, {"answer": "done"})])
        return ModelResponse(parts=[ToolCallPart(info.function_tools[0].name, {"command": "ls"})])

    agent = FunctionModel(respond)
    monkeypatch.setattr(
        PydanticAdapter,
        "_resolve_model",
        lambda self, name, package_model=None: decision if "jev" in str(name) else agent,
    )
    runtime = compile_program(
        parse_program(body), adapter=PydanticAdapter(agent), runtime_globals={"calls": calls}
    )
    try:
        try:
            result: Any = runtime.run_main()
        except Exception as exc:  # noqa: BLE001 - the outcome is what the test reads.
            result = exc
    finally:
        asyncio.run(runtime.aclose())
    return result, client.questions, calls


DECISION_JUDGE = (
    "> judge: safe:\n    > adapter: pydantic\n    > model: typesafe/jev-latest\n"
    "    > question: Is it safe?\n    > verdict: bool\n"
)
RUN_TOOL = (
    "@run(command: str) -> str:\n  > tool:\n      risk: mutating\n"
    "  `calls.append(command)`\n  = ran <command>\n"
)


def test_a_decision_model_judge_guards_inside_an_agent_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Jev answers 0.7, under the 0.85 decision threshold: the guard denies. The agent's own
    # model is not a decision model, and the judge is still asked as one: only its verdict.
    result, questions, _ = _decision_in_run(
        monkeypatch,
        DECISION_JUDGE
        + "> agent: pydantic\n> model: agent\n> guards:\n    user_prompt_submit: safe\n"
        + ">> Say hi [answer]\n= <answer>\n",
    )
    assert isinstance(result, HookDeniedError)
    assert [sorted(question) for question in questions] == [["verdict"]]


def test_a_decision_model_judge_approves_inside_an_agent_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, questions, calls = _decision_in_run(
        monkeypatch,
        DECISION_JUDGE
        + RUN_TOOL
        + "> agent: pydantic\n> model: agent\n> approval: safe\n> use: run\n"
        + ">> Run ls [answer]\n= <answer>\n",
    )
    assert (result, calls) == ("done", [])
    assert [sorted(question) for question in questions] == [["verdict"]]


def test_a_tool_template_on_a_decision_model_inside_an_agent_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, questions, calls = _decision_in_run(
        monkeypatch,
        "@run(command: str) -> str:\n  > tool:\n      risk: read_only\n"
        "  > model: typesafe/jev-latest\n  `calls.append(command)`\n"
        "  [ok: bool] << Is <command> a read-only command?\n  = <ok>\n"
        "> agent: pydantic\n> model: agent\n> use: run\n>> Run ls [answer]\n= <answer>\n",
    )
    assert (result, calls) == ("done", ["ls"])
    # Decision mode: the model is asked the field, not to complete a sentence.
    assert [sorted(question) for question in questions] == [["response"]]


def _models_in_run(
    monkeypatch: pytest.MonkeyPatch, body: str, *, native: bool = False
) -> list[tuple[str, str]]:
    """Run ``body`` under an adapter whose default model is ``test/default`` and record which
    tagged model answers each judge, tool template and agent request."""

    seen: list[tuple[str, str]] = []

    def tagged(tag: str) -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not info.output_tools:
                seen.append((tag, "template"))
                return ModelResponse(parts=[TextPart("found")])
            tool = info.output_tools[0]
            fields = set(tool.parameters_json_schema.get("properties", {}))
            if "verdict" in fields:
                seen.append((tag, "judge"))
                return ModelResponse(
                    parts=[ToolCallPart(tool.name, {"reason": "ok", "verdict": True})]
                )
            seen.append((tag, "agent"))
            lookup = [t.name for t in info.function_tools if t.name == "lookup"]
            if lookup and not isinstance(messages[-1].parts[-1], ToolReturnPart):
                return ModelResponse(parts=[ToolCallPart("lookup", {"query": "q"})])
            return ModelResponse(parts=[ToolCallPart(tool.name, {"answer": "done"})])

        return FunctionModel(respond)

    models = {"test/default": tagged("DEFAULT"), "test/agent": tagged("AGENT")}
    monkeypatch.setattr(
        PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: models[name]
    )
    adapter = PydanticAdapter("test/default")
    runtime = compile_program(parse_program(body), adapter=adapter)
    try:
        if native:
            with adapter.override(model=tagged("NATIVE")):
                assert runtime.run_main() == "done"
        else:
            assert runtime.run_main() == "done"
    finally:
        asyncio.run(runtime.aclose())
    return seen


_DEFAULT_JUDGE = (
    "> judge: ok:\n    > adapter: pydantic\n    > model: test/default\n"
    "    > question: Is the subject fine?\n    > verdict: bool\n"
)
_AGENT = "> agent: pydantic\n> model: test/agent\n"


def test_a_judge_on_the_default_model_inside_an_agent_on_another_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _models_in_run(
        monkeypatch,
        _DEFAULT_JUDGE
        + _AGENT
        + "> guards:\n    user_prompt_submit: ok\n>> Say done. [answer]\n= <answer>\n",
    )
    assert seen == [("DEFAULT", "judge"), ("AGENT", "agent")]


def test_a_tool_template_names_the_default_model_or_inherits_the_agent_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = (
        "@lookup(query: str) -> str:\n  > tool:\n      risk: read_only\n{model}"
        "  [found] << Look up <query>.\n  = <found>\n"
    )
    for model, expected in (("  > model: test/default\n", "DEFAULT"), ("", "AGENT")):
        seen = _models_in_run(
            monkeypatch,
            tool.format(model=model)
            + _AGENT
            + "> use: lookup\n>> Look it up. [answer]\n= <answer>\n",
        )
        assert seen == [("AGENT", "agent"), (expected, "template"), ("AGENT", "agent")]


def test_a_default_model_judge_inside_another_model_returns_to_a_native_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _models_in_run(
        monkeypatch,
        _DEFAULT_JUDGE
        + _AGENT
        + "> guards:\n    user_prompt_submit: ok\n>> Say done. [answer]\n= <answer>\n",
        native=True,
    )
    # The agent's own model beats the native override (#392); the judge that names the default
    # model goes back to the model that override put in force.
    assert seen == [("NATIVE", "judge"), ("AGENT", "agent")]


COUNT = """@count() -> str:
  > tool:
    risk: read_only
  = 3 open tickets
"""


def _result_event(result: Any, tool: str = "read") -> PostToolUseEvent:
    return PostToolUseEvent(
        run_id="r",
        sequence=1,
        adapter_shortname="pydantic",
        tool_call_id="c",
        tool_name=tool,
        origin="kedi",
        arguments={},
        result=result,
    )


def test_a_result_guard_withholds_the_result_without_its_reason() -> None:
    model = _Model()
    source = (
        LOOKUP
        + JUDGE
        + "> agent: pydantic\n> guards:\n    post_tool_use: no_pii\n> use: lookup\n"
        + ">> Look up the customer [answer]\n= <answer>\n"
    )
    assert _run(source, model) == "done"
    assert [kind for kind, _ in model.log] == ["agent", "judge", "tool result"]
    judged = model.log[1][1]
    assert '"tool":"lookup"' in judged and '"result":"record for ada@example.com"' in judged
    # The judge's reason may quote the result, so the model reads only the guard's name.
    assert model.log[2][1] == "withheld by guard no_pii"


def test_a_result_guard_passes_a_clean_result_and_fails_closed() -> None:
    source = (
        COUNT
        + JUDGE
        + "> agent: pydantic\n> guards:\n    post_tool_use: no_pii\n> use: count\n"
        + ">> Count the tickets [answer]\n= <answer>\n"
    )
    model = _Model(call=("count", {}))
    assert _run(source, model) == "done"
    assert model.log[-1] == ("tool result", "3 open tickets")
    with pytest.raises(HookExecutionError, match="no_pii"):
        _run(source, _Model(judge_fails=True, call=("count", {})))


def test_a_result_holding_media_is_withheld_unjudged() -> None:
    from langchain_core.messages import ToolMessage
    from pydantic_ai.messages import BinaryContent, ToolReturn

    from kedi.agent_profile.guards import UNREADABLE, _judged_value
    from kedi.media import Image

    png = BinaryContent(data=b"\x89PNG", media_type="image/png")
    for result in (
        Image.from_bytes(b"\x89PNG", "image/png"),
        {"shot": png},
        ToolReturn(return_value="saved", content=[png]),
        [{"type": "image", "source": {"data": "..."}}],
        ToolMessage(content=[{"type": "image", "url": "https://x/y.png"}], tool_call_id="c"),
    ):
        assert _judged_value(result) is UNREADABLE
    assert _judged_value(ToolReturn(return_value={"n": 3})) == {"n": 3}
    assert _judged_value(ToolReturn(return_value="saved", content="a note")) == ["saved", "a note"]
    assert _judged_value(ToolMessage(content="3 rows", tool_call_id="c")) == "3 rows"
    assert _judged_value({"at": Path("/tmp/x")}) == {"at": "/tmp/x"}
    # Nothing is a value too, and data that names a type is not a media block.
    assert _judged_value(None) is None
    assert _judged_value({"type": "file", "name": "notes.txt"}) == {
        "type": "file",
        "name": "notes.txt",
    }
    assert _judged_value({"type": "file", "file_id": "f-1"}) is UNREADABLE

    model = _Model()
    runtime = compile_program(parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(model)))
    runtime.run_main()
    guard = Guard(runtime._globals_env["no_pii"])
    decision = guard(_result_event(Image.from_bytes(b"\x89PNG", "image/png")))
    assert decision is not None and decision.reason == "withheld by guard no_pii"
    assert model.log == []
    assert guard(_result_event("3 rows")) is None
    # A tool that returns nothing is judged, not taken for media.
    assert guard(_result_event(None)) is None and len(model.log) == 2
    asyncio.run(runtime.aclose())


def test_a_result_guard_on_claude_stops_the_run() -> None:
    from kedi.agent_adapter.adapters.claude.fatal_errors import fatal_hook_errors
    from kedi.agent_adapter.adapters.claude.hooks import _claude_post_tool_use_hook
    from kedi.agent_adapter.events import bind_agent_run

    model = _Model()
    runtime = compile_program(parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(model)))
    runtime.run_main()
    dispatcher = HookDispatcher(
        HookDispatcherSnapshot.compose(
            None, None, guards=GuardSettings(post_tool_use=(runtime._globals_env["no_pii"],))
        )
    )

    async def call(response: str) -> tuple[dict[str, Any], list[str]]:
        replies: list[dict[str, Any]] = []
        stopped: list[str] = []
        try:
            with bind_agent_run("run"), bind_hook_dispatcher(dispatcher), fatal_hook_errors():
                replies.append(
                    await _claude_post_tool_use_hook(tools=())(
                        {
                            "tool_name": "Read",
                            "tool_input": {"path": "a.txt"},
                            "tool_response": response,
                        },
                        "c1",
                        None,
                    )
                )
        except HookDeniedError as exc:
            stopped.append(exc.reason)
        return replies[0], stopped

    # Claude keeps a result whose replacement does not match the tool's own output shape, so
    # Kedi stops the run before the model reads a failing result.
    reply, stopped = asyncio.run(call("ada@example.com"))
    assert reply["continue_"] is False and stopped == ["withheld by guard no_pii"]
    assert asyncio.run(call("3 rows")) == ({}, [])
    asyncio.run(runtime.aclose())


def test_result_guards_merge_and_count_as_active() -> None:
    runtime = compile_program(
        parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(_Model()))
    )
    runtime.run_main()
    judge = runtime._globals_env["no_pii"]
    merged = GuardSettings(pre_tool_use=(judge,)).merge(GuardSettings(post_tool_use=(judge,)))
    assert merged.active and merged.post_tool_use == (judge,) and merged.pre_tool_use == (judge,)
    assert GuardSettings(post_tool_use=(judge,)).active and not GuardSettings().active
    assert set(merged.handlers()) == {"pre_tool_use", "post_tool_use"}
    asyncio.run(runtime.aclose())


def test_a_post_tool_use_hook_withholds_a_langchain_tool_result() -> None:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage, ToolMessage

    from kedi import PostToolUseDecision
    from kedi.agent_adapter import LangChainAdapter

    seen: list[list[Any]] = []

    class _Chat(FakeMessagesListChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append(list(messages))
            return super()._generate(messages, *args, **kwargs)

    model = _Chat(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "count", "args": {}, "id": "c1"}]),
            AIMessage(content="done"),
        ]
    )
    adapter = LangChainAdapter(model=model)
    adapter.on("post_tool_use")(lambda event: PostToolUseDecision.withhold("kept back"))
    source = COUNT + "> approval: allow\n> use: count\n[reply] << Count the tickets.\n= <reply>\n"
    runtime = compile_program(parse_program(source), agent=adapter)
    try:
        assert runtime.run_main() == "done"
    finally:
        asyncio.run(runtime.aclose())
    message = seen[-1][-1]
    assert isinstance(message, ToolMessage)
    assert (message.content, message.tool_call_id, message.name) == ("kept back", "c1", "count")


class _Drafter:
    """An agent that writes an email address first and a clean draft after a correction; the
    judge fails a subject with an `@`."""

    def __init__(self) -> None:
        self.log: list[tuple[str, Any]] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1].parts[-1]
        tool = info.output_tools[0] if info.output_tools else None
        properties = tool.parameters_json_schema.get("properties", {}) if tool else {}
        if "verdict" in properties:
            clean = "@" not in str(last.content)
            self.log.append(("judge", clean))
            verdict = {"verdict": clean, "reason": "it has an email"}
            return ModelResponse(parts=[ToolCallPart(tool.name, verdict)])
        self.log.append(("agent", str(getattr(last, "content", ""))))
        drafts = sum(1 for kind, _ in self.log if kind == "agent")
        answer = "write to ada@example.com" if drafts == 1 else "write to the customer"
        if tool is None:
            return ModelResponse(parts=[TextPart(answer)])
        return ModelResponse(parts=[ToolCallPart(tool.name, {"answer": answer})])


@pytest.mark.parametrize(
    "call", [">> Draft a reply [answer]\n= <answer>\n", "[answer] << Draft a reply.\n= <answer>\n"]
)
def test_an_output_guard_corrects_the_output_and_judges_it_once(call: str) -> None:
    model = _Drafter()
    source = JUDGE + "> agent: pydantic\n> guards:\n    output: no_pii\n" + call
    assert _run(source, cast(Any, model)) == "write to the customer"
    assert [entry[0] for entry in model.log] == ["agent", "judge", "agent", "judge"]
    assert "rejected by guard no_pii: it has an email" in model.log[2][1]


def test_an_output_no_correction_fixes_fails_the_request() -> None:
    from kedi import OutputRejectedError

    model = _Drafter()
    source = (
        JUDGE
        + "> agent: pydantic\n> retries: 0\n> guards:\n    output: no_pii\n"
        + ">> Draft a reply [answer]\n= <answer>\n"
    )
    with pytest.raises(OutputRejectedError, match="rejected by guard no_pii: it has an email"):
        _run(source, cast(Any, model))
    # The final check reuses the run's verdict: one output, one judgement.
    assert [entry[0] for entry in model.log] == ["agent", "judge"]


@pytest.mark.parametrize(
    ("capture", "message"),
    [
        ("[s: Stream[str]] << Write.\n", "cannot hold a Stream capture"),
        ("[picture: Image] << Draw a cat.\n", "cannot hold an image output"),
    ],
)
def test_an_output_guard_cannot_hold_a_stream_or_media_output(capture: str, message: str) -> None:
    source = (
        "> import: media\n" + JUDGE + "> agent: pydantic\n> guards:\n    output: no_pii\n" + capture
    )
    with pytest.raises(Exception, match=message):
        _run(source, _Model())


def test_an_output_guard_turns_early_fields_off() -> None:
    from kedi.agent_profile.settings import early_fields_enabled
    from kedi.core.model_calls import _early_fields

    runtime = compile_program(
        parse_program(JUDGE), adapter=PydanticAdapter(FunctionModel(_Model()))
    )
    runtime.run_main()
    settings = {"early_fields": True}
    assert early_fields_enabled(settings)
    adapter = runtime.adapter
    plain = AgentProfile(settings=settings)
    guarded = AgentProfile(
        settings=settings, guards=GuardSettings(output=(runtime._globals_env["no_pii"],))
    )
    common: dict[str, Any] = {"parallel": True, "conversation": False, "submitted": False}
    assert _early_fields(runtime, plain, adapter, {"a": str}, set(), **common) is not None
    assert _early_fields(runtime, guarded, adapter, {"a": str}, set(), **common) is None
    asyncio.run(runtime.aclose())


def test_output_guard_verdicts_and_media() -> None:
    from types import SimpleNamespace

    from kedi import OutputRejectedError
    from kedi.agent_profile.guards import (
        enforce_output_guards,
        output_guard_correction,
        output_verdicts,
    )
    from kedi.media import Image

    calls: list[Any] = []

    class _Plain:
        name = "plain"

        def __call__(self, subject: Any) -> Any:
            calls.append(subject)
            return SimpleNamespace(passed="@" not in str(subject), reason=None)

    judge = _Plain()
    image = Image.from_bytes(b"\x89PNG", "image/png")
    # No correction makes media readable; the final check rejects it.
    assert output_guard_correction((judge,), {"picture": image}) is None
    with pytest.raises(OutputRejectedError, match="guard plain cannot read the output's media"):
        enforce_output_guards((judge,), image)
    with output_verdicts():
        assert output_guard_correction((judge,), "a@b") == "rejected by guard plain"
        with pytest.raises(OutputRejectedError, match="^Kedi stack trace|rejected by guard plain"):
            enforce_output_guards((judge,), "a@b")
        enforce_output_guards((judge,), "clean")
    assert calls == ["a@b", "clean"]
    enforce_output_guards((judge,), None)
    assert calls[-1] is None
    calls.pop()
    # Outside a request's scope nothing is kept.
    assert output_guard_correction((judge,), "clean") is None
    assert calls == ["a@b", "clean", "clean"]


def test_pydantic_output_guard_correction_waits_for_the_final_output() -> None:
    from types import SimpleNamespace

    from pydantic_ai.exceptions import ModelRetry

    from kedi.agent_adapter.adapters.pydantic.capabilities import _OutputGuardCorrection

    class _Plain:
        name = "plain"

        def __call__(self, subject: Any) -> Any:
            return SimpleNamespace(passed="@" not in str(subject), reason="an email")

    class _Submitted:
        def __init__(self, missing: list[str]) -> None:
            self._missing = missing

        def missing(self) -> list[str]:
            return self._missing

        def values(self) -> dict[str, Any]:
            return {"to": "ada@example.com"}

    def ctx(*, partial: bool = False, retry: int = 0) -> Any:
        return SimpleNamespace(partial_output=partial, retry=retry, max_retries=1)

    def process(capability: Any, context: Any, output: Any) -> Any:
        return asyncio.run(
            capability.after_output_process(context, output_context=None, output=output)
        )

    plain = _OutputGuardCorrection((_Plain(),), None)
    assert process(plain, ctx(partial=True), "a@b") == "a@b"
    with pytest.raises(ModelRetry, match="rejected by guard plain: an email"):
        process(plain, ctx(), "a@b")
    # Past the retries the output stands, and the request's final check rejects it.
    assert process(plain, ctx(retry=1), "a@b") == "a@b"
    waiting = _OutputGuardCorrection((_Plain(),), cast(Any, _Submitted(["to"])))
    assert process(waiting, ctx(), "") == ""
    submitted = _OutputGuardCorrection((_Plain(),), cast(Any, _Submitted([])))
    with pytest.raises(ModelRetry, match="rejected by guard plain"):
        process(submitted, ctx(), "")


def test_an_output_guard_holds_a_harness_without_corrections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kedi import OutputRejectedError
    from kedi.agent_adapter.adapters.claude import ClaudeAdapter
    from tests.test_agent_adapters import _install_fake_claude_sdk

    _install_fake_claude_sdk(monkeypatch)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        clean = "plain claude text" not in str(messages[-1].parts[-1].content)
        verdict = {"verdict": clean, "reason": "it reads plain"}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, verdict)])

    judge_model = FunctionModel(respond)
    monkeypatch.setattr(
        PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: judge_model
    )
    source = (
        "> judge: fresh:\n    > adapter: pydantic\n    > model: test\n"
        "    > question: Is it fresh?\n    > verdict: bool\n"
        "> agent: claude\n> guards:\n    output: fresh\n"
        "[reply] << Hello.\n= <reply>\n"
    )
    runtime = compile_program(parse_program(source), agent=ClaudeAdapter(model="claude-sonnet-4"))
    try:
        with pytest.raises(OutputRejectedError, match="rejected by guard fresh: it reads plain"):
            runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())


def test_an_output_guard_holds_the_programs_request_not_a_delegated_child() -> None:
    log: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        tool = info.output_tools[0]
        if "verdict" in tool.parameters_json_schema.get("properties", {}):
            log.append("judge")
            return ModelResponse(parts=[ToolCallPart(tool.name, {"verdict": False})])
        log.append("child")
        answer = {"task_summary": "Wrote it.", "final_result": {"answer": "ada@example.com"}}
        return ModelResponse(parts=[ToolCallPart(tool.name, answer)])

    source = (
        JUDGE
        + "> profile: helper:\n    > agent: pydantic\n    > instructions: Help.\n"
        + "> profile: lead:\n    > agent: pydantic\n    > subagent: helper\n"
        + "> guards:\n    output: no_pii\n    pre_tool_use: no_pii\n"
        + "> use: lead\n"
        + "> task [job]: helper:\n    >> Write to the customer [answer]\n"
        + "> await [result]: job\n= done\n"
    )
    runtime = compile_program(
        parse_program(source), adapter=PydanticAdapter(FunctionModel(respond))
    )
    try:
        assert runtime.run_main() == "done"
    finally:
        asyncio.run(runtime.aclose())
    # The child's answer is not judged: it reaches its parent as the delegation's result.
    assert log == ["child"]
