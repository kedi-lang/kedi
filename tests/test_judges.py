"""Judges (#239): `> judge:` definitions, their calls and results."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import pytest
from kedi_typesafe import TypeSafeModel
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from typesafe_sdk import NoulAnswer, Score, ScoreAnswer, SystemOneResponse, Usage

from kedi import JudgeError, JudgeResult
from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.agent_adapter.request.context import observe_requests
from kedi.agent_adapter.request.models import RenderedRequest
from kedi.lang import compile_program, parse_program
from kedi.lang.ast import JudgeDefStmt
from kedi.lang.parser import KediParseError
from kedi.optimization.utils import normalize_metric_result
from kedi.telemetry import install_backend, restore_backend
from kedi.tests_runner import run_evals
from tests.telemetry_helpers import RecordingTelemetryBackend

RUBRIC = """> import: decisions:
  Rubric
> judge: faithfulness(source: str):
    > question: How faithfully does the subject summarize <source>?
    > verdict: `Rubric(["Unfaithful", "Partly faithful", "Fully faithful"])`
"""


def _model(verdict: Any, reason: str = "because", seen: list[AgentInfo] | None = None) -> Any:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        if seen is not None:
            seen.append(info)
        tool = info.output_tools[0]
        return ModelResponse(
            parts=[ToolCallPart(tool.name, {"verdict": verdict, "reason": reason})]
        )

    return FunctionModel(respond)


def _run(source: str, model: Any) -> Any:
    runtime = compile_program(parse_program(source), adapter=PydanticAdapter(model))
    try:
        return runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())


def _result(source: str, model: Any, call: str) -> JudgeResult:
    runtime = compile_program(
        parse_program(source + f"[result: JudgeResult] = `{call}`\n"),
        adapter=PydanticAdapter(model),
    )
    try:
        runtime.run_main()
        return runtime._globals_env["result"]
    finally:
        asyncio.run(runtime.aclose())


def _parse_error(source: str) -> str:
    with pytest.raises(KediParseError) as caught:
        parse_program(source)
    return "\n".join(f"{d.code}: {d.message}" for d in caught.value.diagnostics)


# Definitions


def test_a_judge_parses_with_parameters_and_members() -> None:
    program = parse_program(
        "> judge: j(source: str, policy: str = `'GDPR'`):\n"
        "    > adapter: pydantic\n"
        "    > model: openai/gpt-5\n"
        "    > effort: low\n"
        "    > settings:\n"
        "        temperature: 0\n"
        "    # a comment\n"
        "    > question:\n"
        "        Is the subject faithful to <source>\n"
        "        under <policy>?\n"
        "    > verdict: Probability\n"
        "    > threshold: 0.8\n"
    )
    judge = program.toplevel_body[0]
    assert isinstance(judge, JudgeDefStmt)
    assert judge.params == ["source", "policy"]
    assert judge.param_defaults == {"policy": "'GDPR'"}
    assert [type(d).__name__ for d in judge.directives] == [
        "AdapterDirectiveStmt",
        "ModelDirectiveStmt",
        "EffortDirectiveStmt",
        "SettingsDirectiveStmt",
    ]
    assert len(judge.question) == 2
    assert judge.verdict_type_annotation == "Probability"
    assert judge.threshold_plain == "0.8"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "@p():\n    > judge: j:\n        > question: q\n        > verdict: bool\n    = x\n",
            "K-JUDGE-SCOPE: '> judge:' is only valid at top level",
        ),
        ("> judge: class:\n    > question: q\n    > verdict: bool\n", "K-JUDGE-NAME"),
        ("> judge: j:\n    > verdict: bool\n", "K-JUDGE-QUESTION"),
        ("> judge: j:\n    > question: q\n", "K-JUDGE-VERDICT: judge 'j' needs a '> verdict:'"),
        (
            "> judge: j:\n    > question: q\n    > question: r\n    > verdict: bool\n",
            "K-JUDGE-DUP: judge 'j' can define only one '> question:'",
        ),
        (
            "> judge: j:\n    > question: q\n    > verdict: float\n",
            "K-JUDGE-VERDICT: a verdict is bool, Probability, or a backtick type or Rubric([...]), "
            "not 'float'",
        ),
        (
            "> judge: j(subject):\n    > question: q\n    > verdict: bool\n",
            "K-JUDGE-PARAM",
        ),
        (
            "> judge: j:\n    > question: q\n    > verdict: bool\n    > threshold: 0.5\n",
            "K-JUDGE-THRESHOLD: judge 'j' has a bool verdict",
        ),
        (
            "> judge: j:\n    > question: q\n    > verdict: Probability\n    > threshold: high\n",
            "K-JUDGE-THRESHOLD: a threshold is a probability above 0, up to 1, not 'high'",
        ),
        (
            "> judge: j:\n    > question: q\n    > verdict: Probability\n    > threshold: 1.5\n",
            "K-JUDGE-THRESHOLD: a threshold is a probability above 0, up to 1, not '1.5'",
        ),
        (
            "> judge: j:\n    > question: q\n    > verdict: Probability\n    > threshold: 0\n",
            "K-JUDGE-THRESHOLD: a threshold is a probability above 0, up to 1, not '0'",
        ),
        (
            # A level is not a threshold: a rubric measures, and has no pass or fail.
            "> judge: j:\n    > question: q\n    > verdict: `Rubric(['a', 'b'])`\n"
            "    > threshold: b\n",
            "K-JUDGE-THRESHOLD: a threshold is a probability above 0, up to 1, not 'b'",
        ),
        (
            "> judge: j:\n    > question: q\n    > verdict: Optional[bool]\n",
            "K-JUDGE-VERDICT: a verdict is bool, Probability, or a backtick type or Rubric([...]), "
            "not 'Optional[bool]'",
        ),
    ],
)
def test_the_parser_reports_a_malformed_judge(source: str, message: str) -> None:
    assert message in _parse_error(source)


def test_a_computed_verdict_and_threshold_wait_for_the_run() -> None:
    program = parse_program(
        "> judge: j:\n    > question: q\n    > verdict: `T`\n    > threshold: `0.5`\n"
        "> judge: k:\n    > question: q\n    > verdict: `T`\n    > threshold: 0.7\n"
    )
    assert [stmt.threshold_code for stmt in program.toplevel_body] == ["0.5", None]


# Calls


def test_a_rubric_judge_returns_the_nearest_level_and_its_score() -> None:
    seen: list[AgentInfo] = []
    requests: list[RenderedRequest] = []
    with observe_requests(requests.append):
        result = _result(RUBRIC, _model(1.4, "mostly", seen), "faithfulness('x', source='y')")
    assert result == JudgeResult(
        judge="faithfulness", verdict="Partly faithful", score=0.7, reason="mostly"
    )
    assert result.feedback == "mostly"
    assert str(result) == "faithfulness: Partly faithful (score 0.70)"
    schema = seen[0].output_tools[0].parameters_json_schema["properties"]["verdict"]
    assert schema["description"] == "How faithfully does the subject summarize y?"
    assert schema["x-typesafe"]["criteria"] == ["Unfaithful", "Partly faithful", "Fully faithful"]
    # Every model reads the levels, worst first, with the numbers their scores are.
    assert "0. Unfaithful\n1. Partly faithful\n2. Fully faithful" in requests[0].user


@pytest.mark.parametrize(
    ("answer", "verdict", "score"),
    [(0, "Unfaithful", 0.0), (0.5, "Partly faithful", 0.25), (2, "Fully faithful", 1.0)],
)
def test_a_rubric_verdict_is_the_nearest_level(answer: float, verdict: str, score: float) -> None:
    result = _result(RUBRIC, _model(answer), "faithfulness('x', 'y')")
    assert (result.verdict, result.score) == (verdict, score)


def test_a_rubric_measures_and_has_no_pass_or_fail() -> None:
    result = _result(RUBRIC, _model(2), "faithfulness('x', 'y')")
    with pytest.raises(JudgeError, match="judge 'faithfulness' gives no pass or fail"):
        result.passed
    with pytest.raises(JudgeError, match="has a rubric verdict, which takes no threshold"):
        _result(RUBRIC + "    > threshold: `0.5`\n", _model(2), "faithfulness('x', 'y')")


def test_a_probability_judge_compares_its_threshold() -> None:
    source = (
        "> import: decisions:\n  Probability\n"
        "> judge: safe:\n    > question: Is it safe?\n    > verdict: Probability\n"
        "    > threshold: 0.9\n"
    )
    result = _result(source, _model(0.95), "safe('hello')")
    assert (result.verdict, result.score, result.threshold, result.passed) == (
        0.95,
        0.95,
        0.9,
        True,
    )


def test_a_bool_judge_passes_when_true() -> None:
    source = "> judge: short:\n    > question: Is it short?\n    > verdict: bool\n"
    result = _result(source, _model(False, "too long"), "short('a very long text')")
    assert (result.verdict, result.score, result.passed) == (False, 0.0, False)
    assert result.threshold is None


def test_reading_passed_without_a_threshold_names_the_judge() -> None:
    source = (
        "> import: decisions:\n  Probability\n"
        "> judge: likely:\n    > question: Is it likely?\n    > verdict: Probability\n"
    )
    result = _result(source, _model(0.4), "likely('x')")
    assert str(result) == "likely: 0.4 (score 0.40)"
    with pytest.raises(JudgeError, match="judge 'likely' gives no pass or fail"):
        result.passed


@pytest.mark.parametrize(
    ("verdict", "threshold", "answer", "expected"),
    [
        ("`Annotated[float, Rubric(['low', 'mid', 'high'])]`", None, 1.6, ("high", None)),
        ("`Rubric(LEVELS)`", None, 0.4, ("low", None)),
        ("`Probability`", "`0.5`", 0.7, (0.7, True)),
        ("`Annotated[float, Field(ge=0, le=1)]`", "0.8", 0.7, (0.7, False)),
        ("`bool`", None, True, (True, True)),
    ],
)
def test_a_computed_verdict_is_classified_by_its_schema(
    verdict: str, threshold: str | None, answer: Any, expected: tuple[Any, Any]
) -> None:
    source = (
        "```\nfrom typing import Annotated\nfrom pydantic import Field\n"
        "from kedi.decisions import Probability, Rubric\nLEVELS = ['low', 'mid', 'high']\n```\n"
        f"> judge: j:\n    > question: How good?\n    > verdict: {verdict}\n"
        + (f"    > threshold: {threshold}\n" if threshold else "")
    )
    result = _result(source, _model(answer), "j('x')")
    assert result.verdict == expected[0]
    assert result._passed is expected[1]


@pytest.mark.parametrize(
    ("verdict", "threshold", "message"),
    [
        ("`str`", None, "a verdict is bool, Probability or a Rubric, not `str`"),
        ("`5`", None, "a verdict is bool, Probability or a Rubric, not `5`"),
        ("`Callable[[], int]`", None, "Cannot generate a JsonSchema"),
        ("`missing`", None, "Invalid type expression 'missing'"),
        ("`bool`", "`0.5`", "has a bool verdict: it takes no threshold"),
        ("Probability", "`[1]`", "a threshold is a probability above 0, up to 1, not [1]"),
        ("Probability", "`True`", "a threshold is a probability above 0, up to 1, not True"),
        ("Probability", "`'high'`", "a threshold is a probability above 0, up to 1, not 'high'"),
        ("Probability", "`2`", "a threshold is a probability above 0, up to 1, not 2"),
        ("Probability", "`0`", "a threshold is a probability above 0, up to 1, not 0"),
    ],
)
def test_a_computed_verdict_or_threshold_that_cannot_work_fails_the_call(
    verdict: str, threshold: str | None, message: str
) -> None:
    source = (
        "```\nfrom typing import Callable\nfrom kedi.decisions import Probability\n```\n"
        f"> judge: j:\n    > question: q\n    > verdict: {verdict}\n"
        + (f"    > threshold: {threshold}\n" if threshold else "")
    )
    with pytest.raises(Exception, match=re.escape(message)):
        _result(source, _model(0.5), "j('x')")


def test_a_judge_call_binds_its_arguments_like_a_procedure() -> None:
    source = (
        "> judge: j(source: str, policy: str = `'GDPR'`):\n"
        "    > question: Is <subject> true to <source> under <policy>?\n"
        "    > verdict: bool\n"
    )
    seen: list[AgentInfo] = []
    _result(source, _model(True, seen=seen), "j('x', 'y')")
    schema = seen[0].output_tools[0].parameters_json_schema["properties"]["verdict"]
    assert schema["description"] == "Is x true to y under GDPR?"
    with pytest.raises(Exception, match="judge 'j': missing a required argument: 'source'"):
        _result(source, _model(True), "j('x')")
    with pytest.raises(Exception, match="Parameter 'source' does not match"):
        _result(source, _model(True), "j('x', 3)")


def test_a_judge_uses_its_own_profile_members(monkeypatch: pytest.MonkeyPatch) -> None:
    source = (
        "> judge: j:\n"
        "    > adapter: pydantic\n"
        "    > model: own\n"
        "    > effort: low\n"
        "    > settings:\n"
        "        temperature: 0\n"
        "    > question: q\n"
        "    > verdict: bool\n"
    )
    own = _model(False, "its own model")
    monkeypatch.setattr(
        PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: own
    )
    result = _result(source, _model(True, "the default model"), "j('x')")
    assert (result.verdict, result.reason) == (False, "its own model")


def test_a_judge_written_under_a_harness_must_name_a_direct_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_agent_adapters import _install_fake_claude_sdk

    _install_fake_claude_sdk(monkeypatch)
    source = "> agent: claude\n> judge: j:\n    > question: q\n    > verdict: bool\n"
    with pytest.raises(Exception, match="judge 'j' sends one direct request, which the 'claude'"):
        _result(source, _model(True), "j('x')")


def test_a_judge_records_its_verdict_and_keeps_its_reason_behind_the_content_gate() -> None:
    source = (
        "> import: decisions:\n  Probability\n"
        "> judge: safe:\n    > question: Is it safe?\n    > verdict: Probability\n"
        "    > threshold: 0.9\n"
    )
    for capture, reason in ((frozenset(), None), (frozenset({"content"}), "mostly")):
        backend = RecordingTelemetryBackend(capture=capture)
        previous = install_backend(backend)
        try:
            _result(source, _model(0.95, "mostly"), "safe('x')")
        finally:
            restore_backend(previous)
        judged = next(span for span in backend.finished_spans if span.operation == "judge")
        assert judged.attributes["kedi.judge.name"] == "safe"
        assert judged.attributes["kedi.judge.verdict"] == "0.95"
        assert judged.attributes["kedi.judge.score"] == pytest.approx(0.95)
        assert judged.attributes["kedi.judge.threshold"] == 0.9
        assert judged.attributes["kedi.judge.passed"] is True
        assert judged.attributes.get("kedi.judge.reason") == reason


def test_a_rubric_span_records_a_level_and_no_outcome() -> None:
    backend = RecordingTelemetryBackend(capture=frozenset())
    previous = install_backend(backend)
    try:
        _result(RUBRIC, _model(1.4), "faithfulness('x', source='y')")
    finally:
        restore_backend(previous)
    judged = next(span for span in backend.finished_spans if span.operation == "judge")
    assert judged.attributes["kedi.judge.verdict"] == "Partly faithful"
    assert judged.attributes["kedi.judge.score"] == pytest.approx(0.7)
    assert not {"kedi.judge.threshold", "kedi.judge.passed"} & set(judged.attributes)


def test_a_judge_is_a_procedure_like_value() -> None:
    runtime = compile_program(
        parse_program(RUBRIC + "> judge: k:\n    > question: q\n    > verdict: bool\n"),
        adapter=PydanticAdapter(_model(True)),
    )
    runtime.run_main()
    faithfulness, k = runtime._globals_env["faithfulness"], runtime._globals_env["k"]
    assert repr(faithfulness) == "<judge faithfulness>"
    assert faithfulness.needs_arguments and not k.needs_arguments
    assert faithfulness.decides_alone and k.decides_alone


# Decision models


class _DecisionClient:
    def __init__(self) -> None:
        self.questions: list[dict[str, Any]] = []

    async def system_one(self, state: Any, questions: Any, *, model: Any = None) -> Any:
        self.questions.append(questions)
        answers: dict[str, Any] = {}
        for key, question in questions.items():
            if isinstance(question, Score):
                answers[key] = ScoreAnswer(
                    score=1.25,
                    confidence=0.5,
                    probabilities={0: 0, 1: 0.75, 2: 0.25},
                    legend=dict(enumerate(question.criteria)),
                )
            else:
                answers[key] = NoulAnswer(noul=0.7)
        return SystemOneResponse(
            model="test", answers=answers, usage=Usage(input_tokens=1, output_tokens=1)
        )

    async def aclose(self) -> None:
        pass


def test_a_decision_model_gets_the_question_and_levels_and_gives_no_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _DecisionClient()
    model = TypeSafeModel(client=client)
    monkeypatch.setattr(
        PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: model
    )
    result = _result(RUBRIC, model, "faithfulness('x', source='y')")
    question = client.questions[0]["verdict"]
    assert question.instructions == "How faithfully does the subject summarize y?"
    assert question.criteria == ["Unfaithful", "Partly faithful", "Fully faithful"]
    assert (result.verdict, result.score, result.reason, result.confidence) == (
        "Partly faithful",
        0.625,
        None,
        0.5,
    )
    assert result.feedback == "Partly faithful, confidence 0.50"
    boolean = _result(
        "> judge: b:\n    > question: Is it safe?\n    > verdict: bool\n", model, "b('x')"
    )
    # Jev's bool passes over decision_boolean_threshold (0.85); the score is its probability.
    assert (boolean.verdict, boolean.score, boolean.confidence) == (False, 0.7, 0.7)
    assert boolean.feedback == "False, confidence 0.70"


def test_a_result_without_reason_or_confidence_feeds_back_its_verdict() -> None:
    assert JudgeResult(judge="j", verdict=0.4, score=0.4).feedback == "0.4"


# Evaluation


def test_an_eval_metric_may_return_a_judge_result() -> None:
    source = (
        RUBRIC
        + "@summarize(text: str) -> str:\n  = <text>\n"
        + "@eval: summarize:\n"
        + "  > data: cases:\n    = `[('Paris is in France.', None)]`\n"
        + "  > metric: faithful(cases):\n"
        + "    = `faithfulness(summarize(cases), source='France')`\n"
    )
    results = run_evals(source, agent=PydanticAdapter(_model(1.4, "mostly")))
    metric = results[0].metrics[0]
    assert (metric.score, metric.feedback) == (pytest.approx(0.7), "mostly")
    assert normalize_metric_result(JudgeResult(judge="j", verdict=True, score=1.0)) == (1.0, "True")


GUARDED = (
    "> import: decisions:\n  Probability\n"
    "> judge: needs(policy: str):\n    > question: q\n    > verdict: bool\n"
    "> judge: loose:\n    > question: q\n    > verdict: Probability\n"
    "> judge: ok(policy: str = `'GDPR'`):\n    > question: q\n    > verdict: bool\n"
    "@p():\n    = x\n"
)


@pytest.mark.parametrize(
    ("guards", "message"),
    [
        (
            "post_tool_use_failure: ok",
            "K-GUARDS-EVENT: a guard holds user_prompt_submit or pre_tool_use or post_tool_use "
            "or output",
        ),
        ("pre_tool_use: p", "K-GUARDS-JUDGE: pre_tool_use guard: 'p' is a procedure, not a judge"),
        ("pre_tool_use: needs", "K-GUARDS-ARGS"),
        ("pre_tool_use: loose", "K-GUARDS-THRESHOLD"),
    ],
)
def test_the_parser_checks_what_a_guard_names(guards: str, message: str) -> None:
    for scope in (
        f"> guards:\n    {guards}\n",
        f"@q():\n    > if: `True`:\n        > guards:\n            {guards}\n    = x\n",
        f"> profile: s:\n    > if: `True`:\n        > guards:\n            {guards}\n",
    ):
        assert message in _parse_error(GUARDED + scope)


def test_a_guard_may_name_a_judge_the_source_does_not_define() -> None:
    # An import or an earlier cell may provide it; the guard checks it when it runs.
    parse_program(GUARDED + "> guards:\n    # the tool calls\n    pre_tool_use: ok\n")
    parse_program("> guards:\n    pre_tool_use: elsewhere\n")


def test_a_capability_cannot_hold_guards_yet() -> None:
    assert "K-CAPABILITY-MEMBER" in _parse_error(
        "> capability: c:\n    > guards:\n        pre_tool_use: j\n"
    )


def test_a_judge_uses_the_model_it_is_written_under(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _model(False, "the model it is written under")
    monkeypatch.setattr(
        PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: written
    )
    source = "> adapter: pydantic\n> model: written\n> judge: j:\n    > question: q\n    > verdict: bool\n"
    result = _result(source, _model(True, "the default model"), "j('x')")
    assert result.reason == "the model it is written under"


def test_a_judge_without_a_rubric_needs_no_kedi_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "kedi_decisions", None)
    monkeypatch.setitem(sys.modules, "kedi_decisions.metadata", None)
    source = "> judge: short:\n    > question: Is it short?\n    > verdict: bool\n"
    assert _result(source, _model(True), "short('x')").passed


def test_a_judge_is_exported_and_imported(tmp_path: Any) -> None:
    (tmp_path / "judges.kedi").write_text(
        "> judge: short:\n    > question: Is it short?\n    > verdict: bool\n> export:\n    short\n"
    )
    for imported in ("> import: judges\n", "> import: judges:\n    short\n"):
        main = tmp_path / "main.kedi"
        main.write_text(imported + "[r: JudgeResult] = `short('x')`\n= <`str(r)`>\n")
        runtime = compile_program(
            parse_program(main.read_text(), source_path=str(main)),
            adapter=PydanticAdapter(_model(True)),
        )
        try:
            assert runtime.run_main() == "short: True (score 1.00, passed)"
        finally:
            asyncio.run(runtime.aclose())


def test_a_session_keeps_a_judge_across_cells_and_a_saved_snapshot(tmp_path: Any) -> None:
    from kedi import InteractiveSession, load_session

    session = InteractiveSession(adapter=PydanticAdapter(_model(True)))
    session.execute("> judge: short:\n    > question: Is it short?\n    > verdict: bool\n")
    session.execute("[first: JudgeResult] = `short('x')`\n")
    session.dump(tmp_path / "session.json")
    restored = load_session(tmp_path / "session.json", adapter=PydanticAdapter(_model(False)))
    restored.execute("[second: JudgeResult] = `short('y')`\n")
    assert restored.value("second").verdict is False
    assert restored.value("first") == JudgeResult(
        judge="short", verdict=True, score=1.0, reason="because"
    )
    assert restored.value("first").passed is True


def test_a_saved_judge_result_that_is_malformed_does_not_load() -> None:
    from kedi._interactive.persistence import SessionValueDecoder

    with pytest.raises(Exception, match="invalid judge result"):
        SessionValueDecoder(kedi_models={}).decode(
            {"$kedi": "judge_result", "fields": {"judge": "j"}}, path="value"
        )


def test_a_restored_session_keeps_a_later_value_of_a_judge_name(tmp_path: Any) -> None:
    from kedi import InteractiveSession, SessionDumpError, load_session

    session = InteractiveSession(adapter=PydanticAdapter(_model(True)))
    session.execute("> judge: short:\n    > question: Is it short?\n    > verdict: bool\n")
    session.execute("[short] = hello\n")
    session.dump(tmp_path / "session.json")
    restored = load_session(tmp_path / "session.json", adapter=PydanticAdapter(_model(True)))
    assert restored.value("short") == "hello"
    # Another name for a judge is not a declaration a snapshot can replay.
    aliased = InteractiveSession(adapter=PydanticAdapter(_model(True)))
    aliased.execute("> judge: short:\n    > question: Is it short?\n    > verdict: bool\n")
    aliased.execute("[alias: Any] = `short`\n")
    with pytest.raises(
        SessionDumpError, match="environment\\['alias'\\]: unsupported kedi.judges.Judge"
    ):
        aliased.dump(tmp_path / "aliased.json")
