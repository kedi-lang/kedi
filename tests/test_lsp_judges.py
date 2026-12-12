"""Editor support for judges and guards (#239)."""

from __future__ import annotations

from kedi.lsp.features.completion import _DIRECTIVE_COMPLETIONS
from kedi.lsp.python_virtual.document import compute_python_virtual_document
from tests.lsp_helpers import diagnostics_for, document_symbols_for, hover_text_at

SOURCE = """> import: decisions:
  Probability
  Rubric
> judge: faithfulness(source: str):
    > model: typesafe/jev-latest
    > question: How faithfully does the subject summarize <source>?
    > verdict: `Rubric(["Unfaithful", "Fully faithful"])`
> judge: safe:
    > question: Is it safe?
    > verdict: Probability
    > threshold: `0.9`
> judge: plain:
    > question: Is it safe?
    > verdict: bool
> profile: support:
    > agent: pydantic
    > guards:
        user_prompt_submit: plain
[check: JudgeResult] = `faithfulness("x", source="y")`
"""
JUDGE = "> judge: plain:\n    > question: q\n    > verdict: bool\n"


def _codes(source: str) -> list[tuple[str | int | None, str]]:
    return [(item.code, item.message) for item in diagnostics_for(source, "/tmp/judges.kedi")]


def test_hover_describes_a_judge_and_its_guards() -> None:
    text = hover_text_at(SOURCE, "/tmp/judges.kedi", "judge: faithfulness", offset=2)
    assert text.startswith("**Judge** `faithfulness(source: str)`")
    assert 'Its verdict is `` `Rubric(["Unfaithful", "Fully faithful"])` ``.' in text
    safe = hover_text_at(SOURCE, "/tmp/judges.kedi", "judge: safe", offset=2)
    assert "Its verdict is `Probability`; it passes at `` `0.9` ``." in safe
    plain = hover_text_at(SOURCE, "/tmp/judges.kedi", "judge: plain", offset=2)
    assert "Its verdict is `bool`." in plain
    likely = hover_text_at(
        "> judge: likely:\n    > question: q\n    > verdict: Probability\n    > threshold: 0.8\n",
        "/tmp/judges.kedi",
        "judge: likely",
        offset=2,
    )
    assert "Its verdict is `Probability`; it passes at `0.8`." in likely
    model = hover_text_at(SOURCE, "/tmp/judges.kedi", "typesafe/jev", offset=2)
    assert model.startswith("`> model:` `typesafe/jev-latest`")
    guards = hover_text_at(SOURCE, "/tmp/judges.kedi", "user_prompt_submit: plain", offset=2)
    assert guards.startswith("`> guards:` `user_prompt_submit: plain`")
    top = hover_text_at(
        JUDGE + "> agent: pydantic\n> guards:\n    pre_tool_use: plain\n",
        "/tmp/judges.kedi",
        "pre_tool_use",
    )
    assert top.startswith("`> guards:` `pre_tool_use: plain`")


def test_judges_are_document_symbols() -> None:
    names = [symbol.name for symbol in document_symbols_for(SOURCE, "/tmp/judges.kedi")]
    assert names[-3:] == ["> judge: faithfulness(source)", "> judge: safe", "> judge: plain"]


def test_guards_need_agent_mode_and_an_adapter_that_has_the_event() -> None:
    assert _codes(SOURCE) == []
    direct = _codes(
        JUDGE + "> adapter: pydantic\n> guards:\n    user_prompt_submit: plain\n>> hi [x]\n"
    )
    assert [code for code, _ in direct] == ["K-AGENT-ONLY"]
    acp = _codes(JUDGE + "> agent: acp\n> guards:\n    pre_tool_use: plain\n")
    assert ("K-ADAPTER-GUARDS", "Adapter 'acp' cannot hold guards on: pre_tool_use.") in acp
    selected_later = _codes(JUDGE + "> guards:\n    pre_tool_use: plain\n> agent: acp\n")
    assert "K-ADAPTER-GUARDS" in [code for code, _ in selected_later]
    profile = _codes(
        JUDGE
        + "> profile: p:\n    > agent: acp\n    > guards:\n        pre_tool_use: plain\n"
        + "> use: p\n"
    )
    assert "K-ADAPTER-GUARDS" in [code for code, _ in profile]
    used_under = _codes(
        JUDGE
        + "> profile: p:\n    > guards:\n        pre_tool_use: plain\n"
        + "> agent: acp\n> use: p\n"
    )
    assert "K-ADAPTER-GUARDS" in [code for code, _ in used_under]
    harness = _codes(JUDGE + "> agent: claude\n> guards:\n    pre_tool_use: plain\n")
    assert harness == []
    # An output guard holds no hook event: every agent adapter produces an output.
    assert _codes(JUDGE + "> agent: acp\n> guards:\n    output: plain\n") == []


def test_completion_offers_the_judge_directives() -> None:
    for name in ("judge", "guards", "question", "verdict", "threshold"):
        assert name in _DIRECTIVE_COMPLETIONS


def test_embedded_python_sees_a_judge_as_a_function_returning_its_result() -> None:
    text = compute_python_virtual_document(SOURCE, "/tmp/judges.kedi")["text"]
    assert "from kedi.judges import JudgeResult as __kedi_JudgeResult" in text
    assert (
        "def faithfulness(subject: Any, /, source: str) -> __kedi_JudgeResult: "
        "return cast(__kedi_JudgeResult, _kedi_placeholder())"
    ) in text
    assert "def safe(subject: Any, /) -> __kedi_JudgeResult:" in text
