"""kedi.lang.ast_walk: the nodes nested in an AST node, from one table (#174)."""

from __future__ import annotations

from dataclasses import dataclass

from kedi.lang import parse_program
from kedi.lang.ast import (
    EvalDataset,
    EvalMetric,
    EvalSuite,
    IfStmt,
    InputSegment,
    ProcedureDef,
    TemplateLine,
    TextSegment,
)
from kedi.lang.ast_walk import iter_child_nodes


def test_a_procedure_yields_its_body_in_source_order() -> None:
    prog = parse_program("@ask(x: str) -> str:\n  >> Tell me about <x> [a].\n  = <a>\n")
    [proc] = prog.procedures
    assert isinstance(proc, ProcedureDef)
    assert list(iter_child_nodes(proc)) == proc.body
    [block, ret] = proc.body
    [line] = iter_child_nodes(block)
    assert [type(seg) for seg in iter_child_nodes(line)][:2] == [TextSegment, InputSegment]
    assert list(iter_child_nodes(ret)) == ret.segments


def test_a_branch_yields_condition_then_both_bodies_and_skips_what_is_absent() -> None:
    then, other = TemplateLine(), TemplateLine()
    branch = IfStmt(condition_code="x", body=[then], else_body=[other])
    assert list(iter_child_nodes(branch)) == [then, other]
    assert list(iter_child_nodes(IfStmt(condition_code="x", body=[then]))) == [then]


def test_an_eval_yields_its_datasets_and_metrics() -> None:
    train, held_out = EvalDataset("rows", "[]"), EvalDataset("rows", "[1]")
    metric = EvalMetric("exact", "True", dataset_name="rows")
    suite = EvalSuite(
        "ask", datasets={"rows": train}, test_datasets={"rows": held_out}, metrics=[metric]
    )
    assert list(iter_child_nodes(suite)) == [train, held_out, metric]


def test_a_leaf_has_no_children_and_a_subclass_has_its_base_children() -> None:
    assert list(iter_child_nodes(TextSegment(text="plain"))) == []

    @dataclass
    class AnnotatedLine(TemplateLine):
        note: str = ""

    segment = TextSegment(text="hi")
    assert list(iter_child_nodes(AnnotatedLine(segments=[segment]))) == [segment]


def test_a_profile_yields_its_conditional_branches_then_its_members() -> None:
    from kedi.lang.ast import ProfileConditionalEntry, ProfileDefStmt, ProfileModelEntry

    when, otherwise = ProfileDefStmt(name="when"), ProfileDefStmt(name="otherwise")
    model = ProfileModelEntry(plain_value="openai/gpt-6-luna")
    profile = ProfileDefStmt(
        name="helper",
        conditional_members=[ProfileConditionalEntry("flag", when, otherwise)],
        model_members=[model],
    )
    assert list(iter_child_nodes(profile)) == [when, otherwise, model]


def test_a_task_group_yields_each_arm_wait_then_body() -> None:
    from kedi.lang.ast import AwaitStmt, TaskGroupArm, TaskGroupStmt

    wait, line = AwaitStmt(handle="job"), TemplateLine()
    group = TaskGroupStmt(arms=[TaskGroupArm(wait=wait, body=[line]), TaskGroupArm(wait=wait)])
    assert list(iter_child_nodes(group)) == [wait, line, wait]


def test_a_nested_procedure_and_a_call_yield_what_they_hold() -> None:
    from kedi.lang.ast import CallSegment, ProcDefStmt
    from kedi.lang.call_arg_access import iter_call_arg_nested

    prog = parse_program(
        "@inner(x: str) -> str:\n  = <x>\n"
        "@outer() -> str:\n  @local(x: str) -> str:\n    = <x>\n  = <inner(<local()>)>\n"
    )
    outer = prog.procedures[-1]
    nested, ret = outer.body
    assert isinstance(nested, ProcDefStmt)
    assert list(iter_child_nodes(nested)) == [nested.proc]
    [call] = [segment for segment in ret.segments if isinstance(segment, CallSegment)]
    expected = [inner for arg in call.args for inner in iter_call_arg_nested(arg)]
    assert expected and list(iter_child_nodes(call)) == expected
