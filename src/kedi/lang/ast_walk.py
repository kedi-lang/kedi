"""The nodes nested in a Kedi AST node, in one table (#174).

Editor features that look for what is under a position walk the tree with
:func:`iter_child_nodes`, so a new node type is a one-line change here rather than one in
each feature. The table lists each class's children explicitly, so a walk reads no fields
it does not need.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from kedi.lang.ast import (
    AgentConnectionField,
    AgentDirectiveStmt,
    ArtifactsDirectiveStmt,
    AssignmentStmt,
    CallSegment,
    CodeModeDirectiveStmt,
    ConditionalLoopStmt,
    EvalSuite,
    HistoryDirectiveStmt,
    HooksDirectiveStmt,
    IfStmt,
    JudgeDefStmt,
    LoopStmt,
    McpDirectiveStmt,
    OptimizeSpan,
    ProcDefStmt,
    ProcedureDef,
    ProfileAgentEntry,
    ProfileArtifactsEntry,
    ProfileCodeModeEntry,
    ProfileDefStmt,
    ProfileHistoryEntry,
    ProfileHooksEntry,
    ProfileMcpEntry,
    ProfileSettingsEntry,
    ProfileSkillsEntry,
    ProfileSystemEntry,
    ReturnStmt,
    SettingsDirectiveStmt,
    ShowStmt,
    SkillsDirectiveStmt,
    SystemDirectiveStmt,
    TaskGroupStmt,
    TemplateBlock,
    TemplateLine,
    TestSuite,
    TypeDef,
    VariableInitStmt,
)
from kedi.lang.call_arg_access import iter_call_arg_nested

Children = Callable[[Any], Iterable[Any]]


def _members(*names: str) -> Children:
    """The nodes held by ``names``: a node, a list of nodes or a mapping to nodes."""

    def children(node: Any) -> Iterator[Any]:
        for name in names:
            value = getattr(node, name)
            if value is None:
                continue
            if isinstance(value, dict):
                yield from value.values()
            elif isinstance(value, (list, tuple)):
                yield from value
            else:
                yield value

    return children


_PROFILE_MEMBERS = _members(
    "defer_members",
    "agent_members",
    "adapter_members",
    "model_members",
    "fallback_members",
    "effort_members",
    "approval_members",
    "hooks_members",
    "guards_members",
    "history_members",
    "skills_members",
    "codemode_members",
    "requires_members",
    "system_members",
    "mcp_members",
    "settings_members",
    "artifacts_members",
    "output_members",
    "subagent_members",
    "max_agents_members",
    "retries_members",
    "workflow_members",
)


def _profile_children(node: ProfileDefStmt) -> Iterator[Any]:
    # A conditional member is no node of its own: its branches are.
    for conditional in node.conditional_members:
        yield conditional.consequence
        yield conditional.alternative
    yield from _PROFILE_MEMBERS(node)


def _task_group_children(node: TaskGroupStmt) -> Iterator[Any]:
    for arm in node.arms:
        yield arm.wait
        yield from arm.body or ()


def _call_children(node: CallSegment) -> Iterator[Any]:
    for arg in node.args:
        yield from iter_call_arg_nested(arg)


_FIELDS = _members("fields")
_TEMPLATE_LINES = _members("template_lines")
_SEGMENTS = _members("segments")

_CHILDREN: dict[type, Children] = {
    ProcedureDef: _members("tool", "body", "auto_spec", "optimize_spans"),
    ProfileDefStmt: _profile_children,
    JudgeDefStmt: _members("directives"),
    AgentDirectiveStmt: _members("connection_fields"),
    ProfileAgentEntry: _members("connection_fields"),
    AgentConnectionField: _FIELDS,
    HistoryDirectiveStmt: _FIELDS,
    HooksDirectiveStmt: _FIELDS,
    SkillsDirectiveStmt: _FIELDS,
    CodeModeDirectiveStmt: _FIELDS,
    McpDirectiveStmt: _FIELDS,
    SettingsDirectiveStmt: _FIELDS,
    ArtifactsDirectiveStmt: _FIELDS,
    ProfileMcpEntry: _FIELDS,
    ProfileSettingsEntry: _FIELDS,
    ProfileHistoryEntry: _FIELDS,
    ProfileHooksEntry: _FIELDS,
    ProfileSkillsEntry: _FIELDS,
    ProfileCodeModeEntry: _FIELDS,
    ProfileArtifactsEntry: _FIELDS,
    TypeDef: _FIELDS,
    SystemDirectiveStmt: _TEMPLATE_LINES,
    ProfileSystemEntry: _TEMPLATE_LINES,
    OptimizeSpan: _TEMPLATE_LINES,
    ProcDefStmt: _members("proc"),
    TaskGroupStmt: _task_group_children,
    IfStmt: _members("condition_segments", "body", "else_body"),
    LoopStmt: _members("body", "map_body"),
    ConditionalLoopStmt: _members("condition_segments", "body"),
    TemplateBlock: _members("lines"),
    TemplateLine: _SEGMENTS,
    ReturnStmt: _SEGMENTS,
    ShowStmt: _SEGMENTS,
    VariableInitStmt: _members("expr"),
    AssignmentStmt: _members("expr"),
    TestSuite: _members("cases"),
    EvalSuite: _members("datasets", "test_datasets", "metrics"),
    CallSegment: _call_children,
}


def iter_child_nodes(node: Any) -> Iterator[Any]:
    """The nodes nested in ``node``, in source order; a leaf has none.

    A subclass without an entry of its own has its nearest listed base's children.
    """

    for cls in type(node).__mro__:
        children = _CHILDREN.get(cls)
        if children is not None:
            yield from children(node)
            return
