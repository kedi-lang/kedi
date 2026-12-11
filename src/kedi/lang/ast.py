"""Kedi AST dataclasses.

Provides typed dataclass nodes for parsed Kedi programs:

  - ``Span`` — byte and line/col extents of every source construct,
    populated by the CST→AST walker from tree-sitter node positions.
  - ``TypeExpr`` and friends (``TypeRef``, ``TypeApply``, ``TypeUnion``,
    ``TypePython``) — a structured representation of Kedi type
    annotations parsed by the grammar and dispatched on by the compiler.
  - A ``loc`` field on every node that records its ``Span``.
  - ``ProgramWithValidation`` is what ``parse_program`` returns
    whenever ``@test:`` or ``@eval:`` blocks are present.

Backward compatibility: the legacy string fields (``type_annotation``,
``param_type_annotations``, ``return_type_annotation``) are retained on
the relevant classes. The CST→AST walker fills both the legacy string
field and the ``type_expr`` field for every annotation it observes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Iterator, List, Literal, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from .parser.diagnostics import KediDiagnostic

# =====================================================================
# Source-range tracking
# =====================================================================


@dataclass
class Span:
    """Byte and line/col extent of an AST node in its source file.

    Line and column are 1-based for consumer ergonomics (LSP, error
    messages). Byte offsets are 0-based (Python slicing).
    """

    start_byte: int
    end_byte: int
    start_line: int
    start_col: int
    end_line: int
    end_col: int
    source_path: Optional[str] = None
    source_id: Optional[str] = None


# =====================================================================
# Structured type expressions
# =====================================================================


@dataclass
class TypeExpr:
    """Base for structured type expressions."""

    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class TypeRef(TypeExpr):
    """A bare type name, e.g. ``int``, ``str``, ``Person``."""

    name: str = ""


@dataclass
class TypeApply(TypeExpr):
    """A generic type application, e.g. ``list[int]``, ``dict[str, int]``."""

    name: str = ""
    args: List[TypeExpr] = field(default_factory=list)


@dataclass
class TypeUnion(TypeExpr):
    """A type union via ``|``, e.g. ``int | str`` (left-associative)."""

    left: Optional[TypeExpr] = None
    right: Optional[TypeExpr] = None


@dataclass
class TypePython(TypeExpr):
    """A backtick-wrapped Python type expression (escape hatch).

    Carries arbitrary Python source that the compiler evaluates at
    runtime in the type environment. This is the ONLY remaining
    ``eval`` path in the type system; structured ``TypeRef`` /
    ``TypeApply`` / ``TypeUnion`` cover the common cases statically.
    """

    code: str = ""


@dataclass
class TypeLiteral(TypeExpr):
    """A literal value inside a type expression, e.g. Annotated[str, "description"]."""

    value: Any = None
    source: str = ""


# =====================================================================
# Segments used inside template / return expressions
# =====================================================================


@dataclass
class Segment:
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class TextSegment(Segment):
    text: str = ""
    # Positions (within the unescaped text) of characters that were
    # produced by `\t`, `\n`, `\s` escapes. The runtime preserves these
    # as whitespace when rendering the template.
    escaped_whitespace: set[int] = field(default_factory=set)


@dataclass
class InputSegment(Segment):
    name: str = ""


@dataclass
class CallArg:
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class LiteralArg(CallArg):
    value: str = ""
    native_backtick: Optional[str] = field(default=None, repr=False, compare=False)
    render_segments: List["Segment"] = field(default_factory=list, repr=False, compare=False)
    call_segment: Optional["CallSegment"] = field(default=None, repr=False, compare=False)
    python_segment: Optional["PythonExprSegment"] = field(default=None, repr=False, compare=False)


@dataclass
class VarArg(CallArg):
    name: str = ""


@dataclass
class CallSegment(Segment):
    name: str = ""
    args: List[CallArg] = field(default_factory=list)


@dataclass
class OutputSegment(Segment):
    name: str = ""
    # Legacy string form (kept for code that reads the raw annotation
    # text — codegen, optimization, the in-progress KediType migration).
    type_annotation: Optional[str] = None
    # Structured form populated by the CST→AST walker.
    type_expr: Optional[TypeExpr] = None
    # `[weather @get_weather]`: the capture holds the result of the tool the model calls,
    # one of these procedures (#172). Empty for an ordinary capture.
    tools: List[str] = field(default_factory=list)


@dataclass
class InputReference(InputSegment):
    """``<<name>>``: pass a binding to the model by reference.

    The prompt text gets the value's ID and the value is attached to the model context under
    that ID. It is an ``InputSegment``, so name lookups, renames and hovers see it; ``loc``
    starts at the second ``<`` so the name sits one byte in, as in ``<name>``.
    """


@dataclass
class CallReference(CallSegment):
    """``<<proc(...)>>``: pass a procedure call's result by reference (see ``InputReference``)."""


REFERENCE_SEGMENTS = (InputReference, CallReference)


def reference_span(segment: InputReference | CallReference) -> Optional[Span]:
    """The whole ``<<...>>`` span of a reference."""

    loc = segment.loc
    if loc is None:
        return None
    return replace(loc, start_byte=loc.start_byte - 1, start_col=loc.start_col - 1)


@dataclass
class PythonExprSegment(Segment):
    code: str = ""


@dataclass
class PythonExprNativeSegment(Segment):
    code: str = ""


Expr = List[Segment]


# =====================================================================
# Statements
# =====================================================================


@dataclass
class Stmt:
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class TemplateLine(Stmt):
    segments: Expr = field(default_factory=list)
    # Set by the GEPA optimizer when this line is the target of an
    # `> optimize:` span; either an extra prompt prefix or a dict of
    # deterministic output overrides.
    optimized_prompt_prefix: Optional[str] = None
    optimized_output_override: Optional[dict[str, Any]] = None


@dataclass
class TemplateBlock(Stmt):
    """Multiline template run opened by ``>>``.

    Rows are newline-joined and executed as a single LLM prompt. Outputs become
    available only after that prompt completes, so a block cannot read its own
    ``[name]`` fields with ``<name>`` continuation substitutions.
    """

    lines: List[TemplateLine] = field(default_factory=list)


@dataclass
class RawInvokeStmt(Stmt):
    """Raw model invoke captured by ``[name] << prompt``."""

    name: str = ""
    segments: Expr = field(default_factory=list)
    type_annotation: Optional[str] = None
    type_expr: Optional[TypeExpr] = None
    # `[weather @get_weather] << ...`: the whole answer is a call of one of these tools.
    tools: List[str] = field(default_factory=list)


@dataclass
class ShowStmt(Stmt):
    """Display an expression without changing the invocation result."""

    segments: Expr = field(default_factory=list)


@dataclass
class TaskStmt(Stmt):
    binder: str = ""
    binder_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    subagent: str = ""
    subagent_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    template: TemplateBlock = field(default_factory=TemplateBlock)


@dataclass
class AwaitStmt(Stmt):
    handle: str = ""
    handle_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    binder: Optional[str] = None
    binder_loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class SendStmt(Stmt):
    handle: str = ""
    handle_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    template: TemplateBlock = field(default_factory=TemplateBlock)
    interrupt: bool = False


@dataclass
class SessionStmt(Stmt):
    """``> session [binder]: profile:`` with its opening input (#248)."""

    binder: str = ""
    binder_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    profile: str = ""
    profile_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    template: TemplateBlock = field(default_factory=TemplateBlock)


@dataclass
class CloseStmt(Stmt):
    """``> close [binder]: handle``: end a session and bind its result (#248)."""

    handle: str = ""
    handle_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    binder: Optional[str] = None
    binder_loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class TaskGroupArm(Stmt):
    wait: AwaitStmt = field(default_factory=AwaitStmt)
    body: Optional[List[Stmt]] = None
    process_loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class TaskGroupStmt(Stmt):
    arms: List[TaskGroupArm] = field(default_factory=list)


@dataclass
class ReturnStmt(Stmt):
    segments: Expr = field(default_factory=list)


@dataclass
class PythonBlock(Stmt):
    code: str = ""


@dataclass
class BacktickLineStmt(Stmt):
    code: str = ""


@dataclass
class VariableInitBlockStmt(Stmt):
    name: str = ""
    code: str = ""
    type_annotation: Optional[str] = None
    type_expr: Optional[TypeExpr] = None


@dataclass
class ReturnBlockStmt(Stmt):
    code: str = ""


@dataclass
class VariableInitStmt(Stmt):
    name: str = ""
    expr: Expr = field(default_factory=list)
    type_annotation: Optional[str] = None
    type_expr: Optional[TypeExpr] = None


@dataclass
class AssignmentBlockStmt(Stmt):
    name: str = ""
    code: str = ""


@dataclass
class AssignmentStmt(Stmt):
    name: str = ""
    expr: Expr = field(default_factory=list)


@dataclass
class IfStmt(Stmt):
    condition_code: str = ""
    body: List[Stmt] = field(default_factory=list)
    else_body: Optional[List[Stmt]] = None
    condition_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    condition_segments: Optional[Expr] = None


@dataclass
class LoopStmt(Stmt):
    binder: str = ""
    iterable_code: str = ""
    body: List[Stmt] = field(default_factory=list)
    map_body: Optional[List[Stmt]] = None
    binder_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    iterable_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    map_loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ConditionalLoopStmt(Stmt):
    condition_code: str = ""
    condition_segments: Optional[Expr] = None
    body: List[Stmt] = field(default_factory=list)
    condition_loc: Optional[Span] = field(default=None, repr=False, compare=False)


GroupKind = Literal["evolve", "optimize"]
FormProducer = Literal["source", "supplied", "optimizer", "codegen", "runtime"]


@dataclass(frozen=True)
class ActiveForm:
    """A group's body as it runs: its statements, canonical text, and provenance.

    ``parent`` is the fingerprint of the form this one derives from; ``note`` is its
    producer's reason for it. Neither is part of the form's identity.
    """

    body: List[Stmt]
    canonical: str
    producer: FormProducer
    parent: Optional[str] = None
    note: Optional[str] = None


@dataclass
class GroupStmt(Stmt):
    """A named, scope-transparent region: ``> evolve: name:`` or an ``> optimize:`` span.

    Names bound in the body stay visible after it. ``body`` and ``canonical`` are the
    source form; ``form`` is a validated form that runs in its place, replaced as one
    value so that an execution sees one form from start to end.
    """

    kind: GroupKind = "evolve"
    name: str = ""
    body: List[Stmt] = field(default_factory=list)
    canonical: str = field(default="", repr=False, compare=False)
    name_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    form: Optional[ActiveForm] = field(default=None, repr=False, compare=False)


@dataclass
class ModelDirectiveStmt(Stmt):
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None


@dataclass
class FallbackDirectiveStmt(Stmt):
    values: List["ProfileModelEntry"] = field(default_factory=list)


@dataclass
class AgentConnectionField:
    name: str
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    fields: List["AgentConnectionField"] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class AgentDirectiveStmt(Stmt):
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    command_plain_value: Optional[str] = None
    command_backtick_code: Optional[str] = None
    connection_fields: List[AgentConnectionField] = field(default_factory=list)


@dataclass
class AdapterDirectiveStmt(Stmt):
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None


@dataclass
class EffortDirectiveStmt(Stmt):
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None


@dataclass
class RetriesDirectiveStmt(Stmt):
    """``> retries: n``: how many times an invalid answer is sent back with its error (#172)."""

    value: int = 0


@dataclass
class ApprovalDirectiveStmt(Stmt):
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None


@dataclass
class HooksDirectiveStmt(Stmt):
    enabled: bool | None = None
    fields: List["SettingsField"] = field(default_factory=list)


@dataclass
class HistoryDirectiveStmt(Stmt):
    enabled: bool = False
    fields: List["SettingsField"] = field(default_factory=list)


@dataclass
class SkillsDirectiveStmt(Stmt):
    enabled: bool = False
    fields: List["SettingsField"] = field(default_factory=list)


@dataclass
class CodeModeDirectiveStmt(Stmt):
    enabled: bool = True
    fields: List["SettingsField"] = field(default_factory=list)


@dataclass
class RequiresDirectiveStmt(Stmt):
    requirements: List[str] = field(default_factory=list)
    requirement_locs: dict[str, Span] = field(default_factory=dict, repr=False, compare=False)


@dataclass
class BudgetDirectiveStmt(Stmt):
    request_limit: int | None = None
    tool_attempt_limit: int | None = None


@dataclass
class SystemDirectiveStmt(Stmt):
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    template_lines: List[TemplateLine] = field(default_factory=list)


@dataclass
class McpField:
    name: str = ""
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class McpDirectiveStmt(Stmt):
    fields: List[McpField] = field(default_factory=list)


@dataclass
class SettingsField:
    name: str = ""
    plain_value: Optional[str] = None
    plain_values: Optional[List[str]] = None
    backtick_code: Optional[str] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class SettingsDirectiveStmt(Stmt):
    fields: List[SettingsField] = field(default_factory=list)


@dataclass
class ArtifactsField:
    name: str = ""
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ArtifactsDirectiveStmt(Stmt):
    fields: List[ArtifactsField] = field(default_factory=list)


@dataclass
class GuardField:
    """``event: judge`` in ``> guards:``: the judge rates that event's subject (#239)."""

    event: str = ""
    judge: str = ""
    loc: Optional[Span] = field(default=None, repr=False, compare=False)
    judge_loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class GuardsDirectiveStmt(Stmt):
    fields: List[GuardField] = field(default_factory=list)


@dataclass
class JudgeLevel:
    """One rubric level of a ``> verdict: Rubric:`` block, ``Name: description``."""

    name: str = ""
    description: Optional[TemplateLine] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class JudgeDefStmt(Stmt):
    """``> judge: name(params):``: one typed request that rates a subject (#239)."""

    name: str = ""
    params: List[str] = field(default_factory=list)
    param_type_annotations: dict[str, Optional[str]] = field(default_factory=dict)
    param_type_exprs: dict[str, Optional[TypeExpr]] = field(default_factory=dict)
    param_defaults: dict[str, str] = field(default_factory=dict)
    # The judge's own `> adapter:`, `> model:`, `> effort:` and `> settings:`, in source order.
    directives: List[Stmt] = field(default_factory=list)
    question: List[TemplateLine] = field(default_factory=list)
    verdict_type_expr: Optional[TypeExpr] = None
    verdict_type_annotation: Optional[str] = None
    # A rubric block: the scale's name (`Rubric`) and its levels, worst first.
    verdict_scale: Optional[str] = None
    levels: List[JudgeLevel] = field(default_factory=list)
    threshold_plain: Optional[str] = None
    threshold_code: Optional[str] = None
    name_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    question_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    verdict_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    verdict_scale_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    threshold_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    # The profile where the judge is written, as a procedure keeps its own.
    captured_agent_profile: Any = field(default=None, repr=False, compare=False)


@dataclass
class UseDirectiveStmt(Stmt):
    target: str = ""
    tool_names: List[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.target

    @name.setter
    def name(self, value: str) -> None:
        self.target = value


UseProfileStmt = UseDirectiveStmt


@dataclass
class ProfileDefStmt(Stmt):
    name: str = ""
    kind: Literal["profile", "capability"] = "profile"
    conditional_members: List["ProfileConditionalEntry"] = field(default_factory=list)
    defer_members: List["ProfileDeferEntry"] = field(default_factory=list)
    agent_members: List["ProfileAgentEntry"] = field(default_factory=list)
    adapter_members: List["ProfileAdapterEntry"] = field(default_factory=list)
    model_members: List["ProfileModelEntry"] = field(default_factory=list)
    fallback_members: List["ProfileFallbackEntry"] = field(default_factory=list)
    effort_members: List["ProfileEffortEntry"] = field(default_factory=list)
    approval_members: List["ProfileApprovalEntry"] = field(default_factory=list)
    hooks_members: List["ProfileHooksEntry"] = field(default_factory=list)
    guards_members: List["ProfileGuardsEntry"] = field(default_factory=list)
    history_members: List["ProfileHistoryEntry"] = field(default_factory=list)
    skills_members: List["ProfileSkillsEntry"] = field(default_factory=list)
    codemode_members: List["ProfileCodeModeEntry"] = field(default_factory=list)
    requires_members: List["ProfileRequiresEntry"] = field(default_factory=list)
    budget_members: List["ProfileBudgetEntry"] = field(default_factory=list)
    system_members: List["ProfileSystemEntry"] = field(default_factory=list)
    mcp_members: List["ProfileMcpEntry"] = field(default_factory=list)
    settings_members: List["ProfileSettingsEntry"] = field(default_factory=list)
    artifacts_members: List["ProfileArtifactsEntry"] = field(default_factory=list)
    output_members: List["ProfileOutputEntry"] = field(default_factory=list)
    subagent_members: List["ProfileSubagentEntry"] = field(default_factory=list)
    max_agents_members: List["ProfileMaxAgentsEntry"] = field(default_factory=list)
    retries_members: List["ProfileRetriesEntry"] = field(default_factory=list)
    workflow_members: List["ProfileWorkflowEntry"] = field(default_factory=list)
    use_targets: List[str] = field(default_factory=list)
    tool_names: List[str] = field(default_factory=list)
    use_members: List[UseDirectiveStmt] = field(default_factory=list)
    docstring: Optional[str] = None
    docstring_loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileConditionalEntry:
    backtick_code: str
    consequence: ProfileDefStmt
    alternative: Optional[ProfileDefStmt] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)
    condition_loc: Optional[Span] = field(default=None, repr=False, compare=False)


def iter_profile_bodies(profile: ProfileDefStmt) -> Iterator[ProfileDefStmt]:
    """Visit declarations in both branches without evaluating their conditions."""
    yield profile
    for conditional in profile.conditional_members:
        yield from iter_profile_bodies(conditional.consequence)
        if conditional.alternative is not None:
            yield from iter_profile_bodies(conditional.alternative)


@dataclass
class ProfileDeferEntry:
    enabled: bool = False
    backtick_code: Optional[str] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileModelEntry:
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileFallbackEntry:
    values: List[ProfileModelEntry] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileAgentEntry:
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    command_plain_value: Optional[str] = None
    command_backtick_code: Optional[str] = None
    connection_fields: List[AgentConnectionField] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileAdapterEntry:
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileEffortEntry:
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileApprovalEntry:
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileHooksEntry:
    enabled: bool | None = None
    fields: List[SettingsField] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileGuardsEntry:
    fields: List[GuardField] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileHistoryEntry:
    enabled: bool
    fields: List[SettingsField] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileSkillsEntry:
    enabled: bool
    fields: List[SettingsField] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileCodeModeEntry:
    enabled: bool
    fields: List[SettingsField] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileRequiresEntry:
    requirements: List[str] = field(default_factory=list)
    requirement_locs: dict[str, Span] = field(default_factory=dict, repr=False, compare=False)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileBudgetEntry:
    request_limit: int | None = None
    tool_attempt_limit: int | None = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileSystemEntry:
    plain_value: Optional[str] = None
    backtick_code: Optional[str] = None
    template_lines: List[TemplateLine] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileMcpEntry:
    fields: List[McpField] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileSettingsEntry:
    fields: List[SettingsField] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileArtifactsEntry:
    fields: List[ArtifactsField] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileOutputEntry:
    type_annotation: str
    type_expr: TypeExpr
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileSubagentEntry:
    name: str
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileMaxAgentsEntry:
    value: int
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProfileRetriesEntry:
    value: int
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


WorkflowMode = Literal["delegate", "dynamic", "blocking"]


@dataclass
class ProfileWorkflowEntry:
    mode: WorkflowMode
    tools: Optional[Tuple[str, ...]] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class TypeField:
    name: str
    type_annotation: Optional[str] = None
    type_expr: Optional[TypeExpr] = None
    default_expr: Optional[str] = None
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class TypeDef:
    name: str
    fields: List[TypeField]
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class OptimizeSpan:
    name: str
    template_lines: List[TemplateLine] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class AutoSpec:
    prompt: str  # Content after `> auto:`
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ToolDeclaration:
    """Definition-site metadata used when a procedure is exposed as a tool."""

    name: Optional[str] = None
    description: Optional[str] = None
    risk: Literal["read_only", "mutating", "sensitive"] = "mutating"
    retries: int = 0
    retry_on: tuple[str, ...] | None = None
    field_locs: dict[str, Span] = field(default_factory=dict, repr=False, compare=False)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProcedureDef:
    name: str
    params: List[str]
    body: List[Stmt] = field(default_factory=list)
    docstring: Optional[str] = None
    docstring_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    return_type_annotation: Optional[str] = None
    return_type_expr: Optional[TypeExpr] = None
    # Maps parameter name to legacy string annotation. Kept for
    # backward-compat; ``param_type_exprs`` is the new structured form.
    param_type_annotations: Optional[dict[str, Optional[str]]] = None
    param_type_exprs: Optional[dict[str, Optional[TypeExpr]]] = None
    param_defaults: Optional[dict[str, str]] = None
    lexical_env: Optional[dict[str, Any]] = field(default=None, repr=False, compare=False)
    # Legacy AI-prompt-only spec (superseded by `auto_spec`).
    ai_prompt: Optional[str] = None
    auto_spec: Optional[AutoSpec] = None
    # Canonical body text when this procedure implements an earlier `> auto:` spec.
    auto_form: Optional[str] = field(default=None, repr=False, compare=False)
    tool: Optional[ToolDeclaration] = None
    optimize_spans: List[OptimizeSpan] = field(default_factory=list)
    captured_agent_profile: Any = field(default=None, repr=False, compare=False)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProcDefStmt(Stmt):
    proc: Optional[ProcedureDef] = None


@dataclass
class TypeDefStmt(Stmt):
    typedef: Optional[TypeDef] = None


@dataclass
class ModuleImport:
    module: str
    names: List[str] = field(default_factory=list)
    name_locs: dict[str, Span] = field(default_factory=dict, repr=False, compare=False)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ModuleExport:
    names: List[str] = field(default_factory=list)
    export_all: bool = False
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class PackageAdapterDecl:
    """One ``adapters:`` entry of a package manifest: a shortname importers may select."""

    name: str
    kind: Optional[str] = None
    class_path: Optional[str] = None
    command: Optional[str] = None
    environment: Optional[str] = None
    """``uv``: the command runs in an environment of the package's own (a uv project in its source)."""
    environment_project: Optional[str] = None
    """The uv project the environment comes from instead: ``https://….tar.gz sha256:…``."""
    field_locs: dict[str, Span] = field(default_factory=dict, repr=False, compare=False)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class PackageModelDecl:
    """One ``models:`` entry of a package manifest: a model prefix importers may select.

    ``classes`` maps each framework adapter (``pydantic``, ``langchain``) to the model class
    that serves it, as ``module:Class``.
    """

    prefix: str
    classes: dict[str, str] = field(default_factory=dict)
    field_locs: dict[str, Span] = field(default_factory=dict, repr=False, compare=False)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class PackageMetadata:
    name: str
    author: Optional[str] = None
    contact: Optional[str] = None
    version: Optional[str] = None
    source: Optional[str] = None
    python_requirement: Optional[str] = None
    license: Optional[str] = None
    python_dependencies: List[str] = field(default_factory=list)
    kedi_dependencies: List[str] = field(default_factory=list)
    """Kedi packages this one needs: a name, optionally with a PEP 440 specifier."""
    adapters: dict[str, PackageAdapterDecl] = field(default_factory=dict)
    models: dict[str, PackageModelDecl] = field(default_factory=dict)
    field_locs: dict[str, Span] = field(default_factory=dict, repr=False, compare=False)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class Program:
    package: Optional[PackageMetadata] = None
    imports: List[ModuleImport] = field(default_factory=list)
    exports: List[ModuleExport] = field(default_factory=list)
    procedures: List[ProcedureDef] = field(default_factory=list)
    toplevel_return: Optional[Union[ReturnStmt, ReturnBlockStmt]] = None
    toplevel_body: List[Stmt] = field(default_factory=list)
    prelude: Optional[str] = None
    prelude_loc: Optional[Span] = field(default=None, repr=False, compare=False)
    type_defs: List[TypeDef] = field(default_factory=list)
    profile_defs: dict[str, "ProfileDefStmt"] = field(default_factory=dict)
    ordered_toplevel: List[Union["ProcedureDef", "TypeDef", Stmt, "ModuleImport"]] = field(
        default_factory=list
    )
    source_text: Optional[str] = field(default=None, repr=False, compare=False)
    source_map: Any = field(default=None, repr=False, compare=False)
    parser_warnings: List[KediDiagnostic] = field(default_factory=list, repr=False, compare=False)
    # Every group by qualified name: `<procedure>.<name>` or a top-level `<name>`.
    groups: dict[str, GroupStmt] = field(default_factory=dict, repr=False, compare=False)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


# =====================================================================
# Testing and evaluation
# =====================================================================


@dataclass
class TestCase:
    name: str
    code: str
    is_block: bool = False
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class TestSuite:
    procedure_name: str
    cases: List[TestCase] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class EvalDataset:
    name: str
    code: str
    is_block: bool = False
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class EvalMetric:
    name: str
    code: str
    is_block: bool = False
    dataset_name: Optional[str] = None  # None for legacy single-eval behavior
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class EvalSuite:
    procedure_name: str
    datasets: dict[str, EvalDataset] = field(default_factory=dict)
    test_datasets: dict[str, EvalDataset] = field(default_factory=dict)
    metrics: List[EvalMetric] = field(default_factory=list)
    loc: Optional[Span] = field(default=None, repr=False, compare=False)


@dataclass
class ProgramWithValidation(Program):
    tests: List[TestSuite] = field(default_factory=list)
    evals: List[EvalSuite] = field(default_factory=list)


def adapters_agent_wins_over(statements: Sequence[object]) -> frozenset[int]:
    """The ids of the ``> adapter:`` directives an ``> agent:`` wins over (#172, "Both in one
    scope"): those in a run of consecutive directives that also selects an agent, since both
    then apply to the same calls. Any other statement ends the run, so a scope can still switch
    from one to the other for its later calls."""

    lost: set[int] = set()
    run: list[object] = []
    for stmt in (*statements, None):
        if isinstance(stmt, (TypeDef, ProcedureDef, ProfileDefStmt, ProcDefStmt, TypeDefStmt)):
            continue  # a definition makes no call
        # Every directive statement class is named ``*DirectiveStmt``.
        if stmt is not None and type(stmt).__name__.endswith("DirectiveStmt"):
            run.append(stmt)
            continue
        if any(isinstance(item, AgentDirectiveStmt) for item in run):
            lost.update(id(item) for item in run if isinstance(item, AdapterDirectiveStmt))
        run.clear()
    return frozenset(lost)
