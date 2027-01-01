from __future__ import annotations

from collections.abc import Awaitable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Literal,
    Protocol,
    Sequence,
    cast,
    runtime_checkable,
)

from ..approvals.policy import (
    ApprovalPolicy,
    ToolRisk,
)
from .retry import ToolRetryPolicy

if TYPE_CHECKING:
    from kedi.agent_profile.capabilities import CapabilityToolPolicy
    from kedi.lang.ast import ProcedureDef


ToolArgumentValidator = Callable[[Mapping[str, Any]], dict[str, Any]]

ToolArtifactMode = Literal["auto", "never"]

ToolResultAdmitter = Callable[[Any, str], Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    fn: Callable[..., Any]
    name: str
    description: str | None = None
    json_schema: dict[str, Any] | None = None
    return_schema: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    proc: ProcedureDef | None = None
    risk: ToolRisk = "mutating"
    risk_resolver: Callable[[Mapping[str, Any]], ToolRisk] | None = None
    argument_validator: ToolArgumentValidator | None = None
    artifact_result: ToolArtifactMode = "auto"
    sequential: bool = False
    result_admitter: ToolResultAdmitter | None = field(default=None, repr=False, compare=False)
    retry_policy: ToolRetryPolicy = field(default_factory=ToolRetryPolicy)
    approval: ApprovalPolicy | None = None
    capability_policy: CapabilityToolPolicy | None = None
    capability_policy_resolver: (
        Callable[[Mapping[str, Any]], CapabilityToolPolicy | None] | None
    ) = field(default=None, repr=False, compare=False)
    deferred_capability: str | None = None


def tool_parameters_schema(tool: ToolSpec) -> dict[str, Any]:
    """The JSON Schema of a tool's arguments: its declared ``json_schema``, else one built from
    its callable's signature. Positional-only and variadic parameters cannot be passed by name,
    so a tool with them must declare its schema."""

    if tool.json_schema is not None:
        return tool.json_schema
    import inspect
    from typing import get_type_hints

    from pydantic import create_model

    signature = inspect.signature(tool.fn)
    resolved_hints = True
    try:
        hints = get_type_hints(tool.fn)
    except (NameError, TypeError):
        resolved_hints = False
        hints = {}
    fields: dict[str, tuple[Any, Any]] = {}
    for parameter in signature.parameters.values():
        if parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
            raise TypeError(f"Tool {tool.name!r} cannot use variadic parameters.")
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise TypeError(f"Tool {tool.name!r} cannot use positional-only parameters.")
        annotation = hints.get(parameter.name, parameter.annotation)
        if (not resolved_hints and isinstance(annotation, str)) or (
            annotation is inspect.Parameter.empty
        ):
            annotation = Any
        default = ... if parameter.default is inspect.Parameter.empty else parameter.default
        fields[parameter.name] = (annotation, default)
    model = create_model(f"_{tool.name}_ToolInput", **cast(dict[str, Any], fields))
    return model.model_json_schema()


def told_parameters(tool: ToolSpec) -> dict[str, Any] | None:
    """What a request says of a tool's arguments, for a backend that Kedi calls the tool for.
    ``None`` where no JSON Schema can: variadic parameters, a type such as a lock or a callable."""
    from pydantic.errors import PydanticUserError

    try:
        return tool_parameters_schema(tool)
    except (TypeError, PydanticUserError):
        return None


def tool_capability_policy(
    tool: ToolSpec, arguments: Mapping[str, Any]
) -> CapabilityToolPolicy | None:
    if tool.capability_policy_resolver is not None:
        return tool.capability_policy_resolver(arguments)
    return tool.capability_policy


def tool_approval_policy(
    tool: ToolSpec, default: ApprovalPolicy | None, arguments: Mapping[str, Any] | None = None
) -> ApprovalPolicy | None:
    """Resolve local policy without weakening separately applied approval ceilings."""

    if tool.approval is not None:
        return tool.approval
    policy = (
        tool.capability_policy if arguments is None else tool_capability_policy(tool, arguments)
    )
    if policy is not None and policy.approval is not None:
        return policy.approval
    return default


def tool_has_artifact_boundary(tool: ToolSpec) -> bool:
    """Whether a Kedi tool already admits its own result before native history."""

    return (tool.metadata or {}).get("kedi_artifact_wrapped") is True


@runtime_checkable
class SupportsToolRegistration(Protocol):
    def register_tool(self, tool: ToolSpec) -> None:
        """Register one adapter-native tool for the active agent run scope."""
        ...

    def tool_scope(self, tools: Sequence[Any] = ()) -> AbstractContextManager[None]:
        """Create a temporary tool registration scope for one agent run."""
        ...
