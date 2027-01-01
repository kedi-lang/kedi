"""Kedi's approval in front of every tool a Pydantic AI capability brings (#500).

Kedi alone decides about approval. Its toolset gate marks the tools it asks about; a call of a
tool without the mark, which a capability added around the run's tools, is asked about here.
The application's capabilities stay the objects they are: Pydantic AI finds them by type and ID.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from pydantic_ai import Agent
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    CombinedCapability,
    WrapperCapability,
    WrapToolExecuteHandler,
)
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ToolFailed
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.native_tools import AbstractNativeTool
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import DeferredToolRequests, RunContext, ToolDefinition, ToolDenied
from pydantic_ai.toolsets import ApprovalRequiredToolset, FunctionToolset, ToolsetTool
from pydantic_ai.toolsets._definition_gate import gate_group_of

from kedi.agent_adapter.approvals.policy import ApprovalPolicy
from kedi.agent_profile import AgentProfile
from kedi.agent_profile.capabilities import CapabilityToolPolicy, capability_native_policy
from kedi.agent_profile.native import NATIVE_CAPABILITY_KEY, NativeCapability, common_policy
from kedi.errors import KediExecutionError

if TYPE_CHECKING:
    from kedi.agent_adapter.adapters.pydantic.adapter import PydanticAdapter

_GATED = "kedi_approval_gate"
# Kedi's CodeMode control tools: the calls a program makes are asked about one by one.
_CODEMODE_CONTROL = "kedi_codemode_control"
# Pydantic AI's own tools, which only show the model more of the tools it has.
_LOOKUP_KINDS = {"tool-search", "capability-load"}
# Whether the call in progress is of a tool without the mark.
_in_added_tool: ContextVar[bool] = ContextVar("kedi_in_added_tool", default=False)


def names_another_tool(ctx: RunContext[Any], call: ToolCallPart) -> bool:
    """Whether a call only names the tool to run, which then has a call of its own.

    Pydantic AI offers the tools of a capability below the operator's authority this way.
    """
    manager = ctx.tool_manager
    tool = None if manager is None else (manager.tools or {}).get(call.tool_name)
    return tool is not None and gate_group_of(tool) is not None


@dataclass
class ApprovalGateToolset(ApprovalRequiredToolset[Any]):
    """Kedi's gate around a toolset, which marks the tools it answers for."""

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        return {
            name: replace(
                tool,
                tool_def=replace(
                    tool.tool_def, metadata={**(tool.tool_def.metadata or {}), _GATED: True}
                ),
            )
            for name, tool in (await super().get_tools(ctx)).items()
        }

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:
        if not _in_added_tool.get() or ctx.tool_manager is None:
            return await super().call_tool(name, tool_args, ctx, tool)
        # The code of an added tool calls this one directly, and only that tool was approved:
        # this is a call of its own, with its own approval.
        manager = ToolManager(
            toolset=self,
            root_capability=ctx.tool_manager.root_capability,
            ctx=ctx,
            tools={name: tool},
        )
        result = await manager.handle_call(
            ToolCallPart(name, tool_args, tool_call_id=f"{ctx.tool_call_id}:{name}"),
            wrap_validation_errors=False,
        )
        if isinstance(result, ToolDenied):
            raise ToolFailed(result.message)
        return result


class ApprovalGate(AbstractCapability[Any]):
    """The last look at every tool call and model request of a run."""

    def __init__(self, adapter: PydanticAdapter[Any, Any]) -> None:
        self.adapter = adapter

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="innermost", wrapped_by=[AbstractCapability])

    async def prepare_tools(
        self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        if not self.adapter.active_profile.native_capabilities:
            return tool_defs
        # Whose rule a call follows, while the run can still tell where its tool came from.
        return [
            replace(
                tool,
                metadata={
                    **tool.metadata,
                    NATIVE_CAPABILITY_KEY: _owners(self.adapter, ctx, tool.capability_id),
                },
            )
            if tool.metadata and _GATED in tool.metadata
            else tool
            for tool in tool_defs
        ]

    async def before_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        # The last of these hooks, so Kedi's own have seen the call, as with a gated tool.
        metadata = tool_def.metadata or {}
        if (
            _GATED not in metadata
            and not ctx.tool_call_approved
            and _CODEMODE_CONTROL not in metadata
            and tool_def.tool_kind not in _LOOKUP_KINDS
            and not names_another_tool(ctx, call)
        ):
            raise ApprovalRequired
        return args

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if names_another_tool(ctx, call):
            return await handler(args)
        added = _GATED not in (tool_def.metadata or {})
        # A host that resolves approvals answers for the call it sees.
        inside = _in_added_tool.set(added and self.adapter.active_approval_resolution == "kedi")
        try:
            return await handler(args)
        except CallDeferred as deferred:
            if not ctx.tool_call_approved or ctx.tool_manager is None:
                raise
            # Pydantic AI resolves one deferral of a call, and the approval was that one.
            identity = call.tool_call_id
            results = await ctx.tool_manager.resolve_deferred_tool_calls(
                DeferredToolRequests(
                    calls=[call],
                    metadata={identity: deferred.metadata or {}},
                    validated_args={identity: args},
                    _kinds={identity: deferred.kind},
                )
            )
            answer = results and results.to_tool_call_results().get(identity)
            if answer is None:
                raise
            if isinstance(answer, Exception):
                raise answer from None
            return answer
        finally:
            _in_added_tool.reset(inside)

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        del ctx
        parameters = request_context.model_request_parameters
        refused = _refused_provider_tools(self.adapter, parameters.native_tools)
        if not refused:
            return request_context
        # Pydantic AI offers the local tool instead of a provider's tool that is not there, and
        # Kedi asks about that one.
        local = {tool.unless_native for tool in parameters.function_tools}
        refuse_provider_tools(
            self.adapter,
            [tool for tool in refused if not tool.optional and tool.unique_id not in local],
        )
        allowed = [tool for tool in parameters.native_tools if tool not in refused]
        return replace(
            request_context, model_request_parameters=replace(parameters, native_tools=allowed)
        )


def _refused_provider_tools(
    adapter: PydanticAdapter[Any, Any], tools: Iterable[AbstractNativeTool]
) -> list[AbstractNativeTool]:
    """The tools the provider runs itself without a plain allow of whoever brought them."""

    profile = adapter.active_profile
    ceilings = adapter._approval_ceiling_for_current_adapter().get()

    natives = {native.identity: native for native in profile.native_capabilities}
    leaves = _leaves_by_owner(adapter)

    def allowed(tool: AbstractNativeTool) -> bool:
        owners = {
            identity
            for identity, leaf in leaves
            for brought in leaf.get_native_tools()
            if getattr(brought, "unique_id", None) == tool.unique_id
        }
        policies = [
            profile.approval if identity is None else _native_approval(profile, natives[identity])
            # Nobody shows it yet when a capability chooses it in the run: then any could have.
            for identity in owners or {None, *natives}
        ]
        return all(
            policy is not None and policy.mode == "allow" and policy.handler is None
            for policy in (*policies, *ceilings)
        )

    return [tool for tool in tools if tool.kind != "tool_search" and not allowed(tool)]


def refuse_provider_tools(
    adapter: PydanticAdapter[Any, Any], tools: Iterable[AbstractNativeTool]
) -> None:
    """Refuse the tools the provider runs itself, unless the approval is a plain allow."""

    kinds = sorted({tool.kind for tool in _refused_provider_tools(adapter, tools)})
    if kinds:
        raise KediExecutionError(
            f"The model provider runs {', '.join(kinds)} itself, so Kedi has no call to ask "
            "about; it needs `> approval: allow`"
        )


def _leaves_by_owner(
    adapter: PydanticAdapter[Any, Any],
) -> list[tuple[str | None, AbstractCapability[Any]]]:
    """The capabilities of the run with the wrapped object each belongs to; ``None`` stands for
    the application itself."""

    leaves: list[tuple[str | None, AbstractCapability[Any]]] = []
    adapter.effective_root_capability.apply(lambda leaf: leaves.append((None, leaf)))
    for native in adapter.active_profile.native_capabilities:
        identity = native.identity
        native.for_framework("pydantic").apply(
            lambda leaf, identity=identity: leaves.append((identity, leaf))
        )
    return leaves


def _native_approval(profile: AgentProfile, native: NativeCapability) -> ApprovalPolicy | None:
    owner = capability_native_policy(profile, native.identity)
    return profile.approval if owner is None or owner.approval is None else owner.approval


def _replaces_itself(leaf: AbstractCapability[Any]) -> bool:
    return type(leaf).for_run is not AbstractCapability.for_run


def _adds_tools(leaf: AbstractCapability[Any]) -> bool:
    """Whether a capability of the application puts tools of its own around the run's."""

    package = type(leaf).__module__.partition(".")[0]
    # Pydantic AI's own wrappers change or look up the run's tools and add none that act.
    return type(leaf).get_wrapper_toolset not in _PASSES_ON and package not in {
        "kedi",
        "pydantic_ai",
    }


def _owners(
    adapter: PydanticAdapter[Any, Any], ctx: RunContext[Any], capability_id: str | None
) -> tuple[str | None, ...]:
    """Who may have brought a tool: wrapped objects, or ``None`` for the application or Kedi."""

    capability = None if capability_id is None else ctx.capabilities.get(capability_id)
    if capability is None or type(capability).__module__.startswith("kedi."):
        return (None,)
    leaves = _leaves_by_owner(adapter)
    # What a function made names the capability that holds the function.
    for origin in (capability, getattr(capability, "source", None)):
        if owners := [identity for identity, leaf in leaves if leaf is origin]:
            return tuple(dict.fromkeys(owners))
    # A capability may give the run a copy of itself, or something else altogether.
    replaced = [(identity, leaf) for identity, leaf in leaves if _replaces_itself(leaf)]
    copies = [
        identity
        for identity, leaf in replaced
        if leaf.id == capability_id or type(leaf) is type(capability)
    ]
    return tuple(dict.fromkeys(copies or [None, *(identity for identity, _leaf in replaced)]))


def native_policy(
    adapter: PydanticAdapter[Any, Any], tool_def: ToolDefinition
) -> CapabilityToolPolicy | None:
    """The rule of the wrapped object a tool came from, or ``None`` for the call's own."""

    owners = (tool_def.metadata or {}).get(NATIVE_CAPABILITY_KEY)
    if owners is None:
        # Added around the run's tools, where nothing says by whom.
        owners = dict.fromkeys(
            identity
            for identity, leaf in _leaves_by_owner(adapter)
            if _adds_tools(leaf) or (identity is not None and _replaces_itself(leaf))
        )
    return common_policy(adapter.active_profile, owners, tool_def.name)


_PASSES_ON = (
    AbstractCapability.get_wrapper_toolset,
    WrapperCapability.get_wrapper_toolset,
    CombinedCapability.get_wrapper_toolset,
)


def bring_tools(capabilities: Iterable[Any]) -> bool:
    """Whether an application's capability can offer a tool whose attempts Kedi does not count."""

    leaves: list[AbstractCapability[Any]] = []
    for capability in capabilities:
        if not isinstance(capability, AbstractCapability):
            return True  # A function: what it makes is known only once it runs.
        capability.apply(leaves.append)
    return any(map(_brings_tools, leaves))


def _brings_tools(capability: AbstractCapability[Any]) -> bool:
    if type(capability).__module__.startswith("kedi."):
        return False
    if _adds_tools(capability):
        return True
    toolset = capability.get_toolset()
    return toolset is not None and not (isinstance(toolset, FunctionToolset) and not toolset.tools)


class GatedAgent(Agent[Any, Any]):
    """A plain Pydantic AI agent whose capabilities' toolsets are behind Kedi's gate."""

    def _build_toolset_list(self, *args: Any, **kwargs: Any) -> list[Any]:
        from .tools import _approval_required_toolset

        return [
            _approval_required_toolset(toolset)
            for toolset in super()._build_toolset_list(*args, **kwargs)
        ]
