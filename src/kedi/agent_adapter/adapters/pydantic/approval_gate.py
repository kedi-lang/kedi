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

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        metadata = tool_def.metadata or {}
        added = _GATED not in metadata
        if (
            added
            and not ctx.tool_call_approved
            and _CODEMODE_CONTROL not in metadata
            and tool_def.tool_kind not in _LOOKUP_KINDS
        ):
            raise ApprovalRequired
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
        if _allows_provider_tools(self.adapter):
            return request_context
        # Pydantic AI offers the local tool instead of a provider's tool that is not there, and
        # Kedi asks about that one.
        local = {tool.unless_native for tool in parameters.function_tools}
        refuse_provider_tools(
            self.adapter,
            [
                tool
                for tool in parameters.native_tools
                if not tool.optional and tool.unique_id not in local
            ],
        )
        lookup = [tool for tool in parameters.native_tools if tool.kind == "tool_search"]
        return replace(
            request_context, model_request_parameters=replace(parameters, native_tools=lookup)
        )


def _allows_provider_tools(adapter: PydanticAdapter[Any, Any]) -> bool:
    policies = (
        adapter.active_profile.approval,
        *adapter._approval_ceiling_for_current_adapter().get(),
    )
    return all(
        policy is not None and policy.mode == "allow" and policy.handler is None
        for policy in policies
    )


def refuse_provider_tools(
    adapter: PydanticAdapter[Any, Any], tools: Iterable[AbstractNativeTool]
) -> None:
    """Refuse the tools the provider runs itself, unless the approval is a plain allow."""

    kinds = sorted({tool.kind for tool in tools if tool.kind != "tool_search"})
    if kinds and not _allows_provider_tools(adapter):
        raise KediExecutionError(
            f"The model provider runs {', '.join(kinds)} itself, so Kedi has no call to ask "
            "about; it needs `> approval: allow`"
        )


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
    package = type(capability).__module__.partition(".")[0]
    if package == "kedi":
        return False
    # Pydantic AI's own wrappers change or look up the run's tools and add none that act.
    if type(capability).get_wrapper_toolset not in _PASSES_ON and package != "pydantic_ai":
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
