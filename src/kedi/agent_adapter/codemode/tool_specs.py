from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..approvals.policy import ApprovalPolicy
from ..approvals.reason import accepts_tool_reason, reason_schema, split_tool_reason
from ..execution import run_in_worker
from ..hooks.tool_wrapper import (
    _is_async_callable,
    dispatch_pre_tool_use,
    new_tool_call_id,
    with_hook_lifecycle,
)
from ..tools.execution import resolve_tool_arguments_async
from ..tools.records import track_tool_call
from ..tools.scope import defer_artifact_admission
from ..tools.specs import (
    ToolResultAdmitter,
    ToolSpec,
    tool_capability_policy,
    tool_parameters_schema,
)
from .core import (
    EXECUTE_CODE_DESCRIPTION,
    FATAL_HOST_ERRORS,
    SNAPSHOT_EXECUTE_CODE_DESCRIPTION,
    SNAPSHOT_FORK_DESCRIPTION,
    SNAPSHOT_ID_DESCRIPTION,
    SNAPSHOT_RESTART_DESCRIPTION,
    CodeModeLimits,
    CodeModeSession,
    CodeModeTool,
    codemode_instructions,
)
from .snapshots import SandboxSnapshots
from .submissions import SubmittedFields

CONTROL_TOOL_NAMES = frozenset({"search_tools", "get_tool_schema", "execute_code"})
ToolApprovalResolver = Callable[[ToolSpec], Sequence[ApprovalPolicy | None]]

SEARCH_TOOLS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "default": None,
            "description": "Optional text used to filter tool names.",
        },
        "limit": {
            "anyOf": [{"type": "integer"}, {"type": "null"}],
            "default": None,
            "description": "Maximum names to return.",
        },
        "cursor": {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "default": None,
            "description": "Opaque cursor returned by an earlier search_tools call.",
        },
    },
    "additionalProperties": False,
}

GET_TOOL_SCHEMA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool_names": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Exact tool names returned by search_tools.",
        }
    },
    "required": ["tool_names"],
    "additionalProperties": False,
}

EXECUTE_CODE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "description": "Monty-compatible Python code to execute.",
        },
        "restart": {
            "type": "boolean",
            "default": False,
            "description": "Reset the per-run sandbox state before executing this code.",
        },
    },
    "required": ["code"],
    "additionalProperties": False,
}

# With sandbox snapshots (``> codemode: snapshots: enabled``).
SNAPSHOT_EXECUTE_CODE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": EXECUTE_CODE_SCHEMA["properties"]["code"],
        "snapshot_id": {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "default": None,
            "description": SNAPSHOT_ID_DESCRIPTION,
        },
        "fork": {
            "type": "boolean",
            "default": False,
            "description": SNAPSHOT_FORK_DESCRIPTION,
        },
        "restart": {
            "type": "boolean",
            "default": False,
            "description": SNAPSHOT_RESTART_DESCRIPTION,
        },
    },
    "required": ["code"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class CodeModeProjection:
    """Model-facing control tools and their run-scoped execution owner."""

    tools: tuple[Any, ...]
    bridge: CodeModeToolSpecBridge | None = None

    @property
    def enabled(self) -> bool:
        return self.bridge is not None

    @property
    def preloaded_tools(self) -> tuple[dict[str, Any], ...]:
        if self.bridge is None:
            return ()
        return self.bridge.preloaded_tools

    @property
    def snapshots(self) -> bool:
        """Whether ``execute_code`` names its sandbox and continues one by id."""
        return self.bridge is not None and self.bridge.snapshots

    async def close(self) -> None:
        if self.bridge is not None:
            await self.bridge.close()


class CodeModeToolSpecBridge:
    """Project Kedi ToolSpecs through one run-scoped CodeMode session."""

    def __init__(
        self,
        tools: Sequence[ToolSpec],
        *,
        limits: CodeModeLimits,
        policies: Sequence[ApprovalPolicy | None],
        adapter_shortname: str,
        tool_reason: bool = False,
        preload_tools: Sequence[str] = (),
        policy_resolver: ToolApprovalResolver | None = None,
        submissions: SubmittedFields | None = None,
        snapshots: SandboxSnapshots | None = None,
        on_fatal_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._tools = {tool.name: tool for tool in tools}
        # Told of a fatal host error before it is raised out of ``execute_code``, by a harness
        # that shows a tool's exception to its model as a failed call and has to end the run.
        self._on_fatal_error = on_fatal_error
        if len(self._tools) != len(tools):
            duplicates = _duplicate_tool_names(tools)
            raise ValueError("Duplicate CodeMode tool names: " + ", ".join(duplicates))
        self._policies = tuple(policies)
        self._policy_resolver = policy_resolver
        self._adapter_shortname = adapter_shortname
        self._tool_reason = tool_reason
        # The request's output fields, when code submits them (``submit_outputs``).
        self._session = CodeModeSession(limits, submissions=submissions, snapshots=snapshots)
        self._session.update_tools(
            [_codemode_tool(tool, tool_reason=tool_reason) for tool in tools]
        )
        self._preloaded_tools = tuple(
            self._session.preload_tools(tool_names=preload_tools)["tools"]
        )
        self._result_admitter = shared_result_admitter(tools)

    @property
    def preloaded_tools(self) -> tuple[dict[str, Any], ...]:
        return self._preloaded_tools

    @property
    def snapshots(self) -> bool:
        return self._session.snapshots is not None

    @property
    def control_tools(self) -> tuple[ToolSpec, ...]:
        snapshots = self.snapshots
        return (
            ToolSpec(
                fn=self.search_tools,
                name="search_tools",
                description=(
                    "Browse the CodeMode catalog. Returns only exact tool names and an opaque "
                    "cursor; call get_tool_schema before using a selected tool."
                ),
                json_schema=SEARCH_TOOLS_SCHEMA,
                metadata={"kind": "codemode_control"},
                risk="read_only",
                artifact_result="never",
                sequential=True,
            ),
            ToolSpec(
                fn=self.get_tool_schema,
                name="get_tool_schema",
                description=(
                    "Return exact schemas for selected tool names and make those tools callable "
                    "inside execute_code."
                ),
                json_schema=GET_TOOL_SCHEMA_SCHEMA,
                metadata={"kind": "codemode_control"},
                risk="read_only",
                artifact_result="never",
                sequential=True,
            ),
            ToolSpec(
                fn=self.execute_code,
                name="execute_code",
                description=(
                    SNAPSHOT_EXECUTE_CODE_DESCRIPTION if snapshots else EXECUTE_CODE_DESCRIPTION
                ),
                json_schema=SNAPSHOT_EXECUTE_CODE_SCHEMA if snapshots else EXECUTE_CODE_SCHEMA,
                metadata={
                    "kind": "codemode_control",
                    "code_arg_name": "code",
                    "code_arg_language": "python",
                },
                risk="read_only",
                artifact_result="never",
                sequential=True,
            ),
        )

    def search_tools(
        self,
        *,
        query: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        return self._session.search_tools(query=query, limit=limit, cursor=cursor)

    def get_tool_schema(self, *, tool_names: list[str]) -> dict[str, Any]:
        return self._session.get_tool_schema(tool_names=tool_names)

    async def execute_code(
        self,
        *,
        code: str,
        snapshot_id: str | None = None,
        fork: bool = False,
        restart: bool = False,
    ) -> Any:
        try:
            return await self._session.execute_code(
                code=code,
                restart=restart,
                snapshot_id=snapshot_id,
                fork=fork,
                invoke=self._invoke,
                admit=self._result_admitter,
            )
        except FATAL_HOST_ERRORS as exc:
            if self._on_fatal_error is not None:
                self._on_fatal_error(exc)
            raise

    async def close(self) -> None:
        await self._session.close()

    async def _invoke(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        tool = self._tools[tool_name]
        final_arguments = arguments
        reason = None
        if self._tool_reason and accepts_tool_reason(tool):
            final_arguments, reason = split_tool_reason(arguments)
        if tool.capability_policy_resolver is not None:
            tool = replace(tool, capability_policy=tool_capability_policy(tool, final_arguments))
        policies = self._policies
        if self._policy_resolver is not None:
            policies += tuple(self._policy_resolver(tool))
        call_id = new_tool_call_id()
        with track_tool_call(call_id):
            final_arguments = await dispatch_pre_tool_use(
                tool,
                final_arguments,
                adapter_shortname=self._adapter_shortname,
                tool_call_id=call_id,
            )
            for policy in policies:
                final_arguments = await resolve_tool_arguments_async(
                    tool,
                    final_arguments,
                    policy=policy,
                    adapter_shortname=self._adapter_shortname,
                    reason=reason,
                    tool_reason_enabled=self._tool_reason,
                )
        with defer_artifact_admission():
            wrapped = with_hook_lifecycle(
                tool,
                adapter_shortname=self._adapter_shortname,
                tool_call_id=call_id,
                pre_hook_applied=True,
            )
            if _is_async_callable(wrapped.fn):
                result = await wrapped.fn(**final_arguments)
            else:
                # A synchronous body runs off the loop, so calls gathered in the generated code
                # overlap and the loop keeps serving other Kedi work. Sequential tools are
                # still ordered by the CodeMode gate before they get here.
                result = await run_in_worker(wrapped.fn, **final_arguments)
                if inspect.isawaitable(result):
                    result = await result
        return result


def codemode_projection(
    tools: Sequence[ToolSpec],
    *,
    limits: CodeModeLimits | None,
    policies: Sequence[ApprovalPolicy | None],
    adapter_shortname: str,
    tool_reason: bool = False,
    preload_tools: Sequence[str] = (),
    policy_resolver: ToolApprovalResolver | None = None,
    submissions: SubmittedFields | None = None,
    snapshots: SandboxSnapshots | None = None,
    on_fatal_error: Callable[[Exception], None] | None = None,
) -> CodeModeProjection:
    if limits is None:
        if submissions is not None:
            raise ValueError("submit_outputs requires CodeMode to be enabled")
        return CodeModeProjection(tools=tuple(tools))
    bridge = CodeModeToolSpecBridge(
        tools,
        limits=limits,
        policies=policies,
        adapter_shortname=adapter_shortname,
        tool_reason=tool_reason,
        preload_tools=preload_tools,
        policy_resolver=policy_resolver,
        submissions=submissions,
        snapshots=snapshots,
        on_fatal_error=on_fatal_error,
    )
    return CodeModeProjection(tools=bridge.control_tools, bridge=bridge)


def append_codemode_instructions(
    instructions: str | None,
    *,
    enabled: bool,
    preloaded_tools: Sequence[Mapping[str, Any]] = (),
    submit_outputs: bool = False,
    snapshots: bool = False,
) -> str | None:
    if not enabled:
        return instructions
    codemode_text = codemode_instructions(
        preloaded_tools, submit_outputs=submit_outputs, snapshots=snapshots
    )
    if not instructions:
        return codemode_text
    return f"{instructions.rstrip()}\n\n{codemode_text}"


def shared_result_admitter(tools: Sequence[ToolSpec]) -> ToolResultAdmitter | None:
    admitters: dict[object, ToolResultAdmitter] = {}
    for tool in tools:
        admitter = tool.result_admitter
        if admitter is None:
            continue
        boundary_key = getattr(admitter, "_kedi_artifact_boundary_key", id(admitter))
        admitters[boundary_key] = admitter
    if len(admitters) > 1:
        raise ValueError("CodeMode tools belong to multiple artifact result boundaries")
    return next(iter(admitters.values()), None)


def approval_policies(
    local_policy: ApprovalPolicy | None,
    ceilings: Sequence[ApprovalPolicy | None],
) -> tuple[ApprovalPolicy | None, ...]:
    policies = tuple(ceilings)
    if local_policy is not None or not policies:
        return (*policies, local_policy)
    return policies


def _codemode_tool(tool: ToolSpec, *, tool_reason: bool = False) -> CodeModeTool:
    if tool.name in CONTROL_TOOL_NAMES:
        raise ValueError(f"CodeMode reserves tool name {tool.name!r}")
    schema = tool_parameters_schema(tool)
    if tool_reason and accepts_tool_reason(tool):
        schema = reason_schema(schema, name=tool.name)
    return CodeModeTool(
        name=tool.name,
        description=tool.description,
        parameters_json_schema=schema,
        return_schema=tool.return_schema,
        metadata=tool.metadata,
        sequential=tool.sequential,
    )


def _duplicate_tool_names(tools: Sequence[ToolSpec]) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for tool in tools:
        if tool.name in seen:
            duplicates.add(tool.name)
        seen.add(tool.name)
    return sorted(duplicates)


__all__ = [
    "CONTROL_TOOL_NAMES",
    "CodeModeProjection",
    "CodeModeToolSpecBridge",
    "append_codemode_instructions",
    "approval_policies",
    "codemode_projection",
    "shared_result_admitter",
]
