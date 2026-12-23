"""One Kedi tool call that Kedi itself runs: CodeMode's generated code, or a direct-mode answer.

Both go through the same steps as a tool a framework calls: the capability policy for these
arguments, the call's record, ``pre_tool_use`` hooks, every approval policy in order (ceilings
first), then the body with its post-call hooks. :func:`prepare_tool_call` takes the steps before
the body, so a direct answer's calls are all approved before any of them runs.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import Any

from ..approvals.policy import ApprovalPolicy
from ..execution import run_in_worker
from ..hooks.tool_wrapper import (
    _is_async_callable,
    dispatch_pre_tool_use,
    new_tool_call_id,
    with_hook_lifecycle,
)
from .execution import resolve_tool_arguments_async
from .records import track_tool_call
from .specs import ToolSpec, tool_capability_policy


async def run_tool_body(fn: Callable[..., Any], arguments: Mapping[str, Any]) -> Any:
    """Run a tool's function from the loop that asked for it.

    A synchronous one runs off the loop: calls gathered together overlap, the loop keeps serving
    other Kedi work, and a body that asks the model itself does not wait for a loop it blocks.
    """

    if _is_async_callable(fn):
        return await fn(**arguments)
    result = await run_in_worker(fn, **arguments)
    return await result if inspect.isawaitable(result) else result


@dataclass(frozen=True)
class PreparedToolCall:
    """A call past its record, ``pre_tool_use`` hooks and approvals, ready to run its body."""

    tool: ToolSpec
    arguments: dict[str, Any]
    call_id: str
    adapter_shortname: str

    async def run(
        self, *, body_scope: Callable[[], AbstractContextManager[Any]] = nullcontext
    ) -> Any:
        """Run the body with its post-call hooks; ``body_scope`` wraps the body alone (CodeMode
        defers artifact admission there)."""

        with body_scope():
            wrapped = with_hook_lifecycle(
                self.tool,
                adapter_shortname=self.adapter_shortname,
                tool_call_id=self.call_id,
                pre_hook_applied=True,
            )
            return await run_tool_body(wrapped.fn, self.arguments)


async def prepare_tool_call(
    tool: ToolSpec,
    arguments: dict[str, Any],
    *,
    policies: Sequence[ApprovalPolicy | None],
    policy_resolver: Callable[[ToolSpec], Sequence[ApprovalPolicy | None]] | None = None,
    adapter_shortname: str,
    reason: str | None = None,
    tool_reason_enabled: bool = False,
) -> PreparedToolCall:
    """Take ``tool`` with ``arguments`` through its capability policy, record, ``pre_tool_use``
    hooks and every approval policy in order; raise if one refuses.

    ``policy_resolver`` adds the policies of the tool as resolved for these arguments.
    """

    if tool.capability_policy_resolver is not None:
        tool = replace(tool, capability_policy=tool_capability_policy(tool, arguments))
    all_policies = tuple(policies)
    if policy_resolver is not None:
        all_policies += tuple(policy_resolver(tool))
    call_id = new_tool_call_id()
    with track_tool_call(call_id):
        arguments = await dispatch_pre_tool_use(
            tool,
            arguments,
            adapter_shortname=adapter_shortname,
            tool_call_id=call_id,
        )
        for policy in all_policies:
            arguments = await resolve_tool_arguments_async(
                tool,
                arguments,
                policy=policy,
                adapter_shortname=adapter_shortname,
                reason=reason,
                tool_reason_enabled=tool_reason_enabled,
            )
    return PreparedToolCall(tool, arguments, call_id, adapter_shortname)


async def invoke_tool_call(
    tool: ToolSpec,
    arguments: dict[str, Any],
    *,
    policies: Sequence[ApprovalPolicy | None],
    policy_resolver: Callable[[ToolSpec], Sequence[ApprovalPolicy | None]] | None = None,
    adapter_shortname: str,
    reason: str | None = None,
    tool_reason_enabled: bool = False,
    body_scope: Callable[[], AbstractContextManager[Any]] = nullcontext,
) -> Any:
    """Run ``tool`` with ``arguments`` after its hooks and approvals; return its result."""

    prepared = await prepare_tool_call(
        tool,
        arguments,
        policies=policies,
        policy_resolver=policy_resolver,
        adapter_shortname=adapter_shortname,
        reason=reason,
        tool_reason_enabled=tool_reason_enabled,
    )
    return await prepared.run(body_scope=body_scope)


__all__ = ["PreparedToolCall", "invoke_tool_call", "prepare_tool_call", "run_tool_body"]
