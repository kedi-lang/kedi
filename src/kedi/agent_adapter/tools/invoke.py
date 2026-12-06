"""One Kedi tool call that Kedi itself runs: CodeMode's generated code, or a direct-mode answer.

Both go through the same steps as a tool a framework calls: the capability policy for these
arguments, the call's record, ``pre_tool_use`` hooks, every approval policy in order (ceilings
first), then the body with its post-call hooks.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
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
    """Run ``tool`` with ``arguments`` after its hooks and approvals; return its result.

    ``policy_resolver`` adds the policies of the tool as resolved for these arguments.
    ``body_scope`` wraps the body alone (CodeMode defers artifact admission there).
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
    with body_scope():
        wrapped = with_hook_lifecycle(
            tool,
            adapter_shortname=adapter_shortname,
            tool_call_id=call_id,
            pre_hook_applied=True,
        )
        if _is_async_callable(wrapped.fn):
            return await wrapped.fn(**arguments)
        # A synchronous body runs off the loop, so calls gathered together overlap and the loop
        # keeps serving other Kedi work.
        result = await run_in_worker(wrapped.fn, **arguments)
        if inspect.isawaitable(result):
            result = await result
        return result


__all__ = ["invoke_tool_call"]
