"""Errors of a tool call that no model reads: they end the run, on every adapter."""

from __future__ import annotations

from kedi.run_budget import RunBudgetExceeded

from .approvals.policy import ApprovalCancelled, ApprovalHandlerError
from .cancellation import RunCancelled
from .execution import RunDeadlineExceeded
from .hooks.models import HookExecutionError
from .tools.specs import ToolSpec

RUN_ENDING_ERRORS = (
    HookExecutionError,
    ApprovalHandlerError,
    ApprovalCancelled,
    RunBudgetExceeded,
    RunCancelled,
    RunDeadlineExceeded,
)


def ends_run(tool: ToolSpec, error: Exception) -> bool:
    """Whether ``error``, raised by a call of ``tool``, ends the run.

    What ended a child's run is that child's failure, except for the budget they share.
    """

    metadata = tool.metadata or {}
    kind = metadata.get("kedi_tool_kind") or metadata.get("kind")
    delegates = kind in {"subagent", "subagent_lifecycle"}
    return isinstance(error, RunBudgetExceeded if delegates else RUN_ENDING_ERRORS)
