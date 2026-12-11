"""Judges at boundaries (#239): guards, and approval.

``> guards:`` maps a hook event to judges. Each judge rates the event's subject after the event's
hooks have run: a prompt guard reads the prompt (as the hooks left it), a tool guard reads the
call's tool name and arguments before approval. A guard that fails denies: a prompt never reaches
the model, and a tool call never runs. A guard that cannot judge also denies.

``> approval: judge`` lets a judge decide the risky calls approval decides (#389): a passing
result allows the call, in place of a person or the default deny.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

from ..agent_adapter.hooks.models import (
    HookEvent,
    HookEventName,
    HookHandler,
    HookResult,
    PreToolUseDecision,
    PreToolUseRequest,
    UserPromptSubmitDecision,
    UserPromptSubmitRequest,
)

if TYPE_CHECKING:
    from ..agent_adapter.approvals.policy import ApprovalDecision, ApprovalRequest
    from ..judges import Judge

GuardEvent = Literal["user_prompt_submit", "pre_tool_use"]
GUARD_EVENTS: tuple[GuardEvent, ...] = ("user_prompt_submit", "pre_tool_use")


@dataclass(frozen=True, slots=True)
class GuardSettings:
    """The judges guarding each event, in source order."""

    user_prompt_submit: tuple[Judge, ...] = ()
    pre_tool_use: tuple[Judge, ...] = ()

    def judges_for(self, event: str) -> tuple[Judge, ...]:
        return cast("tuple[Judge, ...]", getattr(self, event)) if event in GUARD_EVENTS else ()

    @property
    def active(self) -> bool:
        return bool(self.user_prompt_submit or self.pre_tool_use)

    def merge(self, other: GuardSettings) -> GuardSettings:
        """Both scopes' guards: a later scope adds judges and never removes one."""

        def joined(left: tuple[Judge, ...], right: tuple[Judge, ...]) -> tuple[Judge, ...]:
            return left + tuple(judge for judge in right if judge not in left)

        return GuardSettings(
            user_prompt_submit=joined(self.user_prompt_submit, other.user_prompt_submit),
            pre_tool_use=joined(self.pre_tool_use, other.pre_tool_use),
        )

    def handlers(self) -> Mapping[HookEventName, tuple[HookHandler, ...]]:
        """Each guarded event's hook handlers, one per judge."""

        return MappingProxyType(
            {
                event: tuple(Guard(judge) for judge in self.judges_for(event))
                for event in GUARD_EVENTS
                if self.judges_for(event)
            }
        )


class Guard:
    """A judge as the last handler of an event's hook chain."""

    def __init__(self, judge: Judge) -> None:
        self.judge = judge
        self.__module__ = "kedi.guards"
        self.__qualname__ = judge.name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Guard) and other.judge is self.judge

    def __hash__(self) -> int:
        return hash(id(self.judge))

    def __call__(self, event: HookEvent) -> HookResult:
        if isinstance(event, UserPromptSubmitRequest):
            if event.media:
                # The event carries a summary of each attachment, not its content: a guard
                # cannot read it, so it lets nothing through rather than judge only the text.
                return UserPromptSubmitDecision.deny(
                    f"guard {self.judge.name} cannot read the prompt's attachments"
                )
            denial = self._denial(event.content)
            return None if denial is None else UserPromptSubmitDecision.deny(denial)
        if isinstance(event, PreToolUseRequest):
            denial = self._denial({"tool": event.tool_name, "arguments": dict(event.arguments)})
            return None if denial is None else PreToolUseDecision.deny(denial)
        raise TypeError(f"a guard holds {' or '.join(GUARD_EVENTS)}, not {event.event}")

    def _denial(self, subject: Any) -> str | None:
        """Why the judge stops ``subject``, or None when it passes. The model may read this (a
        denied tool call's result): the judge's reason, never its score or threshold."""

        result = self.judge(subject)
        if result.passed:
            return None
        reason = f"denied by guard {self.judge.name}"
        return reason + (f": {result.reason}" if result.reason else "")


__all__ = ["GUARD_EVENTS", "Guard", "GuardEvent", "GuardSettings"]


class JudgeApproval:
    """A judge as a dynamic approval handler. It rates a risky call: the tool, its arguments,
    its risk and description, and the model's reason when tool reasons are on, all of it
    model-written. A passing result allows the call; a failing one denies it with the judge's
    reason, never its score or threshold. A judge that cannot decide raises, as a handler does.
    """

    telemetry_mechanism = "judge"

    def __init__(self, judge: Judge) -> None:
        self.judge = judge
        self.__module__ = "kedi.approvals"
        self.__qualname__ = judge.name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, JudgeApproval) and other.judge is self.judge

    def __hash__(self) -> int:
        return hash(id(self.judge))

    def __call__(self, request: ApprovalRequest) -> ApprovalDecision:
        from ..agent_adapter.approvals.policy import ApprovalDecision

        subject: dict[str, Any] = {
            "tool": request.tool_name,
            "arguments": dict(request.arguments),
            "risk": request.risk,
        }
        if request.description:
            subject["description"] = request.description
        if request.reason is not None:
            subject["reason"] = request.reason
        result = self.judge(subject)
        said = f"judge {self.judge.name}" + (f": {result.reason}" if result.reason else "")
        if result.passed:
            return ApprovalDecision.allow(reason=f"approved by {said}")
        return ApprovalDecision.deny(reason=f"denied by {said}")
