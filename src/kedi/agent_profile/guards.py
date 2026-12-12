"""Judges at boundaries (#239): guards, and approval.

``> guards:`` maps a hook event to judges. Each judge rates the event's subject after the event's
hooks have run: a prompt guard reads the prompt (as the hooks left it), a tool guard reads the
call's tool name and arguments before approval, and a result guard reads the call with its
result. A guard that fails denies: a prompt never reaches the model, a tool call never runs, and
a result is withheld (the model reads "withheld by guard <name>" in its place). A guard that
cannot judge also denies.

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
    PostToolUseDecision,
    PostToolUseEvent,
    PreToolUseDecision,
    PreToolUseRequest,
    UserPromptSubmitDecision,
    UserPromptSubmitRequest,
)

if TYPE_CHECKING:
    from ..agent_adapter.approvals.policy import ApprovalDecision, ApprovalRequest
    from ..judges import Judge

GuardEvent = Literal["user_prompt_submit", "pre_tool_use", "post_tool_use"]
GUARD_EVENTS: tuple[GuardEvent, ...] = ("user_prompt_submit", "pre_tool_use", "post_tool_use")


@dataclass(frozen=True, slots=True)
class GuardSettings:
    """The judges guarding each event, in source order."""

    user_prompt_submit: tuple[Judge, ...] = ()
    pre_tool_use: tuple[Judge, ...] = ()
    post_tool_use: tuple[Judge, ...] = ()

    def judges_for(self, event: str) -> tuple[Judge, ...]:
        return cast("tuple[Judge, ...]", getattr(self, event)) if event in GUARD_EVENTS else ()

    @property
    def active(self) -> bool:
        return any(self.judges_for(event) for event in GUARD_EVENTS)

    def merge(self, other: GuardSettings) -> GuardSettings:
        """Both scopes' guards: a later scope adds judges and never removes one."""

        def joined(left: tuple[Judge, ...], right: tuple[Judge, ...]) -> tuple[Judge, ...]:
            return left + tuple(judge for judge in right if judge not in left)

        return GuardSettings(
            **{
                event: joined(self.judges_for(event), other.judges_for(event))
                for event in GUARD_EVENTS
            }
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
        if isinstance(event, PostToolUseEvent):
            return self._result_decision(event)
        raise TypeError(f"a guard holds {' or '.join(GUARD_EVENTS)}, not {event.event}")

    def _result_decision(self, event: PostToolUseEvent) -> PostToolUseDecision | None:
        """Withhold a result the judge fails, without its reason: the reason may quote the
        result. A result holding media is withheld too, as a prompt with attachments is denied:
        the judge reads text."""

        withheld = PostToolUseDecision.withhold(f"withheld by guard {self.judge.name}")
        subject = _judged_result(event.result)
        if subject is None:
            return withheld
        result = self.judge(
            {"tool": event.tool_name, "arguments": dict(event.arguments), "result": subject}
        )
        return None if result.passed else withheld

    def _denial(self, subject: Any) -> str | None:
        """Why the judge stops ``subject``, or None when it passes. The model may read this (a
        denied tool call's result): the judge's reason, never its score or threshold."""

        result = self.judge(subject)
        if result.passed:
            return None
        reason = f"denied by guard {self.judge.name}"
        return reason + (f": {result.reason}" if result.reason else "")


_MEDIA_BLOCKS = frozenset(
    {"image", "image_url", "audio", "input_audio", "video", "file", "document"}
)


def _judged_result(result: Any) -> Any:
    """A tool result as the judge reads it: JSON-compatible text and data, or ``None`` when it
    holds media. Adapters pass the result in their own form: a value, a LangChain
    ``ToolMessage``, or content blocks (Claude, MCP, a bridge)."""

    from pydantic_core import to_jsonable_python

    from ..media import contains_media

    if hasattr(result, "tool_call_id") and hasattr(result, "content"):
        result = result.content
    try:
        from pydantic_ai.messages import (
            AudioUrl,
            BinaryContent,
            DocumentUrl,
            ImageUrl,
            ToolReturn,
            UploadedFile,
            VideoUrl,
        )
    except ImportError:  # pragma: no cover - pydantic-ai is a core dependency
        pass
    else:
        multimodal = (AudioUrl, BinaryContent, DocumentUrl, ImageUrl, UploadedFile, VideoUrl)
        if isinstance(result, ToolReturn):
            result = (
                result.return_value
                if result.content is None
                else [result.return_value, result.content]
            )
        if _holds(result, lambda item: isinstance(item, multimodal)):
            return None
    if contains_media(result) or _holds(result, _media_block):
        return None
    return to_jsonable_python(result, fallback=str)


def _holds(value: Any, test: Any) -> bool:
    if test(value):
        return True
    if isinstance(value, Mapping):
        return any(_holds(item, test) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds(item, test) for item in value)
    return False


def _media_block(value: Any) -> bool:
    return isinstance(value, Mapping) and value.get("type") in _MEDIA_BLOCKS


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
            return ApprovalDecision.allow(reason=said)
        return ApprovalDecision.deny(reason=said)
