"""Judges at boundaries (#239): guards, and approval.

``> guards:`` maps a hook event to judges. Each judge rates the event's subject after the event's
hooks have run: a prompt guard reads the prompt (as the hooks left it), a tool guard reads the
call's tool name and arguments before approval, and a result guard reads the call with its
result. A guard that fails denies: a prompt never reaches the model, a tool call never runs, and
a result is withheld (the model reads "withheld by guard <name>" in its place). A guard that
cannot judge also denies.

An ``output`` guard holds no hook event: it reads the output a run produced. Where the adapter
corrects outputs, the model gets the guard's reason and answers again within the output
retries; the run's last output must pass, or the request fails with ``OutputRejectedError``.

``> approval: judge`` lets a judge decide the risky calls approval decides (#389): a passing
result allows the call, in place of a person or the default deny.
"""

from __future__ import annotations

import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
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
from ..errors import KediExecutionError

if TYPE_CHECKING:
    from ..agent_adapter.approvals.policy import ApprovalDecision, ApprovalRequest
    from ..judges import Judge

GuardEvent = Literal["user_prompt_submit", "pre_tool_use", "post_tool_use"]
GUARD_EVENTS: tuple[GuardEvent, ...] = ("user_prompt_submit", "pre_tool_use", "post_tool_use")
# What a guard can hold: the hook events, and the output a run produces.
GUARD_BOUNDARIES: tuple[str, ...] = (*GUARD_EVENTS, "output")


@dataclass(frozen=True, slots=True)
class GuardSettings:
    """The judges guarding each event, in source order."""

    user_prompt_submit: tuple[Judge, ...] = ()
    pre_tool_use: tuple[Judge, ...] = ()
    post_tool_use: tuple[Judge, ...] = ()
    output: tuple[Judge, ...] = ()

    def judges_for(self, event: str) -> tuple[Judge, ...]:
        return cast("tuple[Judge, ...]", getattr(self, event)) if event in GUARD_BOUNDARIES else ()

    @property
    def active(self) -> bool:
        return any(self.judges_for(boundary) for boundary in GUARD_BOUNDARIES)

    def merge(self, other: GuardSettings) -> GuardSettings:
        """Both scopes' guards: a later scope adds judges and never removes one."""

        def joined(left: tuple[Judge, ...], right: tuple[Judge, ...]) -> tuple[Judge, ...]:
            return left + tuple(judge for judge in right if judge not in left)

        return GuardSettings(
            **{
                boundary: joined(self.judges_for(boundary), other.judges_for(boundary))
                for boundary in GUARD_BOUNDARIES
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
        subject = _judged_value(event.result)
        if subject is UNREADABLE:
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


# A value holding media: the judge reads text and data.
UNREADABLE: Any = object()
_MEDIA_BLOCKS = frozenset(
    {"image", "image_url", "audio", "input_audio", "video", "file", "document"}
)
# What a content block carries its media in (LangChain, Claude, MCP, OpenAI), beside its type.
_MEDIA_PAYLOADS = frozenset(
    {"data", "url", "source", "base64", "image_url", "input_audio", "file_id", "file_data"}
)


def _judged_value(result: Any) -> Any:
    """A tool result or an output as the judge reads it: JSON-compatible text and data, or
    ``UNREADABLE`` when it holds media. Adapters pass it in their own form: a value or a model,
    a LangChain ``ToolMessage``, or content blocks (Claude, MCP, a bridge)."""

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
            return UNREADABLE
    if contains_media(result) or _holds(result, _media_block):
        return UNREADABLE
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
    return (
        isinstance(value, Mapping)
        and value.get("type") in _MEDIA_BLOCKS
        and not _MEDIA_PAYLOADS.isdisjoint(value)
    )


class OutputRejectedError(KediExecutionError):
    """An output guard rejected the output a run produced, after any corrections."""

    def __init__(self, message: str) -> None:
        super().__init__(message=message)


# The verdicts of one request's output guards, by judge and subject: a run's correction loop and
# the request's final check judge one output once.
_OUTPUT_VERDICTS: ContextVar[dict[tuple[int, str], str | None] | None] = ContextVar(
    "kedi_output_verdicts", default=None
)


@contextmanager
def output_verdicts() -> Generator[None, None, None]:
    token = _OUTPUT_VERDICTS.set({})
    try:
        yield
    finally:
        _OUTPUT_VERDICTS.reset(token)


def _output_verdict(judge: Judge, subject: Any) -> str | None:
    """Why ``judge`` rejects ``subject`` (its reason included: the output is the model's own),
    or None when it passes."""

    key = (id(judge), json.dumps(subject, sort_keys=True, separators=(",", ":")))
    verdicts = _OUTPUT_VERDICTS.get()
    if verdicts is not None and key in verdicts:
        return verdicts[key]
    result = judge(subject)
    verdict = (
        None
        if result.passed
        else f"rejected by guard {judge.name}" + (f": {result.reason}" if result.reason else "")
    )
    if verdicts is not None:
        verdicts[key] = verdict
    return verdict


def output_guard_correction(judges: Sequence[Judge], output: Any) -> str | None:
    """What a correction tells the model about ``output``: the first failing guard's rejection.
    None when every guard passes, and for an output holding media, which no correction makes
    readable: the request's final check rejects it."""

    subject = _judged_value(output)
    if subject is UNREADABLE:
        return None
    for judge in judges:
        verdict = _output_verdict(judge, subject)
        if verdict is not None:
            return verdict
    return None


async def output_guard_correction_async(judges: Sequence[Judge], output: Any) -> str | None:
    """``output_guard_correction`` off the event loop: a judge makes its own request."""

    from ..agent_adapter.execution import run_in_worker

    return await run_in_worker(output_guard_correction, judges, output)


def enforce_output_guards(judges: Sequence[Judge], output: Any) -> None:
    """Raise ``OutputRejectedError`` unless every guard passes the run's output."""

    subject = _judged_value(output)
    for judge in judges:
        if subject is UNREADABLE:
            raise OutputRejectedError(f"guard {judge.name} cannot read the output's media")
        verdict = _output_verdict(judge, subject)
        if verdict is not None:
            raise OutputRejectedError(verdict)


__all__ = [
    "GUARD_BOUNDARIES",
    "GUARD_EVENTS",
    "Guard",
    "GuardEvent",
    "GuardSettings",
    "OutputRejectedError",
    "enforce_output_guards",
    "output_guard_correction",
    "output_guard_correction_async",
    "output_verdicts",
]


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
