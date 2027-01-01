"""Interactive approval handling for Kedi CLI runs."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import ClassVar, Literal

from .policy import ApprovalCancelled, ApprovalDecision, ApprovalRequest, ToolRisk

CliApprovalChoice = Literal["allow", "deny", "always"]
_PromptResult = CliApprovalChoice | None | Awaitable[CliApprovalChoice | None]
_Prompt = Callable[[ApprovalRequest], _PromptResult]
_Notifier = Callable[[str], None]


_ALWAYS = "allowed for this CLI run"
"""The reason of an approval the CLI gave for the rest of the run."""


def _notify_stderr(message: str) -> None:
    print(message, file=sys.stderr)


@dataclass
class CliApprovalHandler:
    """Ask once per risky tool call, with session-local allow-always choices."""

    telemetry_mechanism: ClassVar[Literal["cli"]] = "cli"

    prompt: _Prompt | None = None
    is_interactive: Callable[[], bool] = lambda: sys.stdin.isatty() and sys.stdout.isatty()
    notify: _Notifier = field(default=_notify_stderr, repr=False)
    _always_allowed: set[tuple[str, ToolRisk]] = field(default_factory=set, init=False)

    def __call__(self, request: ApprovalRequest) -> ApprovalDecision:
        """Resolve synchronous tool calls without turning sync tools into coroutines."""
        key = (request.tool_name, request.risk)
        if key in self._always_allowed:
            return ApprovalDecision.allow(reason=_ALWAYS)
        if not self.is_interactive():
            return self._deny(request, reason="interactive CLI approval requires a TTY")

        choice = self._ask(request)
        return self._decision(request, choice)

    async def resolve_async(self, request: ApprovalRequest) -> ApprovalDecision:
        """Resolve native adapter approvals inside their active event loop."""
        key = (request.tool_name, request.risk)
        if key in self._always_allowed:
            return ApprovalDecision.allow(reason=_ALWAYS)
        if not self.is_interactive():
            return self._deny(request, reason="interactive CLI approval requires a TTY")

        choice = await self._ask_async(request)
        return self._decision(request, choice)

    def restore(self, request: ApprovalRequest, decision: ApprovalDecision) -> None:
        """A durable run answered this call from its record (#119): keep an answer that allowed
        the tool for the rest of the run, as asking did."""
        if decision.decision == "allow" and decision.reason == _ALWAYS:
            self._always_allowed.add((request.tool_name, request.risk))

    def _decision(
        self,
        request: ApprovalRequest,
        choice: CliApprovalChoice | None,
    ) -> ApprovalDecision:
        if choice == "allow":
            return ApprovalDecision.allow(reason="approved once in CLI")
        if choice == "always":
            self._always_allowed.add((request.tool_name, request.risk))
            return ApprovalDecision.allow(reason=_ALWAYS)
        if choice is None:
            raise ApprovalCancelled(f"Approval cancelled for tool {request.tool_name!r}")
        return self._deny(request, reason="denied in CLI")

    def _deny(self, request: ApprovalRequest, *, reason: str) -> ApprovalDecision:
        self.notify(f"Tool call denied: {request.tool_name!r} ({reason})")
        return ApprovalDecision.deny(reason=reason)

    def _ask(self, request: ApprovalRequest) -> CliApprovalChoice | None:
        if self.prompt is not None:
            choice = self.prompt(request)
            if inspect.isawaitable(choice):
                if inspect.iscoroutine(choice):
                    choice.close()
                raise RuntimeError("async CLI approval prompts require an async adapter")
            return _as_choice(choice)

        import questionary

        message = f"Allow {request.risk.replace('_', ' ')} tool '{request.tool_name}'?"
        try:
            choice = questionary.select(
                message,
                choices=[
                    questionary.Choice("Deny", value="deny"),
                    questionary.Choice("Allow once", value="allow"),
                    questionary.Choice("Allow always for this run", value="always"),
                ],
            ).ask()
        except (EOFError, KeyboardInterrupt) as exc:
            raise ApprovalCancelled(f"Approval cancelled for tool {request.tool_name!r}") from exc
        return _as_choice(choice)

    async def _ask_async(self, request: ApprovalRequest) -> CliApprovalChoice | None:
        if self.prompt is not None:
            choice = self.prompt(request)
            if inspect.isawaitable(choice):
                choice = await choice
            return _as_choice(choice)

        import questionary

        message = f"Allow {request.risk.replace('_', ' ')} tool '{request.tool_name}'?"
        try:
            choice = await questionary.select(
                message,
                choices=[
                    questionary.Choice("Deny", value="deny"),
                    questionary.Choice("Allow once", value="allow"),
                    questionary.Choice("Allow always for this run", value="always"),
                ],
            ).ask_async()
        except (EOFError, KeyboardInterrupt) as exc:
            raise ApprovalCancelled(f"Approval cancelled for tool {request.tool_name!r}") from exc
        return _as_choice(choice)


def _as_choice(value: object) -> CliApprovalChoice | None:
    if value == "allow":
        return "allow"
    if value == "deny":
        return "deny"
    if value == "always":
        return "always"
    return None
