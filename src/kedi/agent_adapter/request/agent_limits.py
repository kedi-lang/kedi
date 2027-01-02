"""What one run of an agent may use when nobody says."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.usage import RunUsage, UsageLimits

from kedi.run_budget import has_written_limit

_DEFAULT_REQUESTS = 50


class AgentRequestLimitExceeded(UsageLimitExceeded):
    """One run of an agent made as many requests as it may where the program set no limit."""

    _HINT = "`request_limit` in `> budget:` sets another limit"


class AgentToolCallLimitExceeded(UsageLimitExceeded):
    """One run of an agent made as many tool calls as it may where the program set no limit."""

    _HINT = "`tool_attempt_limit` in `> budget:` sets another limit"


@dataclass(repr=False, kw_only=True)
class AgentCallLimits(UsageLimits):
    """The limits of an agent's run for which nobody gave any."""

    def check_before_request(self, usage: RunUsage) -> None:
        most = self.request_limit
        if most is not None and usage.requests >= most:
            raise AgentRequestLimitExceeded(f"One agent call may make {most} model requests")
        super().check_before_request(usage)

    def check_before_tool_call(self, projected_usage: RunUsage) -> None:
        most = self.tool_calls_limit
        if most is not None and projected_usage.tool_calls > most:
            raise AgentToolCallLimitExceeded(f"One agent call may make {most} tool calls")


def agent_call_limits() -> UsageLimits:
    return AgentCallLimits(
        request_limit=None if has_written_limit("request") else _DEFAULT_REQUESTS
    )
