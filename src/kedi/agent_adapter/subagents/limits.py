"""Adapter-neutral limits for one child-agent execution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from kedi.run_budget import has_written_limit
from kedi.utils import is_integer

if TYPE_CHECKING:
    from pydantic_ai.usage import UsageLimits

    from .runs import SubagentRun

_DEFAULT_REQUESTS = 8
_DEFAULT_TOOL_CALLS = 16
MAX_SUBAGENT_REQUESTS = 50
MAX_SUBAGENT_TOOL_CALLS = 100
MAX_SUBAGENT_TOKENS = 1_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class SubagentUsageLimits:
    """Per-child adapter limits, separate from model generation settings.

    A Python host's hold next to the program's ``> budget:``. An adapter reads ``None`` where
    no limit is left to it.
    """

    request_limit: int | None = _DEFAULT_REQUESTS
    tool_calls_limit: int | None = _DEFAULT_TOOL_CALLS
    input_tokens_limit: int | None = None
    output_tokens_limit: int | None = None
    total_tokens_limit: int | None = None

    def __post_init__(self) -> None:
        _validate_limit("request_limit", self.request_limit)
        _validate_limit("tool_calls_limit", self.tool_calls_limit)
        for name in ("input_tokens_limit", "output_tokens_limit", "total_tokens_limit"):
            if getattr(self, name) is not None:
                _validate_limit(name, getattr(self, name))

    def capped(self) -> SubagentUsageLimits:
        return SubagentUsageLimits(
            request_limit=_capped(self.request_limit, MAX_SUBAGENT_REQUESTS),
            tool_calls_limit=_capped(self.tool_calls_limit, MAX_SUBAGENT_TOOL_CALLS),
            input_tokens_limit=_capped(self.input_tokens_limit, MAX_SUBAGENT_TOKENS),
            output_tokens_limit=_capped(self.output_tokens_limit, MAX_SUBAGENT_TOKENS),
            total_tokens_limit=_capped(self.total_tokens_limit, MAX_SUBAGENT_TOKENS),
        )

    def to_pydantic(self) -> UsageLimits:
        from pydantic_ai import UsageLimits

        return UsageLimits(
            request_limit=self.request_limit,
            tool_calls_limit=self.tool_calls_limit,
            input_tokens_limit=self.input_tokens_limit,
            output_tokens_limit=self.output_tokens_limit,
            total_tokens_limit=self.total_tokens_limit,
            count_tokens_before_request=(
                self.input_tokens_limit is not None or self.total_tokens_limit is not None
            ),
        )

    def token_limit_names(self) -> tuple[str, ...]:
        names = ("input_tokens_limit", "output_tokens_limit", "total_tokens_limit")
        return tuple(name for name in names if getattr(self, name) is not None)

    def remaining(self, run: SubagentRun) -> SubagentUsageLimits:
        """Physical attempts share a logical task's budget, including aborted requests."""
        return _RemainingSubagentUsageLimits(
            request_limit=_remaining(self.request_limit, run.requests),
            tool_calls_limit=_remaining(self.tool_calls_limit, run.tool_calls),
            input_tokens_limit=_remaining(self.input_tokens_limit, run.input_tokens),
            output_tokens_limit=_remaining(self.output_tokens_limit, run.output_tokens),
            total_tokens_limit=_remaining(self.total_tokens_limit, run.total_tokens),
        )


class _RemainingSubagentUsageLimits(SubagentUsageLimits):
    def __post_init__(self) -> None:
        # User budgets must be positive; an internal remaining budget may be exhausted.
        pass


@dataclass(frozen=True, slots=True, kw_only=True)
class DefaultSubagentLimits(SubagentUsageLimits):
    """Kedi's own limits of one child run, where the host gave none."""

    def __post_init__(self) -> None:
        # None: a `> budget:` in force limits it. Zero: an earlier attempt spent it.
        pass

    def remaining(self, run: SubagentRun) -> SubagentUsageLimits:
        return replace(
            self,
            request_limit=_remaining(self.request_limit, run.requests),
            tool_calls_limit=_remaining(self.tool_calls_limit, run.tool_calls),
        )

    def to_pydantic(self) -> UsageLimits:
        from kedi.agent_adapter.request.agent_limits import AgentCallLimits

        return AgentCallLimits(
            request_limit=self.request_limit, tool_calls_limit=self.tool_calls_limit
        )


def default_subagent_limits() -> DefaultSubagentLimits:
    """For a subagent's run and a served program's turn. A written ``> budget:`` stands in for
    the one it limits."""
    return DefaultSubagentLimits(
        request_limit=None if has_written_limit("request") else _DEFAULT_REQUESTS,
        tool_calls_limit=None if has_written_limit("tool_attempt") else _DEFAULT_TOOL_CALLS,
    )


def _remaining(limit: int | None, used: int) -> int | None:
    return None if limit is None else max(0, limit - used)


def _validate_limit(name: str, value: int | None) -> None:
    if value is None or not is_integer(value) or value < 1:
        raise ValueError(f"{name} must be at least 1")


def _capped(value: int | None, most: int) -> int | None:
    return None if value is None else min(value, most)
