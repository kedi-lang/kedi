"""Invocation-local optimizer state, propagated by Kedi's normal job contexts."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from kedi.groups import current_group_member

if TYPE_CHECKING:
    from kedi.agent_adapter.request.media import MediaSummary

_PREFIXES: ContextVar[Mapping[str, str]] = ContextVar("kedi_candidate_prefixes", default={})
_PREDICTION: ContextVar[tuple[str, dict[str, Any]] | None] = ContextVar(
    "kedi_prediction", default=None
)


@contextmanager
def candidate_scope(
    prefixes: Mapping[str, str], *, prediction: tuple[str, dict[str, Any]] | None = None
) -> Generator[None]:
    """An empty prefix explicitly restores the source template, even over a saved result."""
    token = _PREFIXES.set(dict(prefixes))
    prediction_token = _PREDICTION.set(prediction)
    try:
        yield
    finally:
        _PREDICTION.reset(prediction_token)
        _PREFIXES.reset(token)


def candidate_prefix(locator: str, saved: str | None) -> str | None:
    return _PREFIXES.get().get(locator, saved)


def candidate_prediction() -> dict[str, Any] | None:
    prediction = _PREDICTION.get()
    member = current_group_member()
    if prediction and member and member.group == prediction[0]:
        return prediction[1]
    return None


@dataclass(slots=True)
class SpanCall:
    prompt: str
    media: tuple[MediaSummary, ...]
    output: str | None = None
    error: str | None = None


@dataclass(slots=True)
class SpanTrace:
    locator: str
    model: str | None
    max_tokens: int | None
    calls: list[SpanCall] = field(default_factory=list)


_TRACE: ContextVar[SpanTrace | None] = ContextVar("kedi_span_trace", default=None)


@contextmanager
def span_trace(
    locator: str, *, model: str | None = None, max_tokens: int | None = None
) -> Generator[SpanTrace]:
    """Collect every invocation of the target during one metric evaluation."""
    trace = SpanTrace(locator, model, max_tokens)
    token = _TRACE.set(trace)
    try:
        yield trace
    finally:
        _TRACE.reset(token)


def current_span_trace() -> SpanTrace | None:
    trace = _TRACE.get()
    member = current_group_member()
    return trace if trace and member and trace.locator == member.group else None
