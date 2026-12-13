"""Invocation-local optimizer state, propagated by Kedi's normal job contexts."""

from __future__ import annotations

import re
from collections.abc import Generator, Mapping, Sequence, Set
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from kedi.groups import current_group_member

if TYPE_CHECKING:
    from kedi.agent_adapter.request.media import MediaAttachment, MediaSummary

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


def trace_media(summary: MediaSummary) -> dict[str, object]:
    """The same allowlist applies to input attachments and typed outputs."""
    return {
        "name": summary.name,
        "kind": summary.kind,
        "media_type": summary.media_type,
        "source": summary.source,
        "bytes": summary.size,
    }


def trace_value(value: object, name: str = "output", *, depth: int = 0) -> object:
    """Rebuild a snapshot exclusively from plain values and safe attachment summaries."""
    from dataclasses import fields, is_dataclass
    from datetime import date, datetime, time, timedelta
    from decimal import Decimal
    from uuid import UUID

    from pydantic import BaseModel

    from kedi.agent_adapter.request.media import MediaAttachment
    from kedi.media import as_media
    from kedi.text_form import DEPTH_LIMIT

    if depth > DEPTH_LIMIT:
        return "..."
    if value is None or type(value) in (
        bool,
        int,
        float,
        Decimal,
        date,
        datetime,
        time,
        timedelta,
        UUID,
    ):
        return value
    if isinstance(value, str):
        return str.__str__(value)
    if (media := as_media(value)) is not None:
        attachment = MediaAttachment(name, media)
        remember_media(attachment)
        return trace_media(attachment.summary)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"bytes": len(value)}
    if isinstance(value, BaseModel):
        # Respect hidden fields, but inspect computed values just like stored fields.
        visible = {
            key: getattr(value, key)
            for key, spec in (type(value).model_fields | type(value).model_computed_fields).items()
            if spec.repr
        }
        value = {**visible, **(value.model_extra or {})}
    elif is_dataclass(value) and not isinstance(value, type):
        value = {f.name: getattr(value, f.name) for f in fields(value) if f.repr}
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            safe_key = trace_value(key, depth=depth + 1)
            field = str(safe_key) if isinstance(safe_key, (dict, list)) else safe_key
            result[field] = trace_value(item, str(field), depth=depth + 1)
        return result
    if isinstance(value, (Sequence, Set)):
        return [trace_value(item, name, depth=depth + 1) for item in value]
    return type(value).__name__


def trace_feedback(value: object) -> str:
    """Inspect structured feedback before normalizing it to text for GEPA."""
    return str(trace_value(value, "feedback")) if _TRACE.get() is not None else str(value)


@dataclass(slots=True)
class SpanTrace:
    locator: str
    model: str | None
    max_tokens: int | None
    calls: list[SpanCall] = field(default_factory=list)
    row: tuple[object, ...] = field(default=(), repr=False)
    urls: dict[str, MediaSummary] = field(default_factory=dict, repr=False)


_TRACE: ContextVar[SpanTrace | None] = ContextVar("kedi_span_trace", default=None)


@contextmanager
def span_trace(
    locator: str,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    row: tuple[object, ...] = (),
) -> Generator[SpanTrace]:
    """Collect every invocation of the target during one metric evaluation."""
    trace = SpanTrace(locator, model, max_tokens, row=row)
    token = _TRACE.set(trace)
    try:
        yield trace
    finally:
        _TRACE.reset(token)
        trace.row = ()
        trace.urls.clear()


def remember_media(attachment: MediaAttachment, *, redirected: str = "") -> None:
    """Keep row-local URL identities for diagnostics, separate from the target calls."""
    trace = _TRACE.get()
    if trace is not None and attachment.media.url:
        summary = trace.urls.setdefault(attachment.media.url, attachment.summary)
        if redirected:
            trace.urls[redirected] = summary


def _diagnostic(exc: BaseException) -> str:
    """Find structured validation details before any wrapper formats the input."""
    from pydantic import ValidationError

    from kedi.errors import KediExecutionError

    error: BaseException | None = exc
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, ValidationError):
            return "\n".join(
                f"{'.'.join(map(str, item['loc']))} [{item['type']}]: {item['msg']}"
                for item in error.errors(
                    include_input=False, include_context=False, include_url=False
                )
            )
        if isinstance(error, KediExecutionError) and error.original is not None:
            error = error.original
        else:
            error = error.__cause__ or error.__context__

    # Formatting the exception itself can invoke repr on arbitrary arguments.
    return " ".join(str(trace_value(arg)) for arg in exc.args) or type(exc).__name__


def trace_error(exc: Exception) -> str:
    """Keep download diagnostics useful without sending signed URLs to reflection."""
    trace = _TRACE.get()
    if trace is None:
        return str(exc)

    text = _diagnostic(exc)
    # A metric can fail before it submits a prompt. Inspect the original row
    # only on failure, without putting its values into the reflection record.
    trace_value(trace.row, "row")
    replacements = {}
    for source, media in trace.urls.items():
        summary = str(trace_media(media))
        url, _, fragment = source.partition("#")
        query = url.partition("?")[2]
        for part in (source, url, query, fragment):
            if part:
                replacements[part] = summary
    if not replacements:
        return text

    # Match complete URLs before shorter pieces and never rewrite a replacement.
    pattern = "|".join(map(re.escape, sorted(replacements, key=len, reverse=True)))
    return re.sub(pattern, lambda match: replacements[match.group()], text)


def current_span_trace() -> SpanTrace | None:
    trace = _TRACE.get()
    member = current_group_member()
    return trace if trace and member and trace.locator == member.group else None
