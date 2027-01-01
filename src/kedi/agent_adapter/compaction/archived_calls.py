"""How the note in front of an archived transcript names the tool calls in it."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..tools.execution import arguments_target_secret_file, tool_call_risk
from ..tools.specs import ToolSpec

_TEXT_CHARS = 80
_ARGUMENTS_CHARS = 240
_NAMED_CALLS = 40

ToolScope = Callable[[], Sequence[ToolSpec]]


@dataclass(frozen=True, slots=True)
class ArchivedCall:
    """A completed tool call of the archived transcript, as the model made it."""

    name: str
    arguments: Mapping[str, Any]
    status: str


def call_outcomes(calls: Sequence[ArchivedCall], tools: Sequence[ToolSpec]) -> tuple[str, ...]:
    """A line for each distinct call with how it ended, so the model does not make it again.

    Long arguments are shortened, and those of a ``sensitive`` call are left out. Of a long list
    the newest calls keep their arguments, and the ones before them are counted by tool.
    """

    counts: dict[tuple[str, str], Counter[str]] = {}
    for call in calls:
        line = (call.name, _arguments(call, tools))
        counts.setdefault(line, Counter())[call.status] += 1
    lines = list(counts.items())
    earlier: dict[str, Counter[str]] = {}
    for (name, _), statuses in lines[:-_NAMED_CALLS]:
        earlier.setdefault(name, Counter()).update(statuses)
    return tuple(
        _line(name, statuses)
        for name, statuses in (
            *((f"{name} (earlier calls)", statuses) for name, statuses in earlier.items()),
            *(
                (f"{name} {arguments}".rstrip(), statuses)
                for (name, arguments), statuses in lines[-_NAMED_CALLS:]
            ),
        )
    )


def _line(name: str, statuses: Counter[str]) -> str:
    ended = ", ".join(f"{status}={count}" for status, count in sorted(statuses.items()))
    return f"{name}: calls={statuses.total()}; {ended}"


def _arguments(call: ArchivedCall, tools: Sequence[ToolSpec]) -> str:
    if not call.arguments or _is_sensitive(call, tools):
        return ""
    return _cut(
        json.dumps(
            _shortened(call.arguments), ensure_ascii=False, separators=(",", ":"), default=str
        ),
        _ARGUMENTS_CHARS,
    )


def _is_sensitive(call: ArchivedCall, tools: Sequence[ToolSpec]) -> bool:
    if arguments_target_secret_file(call.arguments):
        return True
    # Code names the tools it calls, so a cell that names a sensitive one holds its arguments.
    written = json.dumps(call.arguments, ensure_ascii=False, default=str)
    for tool in tools:
        if tool.name == call.name:
            try:
                return tool_call_risk(tool, call.arguments) == "sensitive"
            except Exception:  # noqa: BLE001 - the tool's own code, on arguments it refused
                return True
        if tool.risk == "sensitive" and tool.name in written:
            return True
    return False


def _shortened(value: Any) -> Any:
    if isinstance(value, str):
        return _cut(value, _TEXT_CHARS)
    if isinstance(value, Mapping):
        return {key: _shortened(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_shortened(item) for item in value]
    return value


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]}…"
