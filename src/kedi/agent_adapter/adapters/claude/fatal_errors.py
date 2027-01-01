"""Errors that end a Claude session: the SDK answers its model with a tool's or a hook's error."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from kedi import _durability
from kedi.agent_adapter.run_ending import RUN_ENDING_ERRORS

_fatal_hook_error: ContextVar[list[Exception] | None] = ContextVar(
    "kedi_claude_fatal_hook_error", default=None
)


@contextmanager
def fatal_hook_errors() -> Generator[Callable[[], None], None, None]:
    errors: list[Exception] = []
    token = _fatal_hook_error.set(errors)

    def check() -> None:
        if errors:
            raise errors[0]

    try:
        try:
            yield check
        except Exception:
            check()
            raise
        else:
            check()
    finally:
        _fatal_hook_error.reset(token)


def stop_session(error: Exception) -> dict[str, Any]:
    errors = _fatal_hook_error.get()
    if errors is None:
        raise error
    if not errors:
        errors.append(error)
    return {
        "continue_": False,
        "stopReason": str(errors[0]),
    }


def record_fatal_error(error: Exception) -> None:
    """End the running session with ``error``, raised by something that is not a hook.

    The SDK answers the model with a tool's exception and goes on. A recorded error stops the
    session at its next hook, and the query raises it. Outside a session nothing is recorded.
    """

    errors = _fatal_hook_error.get()
    if errors is not None and not errors:
        errors.append(error)


def fatal_hook_guard(
    callback: Callable[[Any, str | None, Any], Awaitable[dict[str, Any]]],
) -> Callable[[Any, str | None, Any], Awaitable[dict[str, Any]]]:
    async def guarded(data: Any, call_id: str | None, context: Any) -> dict[str, Any]:
        errors = _fatal_hook_error.get()
        if errors:
            return stop_session(errors[0])
        try:
            answer = await callback(data, call_id, context)
        except RUN_ENDING_ERRORS as exc:
            answer = stop_session(exc)
        except Exception:
            await _durability._unless_stopped()
            raise
        await _durability._unless_stopped()
        return answer

    return guarded
