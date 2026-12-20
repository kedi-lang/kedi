"""Private seam for durable execution (#119).

Not public API: the durability contract is not decided, and this module may change or go away.
A package installs one hook with :func:`_install`. While it is installed:

- every model request (direct and agent mode, Pydantic AI and LangChain, and a decision model's
  ``decide``) is handed to the hook with ``send``, which sends it; the hook returns the response,
  sent or replayed. The hook sits inside Kedi's admission and usage reporting, so a replayed
  request is admitted and counted like a sent one;
- every tool call is handed to the hook the same way: an agent run's, and the ``@`` calls a
  direct-mode answer asks for;
- ``KediRuntime.run_main`` reports its start and end, and requests and tool calls carry the
  running program's trace frames, which name the Kedi statement that made them.

With no hook installed, every call site goes straight to ``send``.

Request paths (the ``admit_run_operation("request")`` sites) and where each stands:

- **Through the hook:**
  - direct mode, ``pydantic/direct.py`` and ``langchain/direct.py`` (``_provider_request``);
  - agent mode on Pydantic AI, ``pydantic/budget.py``'s ``BudgetedModel``, which wraps the
    durability ``DurableModel``;
  - agent mode on LangChain, ``langchain/runtime.py``, outside the durability middleware;
  - a decision model's ``decide``, which has no admission.
- **Refused while a hook is installed:** a streamed agent request
  (``DurableModel.request_stream``).
- **Not through the hook,** so a durability package must refuse them: speech
  (``pydantic/speech.py``, two sites, and ``agent_adapter/speech_stream.py``) and realtime
  sessions (``realtime/sessions.py``, two sites).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from kedi.core.runtime import KediRuntime
    from kedi.errors import KediTraceFrame

_Framework = Literal["pydantic", "langchain"]


@dataclass(frozen=True)
class _ModelRequest:
    adapter: _Framework
    mode: Literal["agent", "direct", "decision"]
    frames: tuple[KediTraceFrame, ...]
    payload: dict[str, Any]
    """The framework's own request parts (messages, settings, parameters, or LangChain's request)."""
    streamed: bool = False


@dataclass(frozen=True)
class _ToolCall:
    adapter: _Framework
    mode: Literal["agent", "direct"]
    """``direct``: a direct-mode ``@`` call, whose result is the tool's own value."""
    frames: tuple[KediTraceFrame, ...]
    name: str
    args: Any
    call_id: str | None
    risk: str | None
    """The tool's declared risk: ``read_only``, ``mutating`` or ``sensitive`` (None if unknown)."""


class _Hook(Protocol):
    def run_started(self, runtime: KediRuntime) -> None: ...

    def run_finished(self, runtime: KediRuntime, error: BaseException | None) -> None: ...

    async def model_request(
        self, request: _ModelRequest, send: Callable[[], Awaitable[Any]]
    ) -> Any: ...

    def model_request_sync(self, request: _ModelRequest, send: Callable[[], Any]) -> Any: ...

    async def tool_call(self, call: _ToolCall, send: Callable[[], Awaitable[Any]]) -> Any: ...

    def tool_call_sync(self, call: _ToolCall, send: Callable[[], Any]) -> Any: ...


_hook: _Hook | None = None
_runtimes: list[KediRuntime] = []


def _install(hook: _Hook) -> None:
    global _hook
    _hook = hook


def _uninstall() -> None:
    global _hook
    _hook = None


def _active() -> _Hook | None:
    return _hook


def _frames() -> tuple[KediTraceFrame, ...]:
    """The trace frames of the innermost running program, in the caller's context."""
    return _runtimes[-1].current_trace_frames() if _runtimes else ()


@contextmanager
def _running(runtime: KediRuntime) -> Generator[None, None, None]:
    hook = _hook
    if hook is None:
        yield
        return
    _runtimes.append(runtime)
    error: BaseException | None = None
    try:
        hook.run_started(runtime)
        yield
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            hook.run_finished(runtime, error)
        finally:
            _runtimes.remove(runtime)
