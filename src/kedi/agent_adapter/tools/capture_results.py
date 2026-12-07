"""The results an agent-mode model call's `@` captures bind (#172).

In agent mode the agent calls its tools as usual and their results return to the model; an
``[x @tool]`` capture then holds the result of the last call to that tool in the model call:
the last one issued, so of two calls in one turn the later one, whichever finishes first.
The call offers its captured tools through :func:`recorded_tools`, whose functions note each
result, so every way an agent runs a tool (a framework's tool loop, CodeMode, a bridge) records
it. A captured tool is required before the answer: a turn that ends without it gets a
correction, as for missing ``submit_outputs`` fields, and then the call fails.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import wraps
from itertools import count
from typing import Any

from kedi.agent_adapter.tools.scope import collect_own_result
from kedi.agent_adapter.tools.specs import ToolSpec


def procedure_name(tool: ToolSpec) -> str:
    """The name an `@` capture uses: the procedure's, which ``> tool: name`` may not be."""
    return tool.proc.name if tool.proc is not None else tool.name


@dataclass
class ToolResults:
    # Procedure name -> (issue order, result) of its last call issued that returned: with two
    # calls in one turn, the later call is the capture's, whichever finishes first.
    last: dict[str, tuple[int, Any]] = field(default_factory=dict)
    _order: count[int] = field(default_factory=count)

    def issue(self) -> int:
        """The order of a call starting now."""
        return next(self._order)

    def note(self, procedure: str, order: int, result: Any) -> None:
        current = self.last.get(procedure)
        if current is None or current[0] < order:
            self.last[procedure] = (order, result)

    def result(self, procedures: Sequence[str]) -> Any:
        """The result of the last call to any of ``procedures``. The call validated its
        required tools first, so one of them returned."""
        return max(
            (self.last[name] for name in procedures if name in self.last), key=lambda call: call[0]
        )[1]


def recorded_tools(
    tools: Sequence[ToolSpec], captures: Mapping[str, Sequence[str]], results: ToolResults
) -> tuple[ToolSpec, ...]:
    """``tools`` with each captured procedure noting its own results in ``results`` (the value it
    returned, not the artifact reference a large one becomes for the model), and required before
    the answer: a turn that ends before the tool returned gets a correction, and then the call
    fails. Each capture is a requirement of its own: an `@a | @b` capture is one group, which one
    call satisfies, and a tool may be in several.
    """

    from kedi.agent_adapter.tools.execution import with_required_before_output

    groups_of: dict[str, list[str]] = {}
    alone: set[str] = set()
    for capture, names in captures.items():
        if len(names) == 1:
            alone.add(names[0])
        else:
            for name in names:
                groups_of.setdefault(name, []).append(f"capture:{capture}")

    def recorded(tool: ToolSpec) -> ToolSpec:
        name = procedure_name(tool)
        if name not in alone and name not in groups_of:
            return tool
        fn = tool.fn

        async def noting_awaited(order: int, result: Any) -> Any:
            # A sync function that returned an awaitable: its value is what the awaitable gives.
            with collect_own_result() as own:
                resolved = await result
            results.note(name, order, own[-1] if own else resolved)
            return resolved

        if inspect.iscoroutinefunction(fn):

            @wraps(fn)
            async def noting_async(**arguments: Any) -> Any:
                order = results.issue()
                with collect_own_result() as own:
                    result = await fn(**arguments)
                results.note(name, order, own[-1] if own else result)
                return result

            noting: Callable[..., Any] = noting_async
        else:

            @wraps(fn)
            def noting_sync(**arguments: Any) -> Any:
                order = results.issue()
                with collect_own_result() as own:
                    result = fn(**arguments)
                if inspect.isawaitable(result):
                    return noting_awaited(order, result)
                results.note(name, order, own[-1] if own else result)
                return result

            noting = noting_sync
        metadata: dict[str, Any] = {**(tool.metadata or {}), "required_before_output": True}
        if name in groups_of:
            metadata["required_groups"] = tuple(groups_of[name])
            metadata["required_alone"] = name in alone
        # Wrapped here, before any adapter registers it, so every adapter tracks the call.
        return with_required_before_output(replace(tool, fn=noting, metadata=metadata))

    return tuple(recorded(tool) for tool in tools)
