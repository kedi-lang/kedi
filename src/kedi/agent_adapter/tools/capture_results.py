"""The results an agent-mode model call's `@` captures bind (#172).

In agent mode the agent calls its tools as usual and their results return to the model; an
``[x @tool]`` capture then holds the result of the last call to that tool in the model call.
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

from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.errors import KediExecutionError


def procedure_name(tool: ToolSpec) -> str:
    """The name an `@` capture uses: the procedure's, which ``> tool: name`` may not be."""
    return tool.proc.name if tool.proc is not None else tool.name


@dataclass
class ToolResults:
    # Procedure name -> (call order, result) of its last finished call.
    last: dict[str, tuple[int, Any]] = field(default_factory=dict)
    _order: count[int] = field(default_factory=count)

    def note(self, procedure: str, result: Any) -> None:
        self.last[procedure] = (next(self._order), result)

    def result(self, capture: str, procedures: Sequence[str]) -> Any:
        """The result of the last call to any of ``procedures``; an error if none ran."""
        calls = [self.last[name] for name in procedures if name in self.last]
        if not calls:
            raise KediExecutionError(
                f"[{capture} {' | '.join('@' + name for name in procedures)}] has no value: the "
                f"agent did not call {' or '.join(procedures)} in this call"
            )
        return max(calls, key=lambda call: call[0])[1]


def recorded_tools(
    tools: Sequence[ToolSpec], captures: Mapping[str, Sequence[str]], results: ToolResults
) -> tuple[ToolSpec, ...]:
    """``tools`` with each captured procedure noting its results in ``results``, and required
    before the answer: a turn that ends before the tool returned gets a correction, and then
    the call fails. The tools of an `@a | @b` capture form one group, which one call satisfies.
    """

    from kedi.agent_adapter.tools.execution import with_required_before_output

    group_of = {
        name: capture for capture, names in captures.items() if len(names) > 1 for name in names
    }
    watched = {name for names in captures.values() for name in names}

    def recorded(tool: ToolSpec) -> ToolSpec:
        name = procedure_name(tool)
        if name not in watched:
            return tool
        fn = tool.fn
        if inspect.iscoroutinefunction(fn):

            @wraps(fn)
            async def noting_async(**arguments: Any) -> Any:
                result = await fn(**arguments)
                results.note(name, result)
                return result

            noting: Callable[..., Any] = noting_async
        else:

            @wraps(fn)
            def noting_sync(**arguments: Any) -> Any:
                result = fn(**arguments)
                results.note(name, result)
                return result

            noting = noting_sync
        metadata = {**(tool.metadata or {}), "required_before_output": True}
        if name in group_of:
            metadata["required_group"] = f"capture:{group_of[name]}"
        # Wrapped here, before any adapter registers it, so every adapter tracks the call.
        return with_required_before_output(replace(tool, fn=noting, metadata=metadata))

    return tuple(recorded(tool) for tool in tools)
