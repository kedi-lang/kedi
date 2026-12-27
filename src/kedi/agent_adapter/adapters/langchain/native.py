"""LangChain middleware that a Kedi capability wraps (#501).

The middleware goes around Kedi's own, so a tool call it changes or repeats passes Kedi's
approval, hooks and budget each time. Kedi offers its tools itself, next to the profile's.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware import AgentMiddleware
from pydantic_ai.exceptions import UsageLimitExceeded

from kedi.agent_adapter.run_ending import RUN_ENDING_ERRORS
from kedi.agent_profile import AgentProfile
from kedi.agent_profile.capabilities import CapabilityToolPolicy, capability_native_policy
from kedi.agent_profile.native import NATIVE_CAPABILITY_KEY, common_policy
from kedi.errors import KediExecutionError

if TYPE_CHECKING:
    from .adapter import LangChainAdapter


def native_tools(profile: AgentProfile) -> list[Any]:
    """The tools of the wrapped middleware, each with the capability it came from."""

    return [
        tool.model_copy(
            update={"metadata": {**(tool.metadata or {}), NATIVE_CAPABILITY_KEY: native.identity}}
        )
        for native in profile.native_capabilities
        for tool in getattr(native.for_framework("langchain"), "tools", None) or ()
    ]


def native_middleware(adapter: LangChainAdapter) -> tuple[list[Any], list[Any]]:
    """The wrapped middleware, which goes outside Kedi's own, and the check that goes inside."""

    natives = adapter.active_profile.native_capabilities
    if not natives:
        return [], []
    return (
        [
            *(_without_tools(native.for_framework("langchain")) for native in natives),
            _FinalErrors(),
        ],
        [_ProviderToolCheck(adapter)],
    )


_HIDDEN = property(lambda _self: [])


def _without_tools(middleware: Any) -> Any:
    """The same object, with the same state, whose tools ``create_agent`` does not see."""

    if not getattr(middleware, "tools", None):
        return middleware
    kind = type(middleware)
    view = object.__new__(type(kind.__name__, (kind,), {"tools": _HIDDEN}))
    view.__dict__ = middleware.__dict__
    return view


def show_tools(middleware: Sequence[Any]) -> None:
    """Let the object's own hooks see its tools, once the agent is built."""

    for view in middleware:
        kind = type(view)
        if vars(kind).get("tools") is _HIDDEN:
            del kind.tools


def added_tool_policy(profile: AgentProfile, name: str) -> CapabilityToolPolicy | None:
    """The rule of a tool that a wrapped middleware added while the agent ran."""

    natives = (native.identity for native in profile.native_capabilities)
    return common_policy(profile, natives, name)


def refuse_early_end(result: Any, profile: AgentProfile, *, structured: bool) -> None:
    """A middleware can end the agent; without a typed answer or a person to ask, say so."""

    if not profile.native_capabilities or not isinstance(result, dict):
        return
    names = ", ".join(repr(native.name) for native in profile.native_capabilities)
    if result.get("__interrupt__"):
        raise KediExecutionError(
            f"A LangChain middleware of {names} paused the agent for a person, which Kedi cannot "
            "resume; use `> approval:` instead"
        )
    if structured and result.get("structured_response") is None:
        raise KediExecutionError(
            f"A LangChain middleware of {names} ended the agent before its typed answer"
        )


class _ProviderToolCheck(AgentMiddleware[Any, Any, Any]):
    """A tool the provider runs has no call Kedi could ask about."""

    def __init__(self, adapter: LangChainAdapter) -> None:
        super().__init__()
        profile = adapter.active_profile
        self._policies = [*adapter._approval_ceiling_var.get()]
        # Which middleware added the tool is not known, so the rule of each has to allow it.
        for native in profile.native_capabilities:
            owner = capability_native_policy(profile, native.identity)
            own = None if owner is None else owner.approval
            self._policies.append(profile.approval if own is None else own)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        names = [
            str(tool.get("type") or tool.get("name"))
            for tool in request.tools
            if isinstance(tool, Mapping) and not tool.keys() & {"function", "input_schema"}
        ]
        if names and any(
            policy is None or policy.mode != "allow" or policy.handler is not None
            for policy in self._policies
        ):
            raise KediExecutionError(
                f"The model provider runs {', '.join(names)} itself, so Kedi has no call to ask "
                "about; it needs `> approval: allow`"
            )
        return await handler(request)


_final_errors: ContextVar[list[BaseException] | None] = ContextVar(
    "kedi_langchain_final_errors", default=None
)


@contextmanager
def final_error_scope() -> Generator[None]:
    """End the run with the final error a wrapped middleware turned into an answer."""

    errors: list[BaseException] = []
    token = _final_errors.set(errors)
    try:
        yield
    finally:
        _final_errors.reset(token)
    if errors:
        raise errors[0]


class _FinalErrors(AgentMiddleware[Any, Any, Any]):
    """What ends a run (a spent budget, a failed approval or hook) ends it also when a wrapped
    middleware would repeat the call or turn the error into an answer."""

    async def _keep(self, request: Any, handler: Any, *final: type[Exception]) -> Any:
        errors = _final_errors.get()
        assert errors is not None
        if errors:
            raise errors[0]
        try:
            return await handler(request)
        except (*RUN_ENDING_ERRORS, UsageLimitExceeded, *final) as error:
            errors.append(error)
            raise

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        # Kedi's own refusal of a request does not change when it is repeated.
        return await self._keep(request, handler, KediExecutionError)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        return await self._keep(request, handler)
