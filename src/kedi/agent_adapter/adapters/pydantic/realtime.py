"""Realtime sessions on Pydantic AI (#248): ``> session`` with a realtime model.

A session with a realtime model opens one Pydantic AI ``RealtimeSession`` for its whole life.
The session gets what an agent run of the profile gets: Kedi's tools, with their approvals and
hooks, which Pydantic AI's session runs through the same tool manager as an agent run, and the
profile's instructions. Pydantic AI's realtime session runs no agent graph, so features that
ride on it (typed ``> output:``, code mode, history processing and compaction, model fallback)
are not part of a session.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast, get_args

if TYPE_CHECKING:
    from pydantic_ai.realtime import RealtimeSession
    from pydantic_ai.usage import RunUsage

    from .adapter import PydanticAdapter


def is_realtime_model(name: str) -> bool:
    """Whether ``name`` (a ``> model:``, ``openai/gpt-realtime`` say) names a model Pydantic AI
    knows as a realtime model."""

    from pydantic_ai.realtime import KnownRealtimeModelName

    from .speech import _REALTIME_PROVIDERS

    provider, _, model = name.replace("/", ":", 1).partition(":")
    # As realtime_model() resolves it: google-gla/... is a Google model.
    provider = _REALTIME_PROVIDERS.get(provider, provider)
    return f"{provider}:{model}" in get_args(KnownRealtimeModelName.__value__)


@asynccontextmanager
async def open_realtime_session(
    adapter: PydanticAdapter[Any, Any], *, voice: str | None
) -> AsyncGenerator[tuple[RealtimeSession, RunUsage, Callable[[str], Awaitable[str]]]]:
    """Open a realtime session with the active profile. It comes with the usage it accumulates
    and the function each turn's input goes through: the ``user_prompt_submit`` hooks."""

    from pydantic_ai import Agent
    from pydantic_ai.usage import RunUsage

    from kedi.agent_adapter.hooks.boundary import session_hook_run
    from kedi.agent_adapter.request.context import tool_media_scope
    from kedi.agent_adapter.subagents.attempts import delegation_scope

    from .budget import ModelAdmissionCapability
    from .capabilities import _KediEmptyToolResultCapability
    from .history_processing import PydanticHistoryProcessingCapability
    from .request_retry import RequestRetryCapability
    from .speech import _voice_settings, realtime_model

    # These act on model requests, and a realtime session makes none: the session admits each
    # reply to the run budget itself, and keeps no history to process.
    request_only = (
        ModelAdmissionCapability,
        RequestRetryCapability,
        PydanticHistoryProcessingCapability,
        _KediEmptyToolResultCapability,
    )

    tool_specs = adapter._tool_specs_for_run({})
    run_kwargs = adapter._run_kwargs({}, tool_specs=tool_specs)
    run_kwargs.update(adapter._profile_override_kwargs(adapter.active_profile))
    model = realtime_model(cast("Any", run_kwargs.get("model") or adapter.model))
    capabilities = [
        capability
        for capability in cast("Any", run_kwargs.get("capabilities") or ())
        if not isinstance(capability, request_only)
    ]
    usage = RunUsage()
    with (
        adapter._run_tool_spec_scope(tool_specs),
        delegation_scope(adapter._subagent_failure_policy),
        tool_media_scope(),
    ):
        bound = Agent.realtime(
            adapter,
            model,
            deps=run_kwargs.get("deps"),
            model_settings=_voice_settings(model, voice),
            instructions=cast("Any", run_kwargs.get("instructions")),
            toolsets=cast("Any", run_kwargs.get("toolsets")),
            capabilities=capabilities,
            usage=usage,
            usage_limits=cast("Any", run_kwargs.get("usage_limits")),
        )
        async with session_hook_run(adapter) as submitted, bound.session() as session:
            yield session, usage, submitted
