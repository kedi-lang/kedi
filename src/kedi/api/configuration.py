from __future__ import annotations

import inspect
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import (
    Any,
    Callable,
    Literal,
    cast,
)

from kedi.agent_adapter import (
    AdapterCapability,
    AgentAdapter,
    AgentAdapterKind,
    ConversationState,
)
from kedi.agent_adapter.adapters.lazy import LazyAdapter
from kedi.agent_adapter.approvals.policy import (
    ApprovalHandler,
    ApprovalMode,
    ApprovalPolicy,
)
from kedi.agent_adapter.registry import (
    adapter_capabilities,
    adapter_factory,
    build_adapter,
    known_adapter_shortnames,
)
from kedi.agent_profile import (
    AgentProfile,
    CallMode,
    HookInput,
    HookSettings,
    McpServerSpec,
    SkillsSettings,
    normalize_hook_settings,
)
from kedi.api.registration import _coerce_approval, _tool_mapping
from kedi.api.state import (
    _DEFAULT_CONFIG,
    _UNSET,
    AdapterLike,
    AgentName,
    FrameworkAdapterName,
    _APIConfig,
    _config_var,
)
from kedi.artifacts import ArtifactPolicyInput, normalize_artifact_policy
from kedi.effort import EffortValue
from kedi.errors import KediExecutionError
from kedi.utils import is_integer, load_project_dotenv


def _execution_engine(config: _APIConfig) -> Any:
    from kedi.core.engines import _default_engine, shared_thread_engine
    from kedi.engine import SequentialEngine

    if config.parallel is False:
        return SequentialEngine()
    if config.parallel is True:
        return shared_thread_engine(max_workers=config.max_workers)
    return _default_engine(max_workers=config.max_workers)


def _agent_profile_overrides(
    *,
    model: str | None | object,
    adapter_kind: AgentAdapterKind | None,
    adapter_shortname: str | None,
    mode: CallMode | None,
    system: str | None,
    effort: EffortValue | None,
    settings: Mapping[str, Any] | None,
    requires: Sequence[AdapterCapability],
    tools: Sequence[Callable[..., Any]],
    mcp_servers: Sequence[McpServerSpec],
    approval_policy: ApprovalPolicy | ApprovalMode | ApprovalHandler | None,
    hooks: HookSettings | HookInput,
    skills: SkillsSettings | bool | None,
    artifacts: ArtifactPolicyInput,
) -> tuple[dict[str, Callable[..., Any]], AgentProfile]:
    tool_map = _tool_mapping(tools)
    hook_settings = normalize_hook_settings(hooks)
    return tool_map, AgentProfile(
        model=None if model is _UNSET else cast(str | None, model),
        adapter_kind=adapter_kind,
        adapter_shortname=adapter_shortname,
        mode=mode,
        effort=effort,
        system=system,
        settings=dict(settings or {}),
        requirements=tuple(requires),
        tools=tuple(tool_map),
        mcp_servers=tuple(mcp_servers),
        approval=_coerce_approval(approval_policy),
        hooks=hook_settings,
        _hook_enforcement=hook_settings,
        skills=skills,
        artifacts=normalize_artifact_policy(artifacts),
    )


Selection = tuple[str, AgentAdapterKind, "AdapterLike | None", CallMode]


_REQUEST_METHODS = ("invoke_sync", "produce_sync", "invoke", "produce")


def _check_request_methods(value: object, parameter: str) -> None:
    """An adapter instance serves at least one kind of request.

    Raw text uses ``invoke_sync``/``invoke``; templates and typed output use
    ``produce_sync``/``produce``; direct mode (``adapter=``) can also use ``direct_sync``.
    One request method that may be callable is enough: a method a request does not need may
    be missing or a placeholder. Nothing is called or read here; a descriptor (a property, a
    slot, a ``partialmethod``) is judged when a request uses it.
    """

    from kedi.agent_adapter.meta import implements_method

    names = (*_REQUEST_METHODS, "direct_sync") if parameter == "adapter" else _REQUEST_METHODS
    if not any(implements_method(value, name) and _may_be_callable(value, name) for name in names):
        raise TypeError(f"{parameter} instances must implement one of {', '.join(names)}")


_FORWARDED = object()


def _may_be_callable(value: object, name: str) -> bool:
    if type(value).__getattribute__ is not object.__getattribute__:
        return True  # a forwarding proxy decides on access, which selection never makes
    member = inspect.getattr_static(value, name, _FORWARDED)
    if member is _FORWARDED or hasattr(type(member), "__get__"):
        return True  # forwarded, a function, or a descriptor whose value appears on binding
    return callable(member)


def _selection_metadata(
    value: str | AdapterLike,
    *,
    parameter: Literal["adapter", "agent"],
) -> Selection:
    """``adapter=`` selects direct mode and takes a framework; ``agent=`` selects agent mode
    and takes a framework or a harness (#172)."""
    mode: CallMode = "agent" if parameter == "agent" else "direct"
    if isinstance(value, str):
        if value == "rpc":
            # A bridge is a process Kedi launches from the program's own `command:` (K18).
            raise ValueError(
                "A JSON-RPC bridge has no name to select it by from Python: pass a "
                "JsonRpcAdapter(command) instance, or select it in Kedi source with "
                "`> agent: rpc:` and an indented `command:` field. A program that already "
                f'does needs no {parameter}="rpc".'
            )
        try:
            factory = adapter_factory(value)
        except KediExecutionError as exc:
            known = ", ".join(
                name
                for name in known_adapter_shortnames()
                if name != "rpc"
                and (parameter == "agent" or adapter_factory(name).kind == "agent-framework")
            )
            raise ValueError(f"unknown {parameter} {value!r}; expected one of: {known}") from exc
        shortname, kind, instance = value, factory.kind, None
    else:
        kind = getattr(value, "kind", None)
        shortname = getattr(value, "shortname", None)
        if kind not in ("agent-framework", "agent-harness") or not isinstance(shortname, str):
            raise TypeError(
                f"{parameter} instances must implement AgentAdapter and define kind and shortname"
            )
        _check_request_methods(value, parameter)
        instance = value
    if parameter == "adapter" and kind == "agent-harness":
        raise ValueError(
            f"{shortname!r} is an agent harness, which runs in agent mode: pass it as agent=, "
            "not adapter="
        )
    return shortname, kind, instance, mode


def _resolve_selection(
    *,
    adapter: FrameworkAdapterName | AdapterLike | object,
    agent: AgentName | AdapterLike | object,
) -> Selection | None:
    if adapter is not _UNSET and agent is not _UNSET:
        raise ValueError("adapter and agent are mutually exclusive")
    if agent is not _UNSET:
        return _selection_metadata(cast(str | AdapterLike, agent), parameter="agent")
    if adapter is not _UNSET:
        return _selection_metadata(cast(str | AdapterLike, adapter), parameter="adapter")
    return None


def runtime_selection(
    adapter: AdapterLike, mode: CallMode | None
) -> tuple[AdapterLike | None, AdapterLike | None]:
    """The runtime's ``(adapter, agent)`` arguments that run ``adapter`` in ``mode``."""
    return (None, adapter) if mode == "agent" else (adapter, None)


def _lazy_adapter(
    shortname: str,
    model: str | None,
    adapter_kwargs: Mapping[str, Any],
) -> LazyAdapter:
    metadata = adapter_factory(shortname)

    def factory() -> AgentAdapter[Any]:
        options = dict(adapter_kwargs)
        if shortname == "pydantic":
            # The program's lexical model may replace this unused default.
            options.setdefault("defer_model_check", True)
        return build_adapter(shortname, model, **options)

    return LazyAdapter(
        factory,
        kind=metadata.kind,
        shortname=metadata.shortname,
        model=model,
        capabilities=adapter_capabilities(shortname),
    )


def _build_config(
    *,
    base: _APIConfig | None,
    load_env: bool,
    model: str | None | object,
    adapter: FrameworkAdapterName | AdapterLike | object,
    agent: AgentName | AdapterLike | object,
    system: str | None,
    effort: EffortValue | None,
    settings: Mapping[str, Any] | None,
    tools: Sequence[Callable[..., Any]],
    env: Mapping[str, Any] | None,
    mcp_servers: Sequence[McpServerSpec],
    approval: ApprovalPolicy | ApprovalMode | ApprovalHandler | None,
    hooks: HookSettings | HookInput,
    skills: SkillsSettings | bool | None,
    artifacts: ArtifactPolicyInput,
    conversation: ConversationState | None | object,
    adapter_kwargs: Mapping[str, Any],
    parallel: bool | None = None,
    max_workers: int | None = None,
    loop_iteration_limit: int | None = None,
) -> _APIConfig:
    if load_env:
        load_project_dotenv()

    base_parallel = None if base is None else base.parallel
    base_max_workers = 8 if base is None else base.max_workers
    resolved_parallel = base_parallel if parallel is None else parallel
    resolved_max_workers = base_max_workers if max_workers is None else max_workers
    base_loop_iteration_limit = 10_000 if base is None else base.loop_iteration_limit
    resolved_loop_iteration_limit = (
        base_loop_iteration_limit if loop_iteration_limit is None else loop_iteration_limit
    )
    if not is_integer(resolved_max_workers) or resolved_max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    if not is_integer(resolved_loop_iteration_limit) or resolved_loop_iteration_limit <= 0:
        raise ValueError("loop_iteration_limit must be a positive integer")
    base_conversation = None if base is None else base.conversation
    resolved_conversation = (
        base_conversation
        if conversation is _UNSET
        else cast(ConversationState | None, conversation)
    )

    selection = _resolve_selection(adapter=adapter, agent=agent)
    selection_is_explicit = selection is not None

    if base is None:
        if selection is None:
            env_adapter = os.getenv("KEDI_ADAPTER")
            env_agent = os.getenv("KEDI_AGENT")
            if env_adapter and env_agent:
                raise ValueError("KEDI_ADAPTER and KEDI_AGENT are mutually exclusive")
            selection = _resolve_selection(
                adapter=cast(FrameworkAdapterName, env_adapter or "pydantic")
                if not env_agent
                else _UNSET,
                agent=cast(AgentName, env_agent) if env_agent else _UNSET,
            )
        assert selection is not None
        model_default = (os.getenv("KEDI_ADAPTER_MODEL") or None) if model is _UNSET else model
        base_profile = AgentProfile.empty()
        base_tools: Mapping[str, Callable[..., Any]] = {}
        base_env: Mapping[str, Any] = {}
        base_adapter_kwargs: Mapping[str, Any] = {}
    else:
        if selection is None:
            selection = (base.adapter_shortname, base.adapter_kind, base.adapter, base.mode)
        model_default = base.model if model is _UNSET else model
        base_profile = base.profile
        base_tools = base.tools
        base_env = base.env
        base_adapter_kwargs = base.adapter_kwargs

    shortname, kind, selected_instance, mode = selection
    same_selection = (
        base is not None and shortname == base.adapter_shortname and kind == base.adapter_kind
    )
    inherited_kwargs = base_adapter_kwargs if not selection_is_explicit or same_selection else {}
    merged_kwargs = {**dict(inherited_kwargs), **dict(adapter_kwargs)}
    if selected_instance is None:
        adapter_obj: AdapterLike | None = _lazy_adapter(
            shortname,
            cast(str | None, model_default),
            merged_kwargs,
        )
    else:
        adapter_obj = selected_instance

    tool_map = {**dict(base_tools), **_tool_mapping(tools)}
    merged_env = {**dict(base_env), **dict(env or {})}
    hook_settings = normalize_hook_settings(hooks)
    profile_patch = AgentProfile(
        model=cast(str | None, model_default),
        adapter_kind=kind,
        adapter_shortname=shortname,
        mode=mode,
        effort=effort,
        system=system,
        settings=dict(settings or {}),
        tools=tuple(_tool_mapping(tools)),
        mcp_servers=tuple(mcp_servers),
        approval=_coerce_approval(approval),
        hooks=hook_settings,
        _hook_enforcement=hook_settings,
        skills=skills,
        artifacts=normalize_artifact_policy(artifacts),
    )
    profile = base_profile.merge(profile_patch)
    if model is None or (
        selection_is_explicit and selected_instance is not None and model is _UNSET
    ):
        # An explicit model=None clears the model. A configured model, or KEDI_ADAPTER_MODEL,
        # is for the adapters Kedi builds: a newly supplied instance keeps its own model
        # unless this call names one. The model stays configured for adapters built later.
        profile = replace(profile, model=None, package_model=None)
    elif selected_instance is not None and model is _UNSET:
        # An inherited instance keeps the model its scope chose, whatever else this scope changes.
        profile = replace(
            profile, model=base_profile.model, package_model=base_profile.package_model
        )
    return _APIConfig(
        adapter=adapter_obj,
        adapter_kind=kind,
        adapter_shortname=shortname,
        mode=mode,
        model=cast(str | None, model_default),
        adapter_kwargs=merged_kwargs,
        profile=profile,
        tools=tool_map,
        env=merged_env,
        conversation=resolved_conversation,
        parallel=resolved_parallel,
        max_workers=resolved_max_workers,
        loop_iteration_limit=resolved_loop_iteration_limit,
    )


def _build_adapter(config: _APIConfig) -> AdapterLike:
    if config.adapter is None:
        return _lazy_adapter(config.adapter_shortname, config.model, config.adapter_kwargs)
    return config.adapter


def configure(
    *,
    model: str | None | object = _UNSET,
    adapter: FrameworkAdapterName | AdapterLike | object = _UNSET,
    agent: AgentName | AdapterLike | object = _UNSET,
    system: str | None = None,
    effort: EffortValue | None = None,
    settings: Mapping[str, Any] | None = None,
    tools: Sequence[Callable[..., Any]] = (),
    env: Mapping[str, Any] | None = None,
    mcp_servers: Sequence[McpServerSpec] = (),
    approval: ApprovalPolicy | ApprovalMode | ApprovalHandler | None = None,
    hooks: HookSettings | HookInput = None,
    skills: SkillsSettings | bool | None = None,
    artifacts: ArtifactPolicyInput = None,
    conversation: ConversationState | None | object = _UNSET,
    parallel: bool | None = None,
    max_workers: int | None = None,
    loop_iteration_limit: int | None = None,
    **adapter_kwargs: Any,
) -> None:
    """Set the default Python API configuration for the current context.

    Independent template calls run concurrently by default (promise pipelining).
    ``parallel=False`` selects sequential execution; ``max_workers`` bounds the shared pool.
    """
    _config_var.set(
        _build_config(
            base=None,
            load_env=True,
            model=model,
            adapter=adapter,
            agent=agent,
            system=system,
            effort=effort,
            settings=settings,
            tools=tools,
            env=env,
            mcp_servers=mcp_servers,
            approval=approval,
            hooks=hooks,
            skills=skills,
            artifacts=artifacts,
            conversation=conversation,
            adapter_kwargs=adapter_kwargs,
            parallel=parallel,
            max_workers=max_workers,
            loop_iteration_limit=loop_iteration_limit,
        )
    )


def reset_config() -> None:
    _config_var.set(_DEFAULT_CONFIG)
