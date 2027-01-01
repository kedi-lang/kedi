from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from kedi.packages.adapters import PackageAdapter, PackageModel

from ..agent_adapter.approvals.policy import ApprovalPolicy
from ..agent_adapter.meta import AdapterCapability, AgentAdapterKind
from ..agent_adapter.requirements import normalize_adapter_requirements
from ..artifacts import ArtifactPolicy
from ..effort import EffortValue
from ..run_budget import RunBudget
from .capabilities import AppliedCapability, merge_capabilities, validate_capability_bindings
from .codemode import CodeModeSettings, normalize_codemode_settings
from .compaction import CompactionSettings
from .connection import A2AConnection
from .guards import GuardSettings
from .history import HistoryProcessingSettings
from .hooks import HookSettings, normalize_hook_settings
from .instructions import CapabilityInstruction, merge_capability_instructions
from .mcp import McpServerSpec
from .native import NativeCapability
from .settings import early_fields_enabled, realtime_setting, tool_reason_enabled
from .skills import SkillsSettings, skills_settings

if TYPE_CHECKING:
    from ..agent_adapter.tools.specs import ToolSpec
    from .definitions import ProfileDefinition

AgentCommand = str | tuple[str, ...]
WorkflowMode = Literal["delegate", "dynamic", "blocking"]
# How a model call runs (#172): ``direct`` is one request (``> adapter:``, the default),
# ``agent`` is an agent loop (``> agent:``), run by a framework or a harness.
CallMode = Literal["direct", "agent"]


@dataclass(frozen=True, kw_only=True)
class AgentProfile:
    """Runtime agent configuration merged incrementally by profile directives."""

    name: str | None = None
    model: str | None = None
    fallback_models: tuple[str, ...] | None = None
    adapter_kind: AgentAdapterKind | None = None
    adapter_shortname: str | None = None
    mode: CallMode | None = None
    # Direct mode's corrections of an answer that does not validate (``> retries:``); none
    # unless set.
    retries: int | None = None
    # A shortname an imported package declares, resolved where the profile was written.
    package_adapter: PackageAdapter | None = None
    # The package model ``model``'s prefix selected where the profile was written.
    package_model: PackageModel | None = None
    agent_command: AgentCommand | None = None
    a2a_connection: A2AConnection | None = None
    effort: EffortValue | None = None
    system: str | None = None
    capability_instructions: tuple[CapabilityInstruction, ...] = ()
    capabilities: tuple[AppliedCapability, ...] = ()
    settings: Mapping[str, Any] = field(default_factory=dict)
    tools: tuple[str, ...] = ()
    # Imported profiles keep their private dependencies here instead of publishing
    # them into the importer's flat procedure/environment namespaces.
    tool_bindings: Mapping[str, ToolSpec] = field(default_factory=dict)
    mcp_servers: tuple[McpServerSpec, ...] = ()
    native_capabilities: tuple[NativeCapability, ...] = ()
    approval: ApprovalPolicy | None = None
    hooks: HookSettings | None = None
    _hook_enforcement: HookSettings | None = field(default=None, repr=False)
    # Judges that hold hook events (#239). Lexical `> guards:` also bind delegated children;
    # a profile's own stay with it, as hooks do.
    guards: GuardSettings | None = None
    _guard_enforcement: GuardSettings | None = field(default=None, repr=False)
    skills: SkillsSettings | bool | None = None
    subagents: tuple[str, ...] = ()
    subagent_bindings: Mapping[str, ProfileDefinition] = field(default_factory=dict)
    max_agents: int | None = None
    workflow_mode: WorkflowMode | None = None
    workflow_tools: tuple[str, ...] | None = None
    history: bool | None = None
    history_processing: HistoryProcessingSettings | None = None
    compaction: CompactionSettings | None = None
    codemode: CodeModeSettings | bool | None = None
    requirements: tuple[AdapterCapability, ...] = ()
    requirement_origins: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    output_type: Any | None = None
    artifacts: ArtifactPolicy | None = None
    run_budget: RunBudget | None = None

    def __post_init__(self) -> None:
        if self.retries is not None and (
            isinstance(self.retries, bool) or not isinstance(self.retries, int) or self.retries < 0
        ):
            raise ValueError("retries must be a non-negative integer")
        if self.fallback_models is not None:
            if isinstance(self.fallback_models, (str, bytes)) or not isinstance(
                self.fallback_models, (list, tuple)
            ):
                raise TypeError("fallback_models must be a sequence of model IDs")
            if any(
                not isinstance(model, str) or not model.strip() for model in self.fallback_models
            ):
                raise ValueError("fallback_models must contain non-empty model IDs")
            object.__setattr__(
                self, "fallback_models", tuple(model.strip() for model in self.fallback_models)
            )
        tool_reason_enabled(self.settings)
        early_fields_enabled(self.settings)
        realtime_setting(self.settings)
        object.__setattr__(self, "skills", skills_settings(self.skills))
        object.__setattr__(self, "codemode", normalize_codemode_settings(self.codemode))
        normalized_requirements = normalize_adapter_requirements(list(self.requirements))
        object.__setattr__(self, "requirements", normalized_requirements)
        object.__setattr__(
            self,
            "requirement_origins",
            {
                requirement: tuple(self.requirement_origins.get(requirement, ()))
                for requirement in normalized_requirements
            },
        )
        object.__setattr__(self, "hooks", normalize_hook_settings(self.hooks))
        object.__setattr__(
            self,
            "_hook_enforcement",
            normalize_hook_settings(self._hook_enforcement),
        )

    def call_instructions(self, instructions: str | None) -> str | None:
        """The instructions one adapter call sends.

        Kedi calls always pass their rendered instructions. A direct or native adapter call
        that passes none uses this profile's ``> instructions:``; an explicit empty string
        sends none.
        """

        return self.system if instructions is None else instructions

    @classmethod
    def empty(cls) -> AgentProfile:
        return cls(artifacts=ArtifactPolicy.patch({}))

    def called_by(self, caller: AgentProfile) -> AgentProfile:
        """This child as ``caller`` starts it. A child that names neither a model nor an agent runs
        on its caller's, with the caller's effort, settings and fallback; what it names of these is
        its own. ``tool_choice`` is about the caller's own tools, so it stays with the caller. An
        A2A agent's model is not the program's to give away."""

        if self.model is not None or self.adapter_shortname is not None:
            return self
        if caller.a2a_connection is not None:
            return self
        settings = {name: value for name, value in caller.settings.items() if name != "tool_choice"}
        return replace(
            self,
            model=caller.model,
            package_model=caller.package_model,
            adapter_kind=caller.adapter_kind,
            adapter_shortname=caller.adapter_shortname,
            package_adapter=caller.package_adapter,
            agent_command=caller.agent_command,
            fallback_models=(
                caller.fallback_models if self.fallback_models is None else self.fallback_models
            ),
            effort=caller.effort if self.effort is None else self.effort,
            settings={**settings, **self.settings},
        )

    def merge(self, other: AgentProfile) -> AgentProfile:
        if self.capabilities or other.capabilities:
            validate_capability_bindings(self, other)
        updates: dict[str, object] = {}
        retained_capabilities = self.capabilities
        if other.name is not None:
            updates["name"] = other.name
        if other.adapter_shortname is not None:
            updates["adapter_shortname"] = other.adapter_shortname
            updates["adapter_kind"] = other.adapter_kind
            updates["package_adapter"] = other.package_adapter
            # A transport selection owns its whole connection atomically. A
            # later selection must never inherit another lexical scope's
            # command, endpoint, or credential reference.
            updates["agent_command"] = other.agent_command
            updates["a2a_connection"] = other.a2a_connection
        elif other.agent_command is not None:
            updates["agent_command"] = other.agent_command
            updates["a2a_connection"] = None
        elif other.a2a_connection is not None:
            updates["agent_command"] = None
            updates["a2a_connection"] = other.a2a_connection
        if other.mode is not None:
            updates["mode"] = other.mode
        if other.retries is not None:
            updates["retries"] = other.retries
        if other.model is not None:
            updates["model"] = other.model
            # A model and the package that serves it change together.
            updates["package_model"] = other.package_model
        if other.fallback_models is not None:
            updates["fallback_models"] = other.fallback_models
        if other.effort is not None:
            updates["effort"] = other.effort
        if other.system is not None:
            updates["system"] = other.system
            updates["capability_instructions"] = other.capability_instructions
            retained_capabilities = tuple(
                replace(capability, instructions_enabled=False, instructions_restored=False)
                for capability in self.capabilities
            )
            updates["capabilities"] = retained_capabilities
        elif other.capability_instructions:
            updates["capability_instructions"] = merge_capability_instructions(
                self.capability_instructions, other.capability_instructions
            )
        if other.capabilities:
            updates["capabilities"] = merge_capabilities(retained_capabilities, other.capabilities)
        if other.settings:
            updates["settings"] = {**(self.settings or {}), **other.settings}
        if other.tools or other.tool_bindings:
            bindings = dict(self.tool_bindings)
            # A later unbound ``> use: tool`` deliberately restores normal
            # caller-scope lookup for that name.
            for tool_name in other.tools:
                bindings.pop(tool_name, None)
            bindings.update(other.tool_bindings)
            if other.tools:
                updates["tools"] = (
                    tuple(dict.fromkeys((*self.tools, *other.tools)))
                    if other.capabilities
                    else _merge_tool_names(self.tools, other.tools)
                )
            updates["tool_bindings"] = bindings
        if other.mcp_servers:
            if other.capabilities:
                servers = list(self.mcp_servers)
                for server in other.mcp_servers:
                    if server not in servers:
                        servers.append(server)
                updates["mcp_servers"] = tuple(servers)
            else:
                updates["mcp_servers"] = self.mcp_servers + other.mcp_servers
        if other.native_capabilities:
            updates["native_capabilities"] = (
                *self.native_capabilities,
                *(
                    native
                    for native in other.native_capabilities
                    if not any(native.same(mine) for mine in self.native_capabilities)
                ),
            )
        if other.approval is not None:
            updates["approval"] = other.approval
        if other.hooks is not None:
            updates["hooks"] = other.hooks if self.hooks is None else self.hooks.merge(other.hooks)
        if other._hook_enforcement is not None:
            updates["_hook_enforcement"] = (
                other._hook_enforcement
                if self._hook_enforcement is None
                else self._hook_enforcement.merge(other._hook_enforcement)
            )
        if other.guards is not None:
            updates["guards"] = (
                other.guards if self.guards is None else self.guards.merge(other.guards)
            )
        if other._guard_enforcement is not None:
            updates["_guard_enforcement"] = (
                other._guard_enforcement
                if self._guard_enforcement is None
                else self._guard_enforcement.merge(other._guard_enforcement)
            )
        if other.skills is not None:
            updates["skills"] = other.skills
        if other.subagents or other.subagent_bindings:
            bindings = dict(self.subagent_bindings)
            for subagent_name in other.subagents:
                bindings.pop(subagent_name, None)
            bindings.update(other.subagent_bindings)
            if other.subagents:
                updates["subagents"] = (
                    tuple(dict.fromkeys((*self.subagents, *other.subagents)))
                    if other.capabilities
                    else _merge_names(self.subagents, other.subagents)
                )
            updates["subagent_bindings"] = bindings
        if other.max_agents is not None:
            updates["max_agents"] = other.max_agents
        if other.workflow_mode is not None:
            # Mode and its control-tool selection are one setting: replace together.
            updates["workflow_mode"] = other.workflow_mode
            updates["workflow_tools"] = other.workflow_tools
        if other.history is not None:
            updates["history"] = other.history
        if other.history_processing is not None:
            updates["history_processing"] = (
                other.history_processing
                if self.history_processing is None
                else self.history_processing.merge(other.history_processing)
            )
        if other.compaction is not None:
            updates["compaction"] = other.compaction
        if other.codemode is not None:
            updates["codemode"] = other.codemode
        if other.requirements:
            updates["requirements"] = _merge_requirements(
                self.requirements,
                other.requirements,
            )
            origins = dict(self.requirement_origins)
            for requirement in other.requirements:
                origins[requirement] = (
                    *origins.get(requirement, ()),
                    *other.requirement_origins.get(requirement, ()),
                )
            updates["requirement_origins"] = origins
        if other.output_type is not None:
            updates["output_type"] = other.output_type
        if other.artifacts is not None:
            updates["artifacts"] = (
                other.artifacts
                if self.artifacts is None
                else self.artifacts.overlay(other.artifacts)
            )
        if other.run_budget is not None:
            updates["run_budget"] = (
                other.run_budget
                if self.run_budget is None
                else self.run_budget.overlay(other.run_budget)
            )
        if not updates:
            return self
        return replace(self, **updates)

    def with_hook_enforcement(self) -> AgentProfile:
        """Mark this profile's hooks as inherited runtime policy for child agents."""

        if self.hooks is None:
            return self
        return replace(self, _hook_enforcement=self.hooks)

    def frozen_copy(self) -> AgentProfile:
        return replace(
            self,
            settings=_snapshot_settings(self.settings),
            mcp_servers=tuple(
                replace(
                    server,
                    env=None if server.env is None else dict(server.env),
                    headers=None if server.headers is None else dict(server.headers),
                )
                for server in self.mcp_servers
            ),
            tool_bindings=dict(self.tool_bindings),
            subagent_bindings=dict(self.subagent_bindings),
            requirement_origins={
                name: tuple(origins) for name, origins in self.requirement_origins.items()
            },
        )

    @property
    def subagent_control_tools(self) -> tuple[str, ...] | None:
        """Control tools offered besides ``delegate_task``; ``None`` offers every one.

        Blocking and dynamic workflows offer none: their delegations are synchronous,
        so there is no run to continue, wait for, cancel or message.
        """
        return () if self.workflow_mode in ("dynamic", "blocking") else self.workflow_tools

    def offers_control_tool(self, name: str) -> bool:
        tools = self.subagent_control_tools
        return tools is None or name in tools

    def needs_adapter_selection(self, adapter_shortname: str | None) -> bool:
        if self.adapter_shortname is None:
            return False
        return self.adapter_shortname != adapter_shortname

    def needs_model_override(self, adapter_default: str | None) -> bool:
        if self.model is None:
            return False
        if adapter_default is None:
            return True
        return self.model != adapter_default

    def needs_adapter_override(self, adapter_default: str | None) -> bool:
        return (
            self.effort is not None
            or self.agent_command is not None
            or self.a2a_connection is not None
            or bool(self.mcp_servers)
            or bool(self.settings)
            or bool(self.capabilities)
            or self.compaction is not None
            or self.history_processing is not None
            or self.fallback_models is not None
            or self.needs_model_override(adapter_default)
        )


def _snapshot_settings(value: Any) -> Any:
    """Detach mutable containers without copying caller-owned SDK objects."""

    if isinstance(value, Mapping):
        return {key: _snapshot_settings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot_settings(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_settings(item) for item in value)
    return value


def _merge_tool_names(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[str, ...]:
    return _merge_names(left, right)


def _merge_names(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[str, ...]:
    merged = list(left)
    for name in right:
        if name in merged:
            merged.remove(name)
        merged.append(name)
    return tuple(merged)


def _merge_requirements(
    left: tuple[AdapterCapability, ...],
    right: tuple[AdapterCapability, ...],
) -> tuple[AdapterCapability, ...]:
    merged = list(left)
    for requirement in right:
        if requirement not in merged:
            merged.append(requirement)
    return tuple(merged)
