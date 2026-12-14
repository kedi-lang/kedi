from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, get_args

from typing_extensions import runtime_checkable

from ..resolved_types import ResolvedKediType

if TYPE_CHECKING:
    from kedi.agent_profile import AgentProfile


@runtime_checkable
class SupportsProfileOverride(Protocol):
    def default_model(self) -> str | None:
        """Return the adapter's configured default model, if any."""
        ...

    def profile_override(self, profile: AgentProfile) -> AbstractContextManager[None]:
        """Return a context manager that applies ``profile`` for nested agent calls."""
        ...


T = TypeVar("T", covariant=True)
AgentAdapterKind = Literal["agent-framework", "agent-harness"]
TemplatePromptMode = Literal["completion", "decision"]


@runtime_checkable
class SupportsTemplatePromptMode(Protocol):
    def template_prompt_mode(self, profile: AgentProfile) -> TemplatePromptMode:
        """Choose template instructions for the model bound to this lexical profile."""
        ...


HookBridge = Literal["native", "kedi"]
HookToolOrigin = Literal["kedi", "mcp", "adapter_native", "provider_builtin"]
HookCapabilityEvent = Literal[
    "user_prompt_submit",
    "pre_tool_use",
    "post_tool_use",
    "post_tool_use_failure",
    "post_tool_result_failure",
]
AdapterCapability = Literal[
    "capabilities",
    "deferred_tools",
    "structured_output",
    "tool_registration",
    "mcp",
    "profile_override",
    "model_override",
    "model_fallback",
    "effort",
    "settings",
    "codemode",
    "codemode_submit_outputs",
    "native_approvals",
    "native_approval_handler",
    "subagents",
    "background_subagents",
    "live_subagent_input",
    "subagent_interrupt",
    "artifacts",
    "native_artifacts",
    "stateful_history",
    "history_replay",
    "history_processing",
    "native_compaction",
    "stream_events",
    "text_deltas",
    "audio_deltas",
    "partial_outputs",
    "sessions",
    "request_budget",
    "tool_attempt_budget",
    "token_usage",
    "media_input",
    "image_output",
    "audio_output",
    "native_structured_output",
    "native_tool_calling",
    "hooks",
]


def implements_method(value: object, name: str, *, protocol_stubs: bool = False) -> bool:
    """Whether ``value`` provides ``name``, without calling or reading it.

    An instance attribute, a class attribute (including a user protocol's default) or a
    proxy that forwards attribute access counts; a forwarding proxy is never probed. A
    method inherited from one of Kedi's own protocols counts only with ``protocol_stubs``:
    some stubs are valid answers (``default_model`` returning None), but a request method's
    stub never is.
    """

    if name in getattr(value, "__dict__", ()):
        return True
    value_type = type(value)
    for owner in value_type.__mro__:
        if name in vars(owner):
            return protocol_stubs or not _is_kedi_protocol(owner)
    return value_type.__getattribute__ is not object.__getattribute__ or any(
        "__getattr__" in vars(owner) for owner in value_type.__mro__[:-1]
    )


def _is_kedi_protocol(owner: type) -> bool:
    return bool(getattr(owner, "_is_protocol", False)) and owner.__module__.startswith("kedi.")


def adapter_capability_names() -> frozenset[str]:
    """Return the public requirement vocabulary from the canonical capability type."""

    return frozenset(get_args(AdapterCapability))


@dataclass(frozen=True, slots=True, kw_only=True)
class HookEventCapability:
    bridge: HookBridge
    origins: frozenset[HookToolOrigin] = frozenset()
    supports_mutation: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class HookCapabilities:
    user_prompt_submit: HookEventCapability | None = None
    pre_tool_use: HookEventCapability | None = None
    post_tool_use: HookEventCapability | None = None
    post_tool_use_failure: HookEventCapability | None = None
    post_tool_result_failure: HookEventCapability | None = None

    @classmethod
    def full(
        cls,
        *,
        tool_bridge: HookBridge,
        tool_origins: frozenset[HookToolOrigin],
        withholds_results: bool = True,
    ) -> HookCapabilities:
        """``withholds_results``: a post_tool_use hook can keep a result from the model. Where
        the harness holds the result, a withheld result stops the run instead."""

        return cls(
            user_prompt_submit=HookEventCapability(
                bridge="kedi",
                supports_mutation=True,
            ),
            pre_tool_use=HookEventCapability(
                bridge=tool_bridge,
                origins=tool_origins,
                supports_mutation=True,
            ),
            post_tool_use=HookEventCapability(
                bridge=tool_bridge,
                origins=tool_origins,
                supports_mutation=withholds_results,
            ),
            post_tool_use_failure=HookEventCapability(
                bridge=tool_bridge,
                origins=tool_origins,
            ),
            post_tool_result_failure=HookEventCapability(
                bridge=tool_bridge,
                origins=tool_origins & {"kedi"},
            ),
        )

    @classmethod
    def prompt_only(cls) -> HookCapabilities:
        return cls(
            user_prompt_submit=HookEventCapability(
                bridge="kedi",
                supports_mutation=True,
            )
        )

    def supports(self, event: HookCapabilityEvent) -> bool:
        return getattr(self, event) is not None

    def unsupported(
        self,
        events: frozenset[HookCapabilityEvent] | tuple[HookCapabilityEvent, ...],
    ) -> tuple[HookCapabilityEvent, ...]:
        return tuple(event for event in events if not self.supports(event))


@dataclass(frozen=True)
class AdapterCapabilities:
    supports_capabilities: bool = False
    supports_deferred_tools: bool = False
    supports_structured_output: bool | None = None
    supports_tool_registration: bool | None = None
    supports_mcp: bool | None = None
    supports_profile_override: bool | None = None
    supports_model_override: bool | None = None
    supports_model_fallback: bool = False
    supports_effort: bool | None = None
    supports_settings: bool | None = None
    supports_codemode: bool | None = None
    supports_codemode_submit_outputs: bool | None = None
    supports_native_approvals: bool | None = None
    supports_native_approval_handler: bool | None = None
    supports_subagents: bool | None = None
    supports_background_subagents: bool | None = None
    supports_live_subagent_input: bool | None = None
    supports_subagent_interrupt: bool | None = None
    supports_artifacts: bool | None = None
    supports_native_artifacts: bool | None = None
    supports_stateful_history: bool | None = None
    supports_history_replay: bool | None = None
    supports_history_processing: bool | None = None
    supports_native_compaction: bool | None = None
    supports_stream_events: bool | None = None
    supports_text_deltas: bool | None = None
    supports_audio_deltas: bool | None = None
    supports_partial_outputs: bool | None = None
    # Realtime sessions (#248): ``> session`` with a realtime model.
    supports_sessions: bool | None = None
    supports_request_budget: bool | None = None
    supports_tool_attempt_budget: bool | None = None
    supports_token_usage: bool | None = None
    supports_media_input: bool | None = None
    supports_image_output: bool | None = None
    supports_audio_output: bool | None = None
    # ``False``: the backend has no native structured output or tool calling, so Kedi renders
    # the output contract (``protocol.output``) or the tool catalog and call format
    # (``protocol.tools``) as instruction parts. ``None`` and ``True`` add nothing.
    supports_native_structured_output: bool | None = None
    supports_native_tool_calling: bool | None = None
    hooks: HookCapabilities | None = None
    supported_json_schema_formats: frozenset[str] | None = None
    settings: frozenset[str] = field(default_factory=frozenset)
    # These unknown capabilities are checked by the adapter before starting remote work.
    negotiated_capabilities: frozenset[AdapterCapability] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.supports_artifacts and not (
            self.supports_structured_output and self.supports_tool_registration
        ):
            raise ValueError(
                "Artifact-capable adapters must support structured output and tool registration"
            )
        if self.supports_native_artifacts and not self.supports_artifacts:
            raise ValueError("Native artifact support requires artifact support")

    def capability_status(self, feature: AdapterCapability) -> bool | None:
        values = {
            "capabilities": self.supports_capabilities,
            "deferred_tools": self.supports_deferred_tools,
            "structured_output": self.supports_structured_output,
            "tool_registration": self.supports_tool_registration,
            "mcp": self.supports_mcp,
            "profile_override": self.supports_profile_override,
            "model_override": self.supports_model_override,
            "model_fallback": self.supports_model_fallback,
            "effort": self.supports_effort,
            "settings": self.supports_settings,
            "codemode": self.supports_codemode,
            "codemode_submit_outputs": self.supports_codemode_submit_outputs,
            "native_approvals": self.supports_native_approvals,
            "native_approval_handler": self.supports_native_approval_handler,
            "subagents": self.supports_subagents,
            "background_subagents": self.supports_background_subagents,
            "live_subagent_input": self.supports_live_subagent_input,
            "subagent_interrupt": self.supports_subagent_interrupt,
            "artifacts": self.supports_artifacts,
            "native_artifacts": self.supports_native_artifacts,
            "stateful_history": self.supports_stateful_history,
            "history_replay": self.supports_history_replay,
            "history_processing": self.supports_history_processing,
            "native_compaction": self.supports_native_compaction,
            "stream_events": self.supports_stream_events,
            "text_deltas": self.supports_text_deltas,
            "audio_deltas": self.supports_audio_deltas,
            "partial_outputs": self.supports_partial_outputs,
            "sessions": self.supports_sessions,
            "request_budget": self.supports_request_budget,
            "tool_attempt_budget": self.supports_tool_attempt_budget,
            "token_usage": self.supports_token_usage,
            "media_input": self.supports_media_input,
            "image_output": self.supports_image_output,
            "audio_output": self.supports_audio_output,
            "native_structured_output": self.supports_native_structured_output,
            "native_tool_calling": self.supports_native_tool_calling,
            "hooks": self.hooks is not None,
        }
        return values[feature]

    def supports(self, feature: AdapterCapability) -> bool:
        return self.capability_status(feature) is True


def declared_capabilities(adapter: object) -> AdapterCapabilities | None:
    """What ``adapter`` declares it supports, or None when it declares nothing.

    ``AgentAdapter`` declares ``capabilities``, but a minimal custom adapter may leave it
    out: Kedi then treats every capability as unsupported where it gates a feature, and as
    unknown where it reports requirements. This is the one place that reads it.
    """

    capabilities = getattr(adapter, "capabilities", None)
    return capabilities if isinstance(capabilities, AdapterCapabilities) else None


def adapter_supports(adapter: object, feature: AdapterCapability) -> bool:
    """Whether ``adapter`` declares ``feature``; an adapter that declares nothing does not."""

    capabilities = declared_capabilities(adapter)
    return capabilities is not None and capabilities.supports(feature)


@dataclass(frozen=True, slots=True)
class AdapterDescriptor:
    """Import-safe metadata for an adapter implementation."""

    kind: AgentAdapterKind
    shortname: str
    capabilities: AdapterCapabilities


@runtime_checkable
class AgentAdapter(Protocol[T]):
    kind: AgentAdapterKind
    shortname: str
    capabilities: AdapterCapabilities

    async def produce(
        self,
        *,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        output_type: type[Any] | None = None,
        **kwargs: Any,
    ) -> T:
        """Produce structured output from a field schema or prebuilt output type."""
        ...

    def produce_sync(
        self,
        *,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        output_type: type[Any] | None = None,
        **kwargs: Any,
    ) -> T:
        """Synchronous structured output from a field schema or prebuilt type."""
        ...

    async def invoke(self, *, prompt: str, **kwargs: Any) -> str:
        """Invoke the adapter with a raw text prompt and return the model's text response."""
        ...

    def invoke_sync(self, *, prompt: str, **kwargs: Any) -> str:
        """Synchronous version of ``invoke``."""
        ...
