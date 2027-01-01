from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from threading import Lock, get_ident
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)
from weakref import WeakSet

from kedi.caught_errors import causes, in_python
from kedi.core import conversation as _conversation
from kedi.core import expressions as _expressions
from kedi.core import model_calls as _model_calls
from kedi.core import tool_binding as _tool_binding
from kedi.core import tracing as _tracing
from kedi.core.engines import _default_engine
from kedi.core.expressions import (
    CallExpr,
    Expression,
    InputExpr,
    OutputExpr,
    ReferenceExpr,
    ValueEnv,
    c,
    i,
    o,
)
from kedi.core.lifecycle import RuntimeLifecycle
from kedi.core.scopes import ProcessingScope
from kedi.errors import KediExecutionError, KediPythonOrigin, KediTraceFrame
from kedi.executors.base import DefaultExecutor, Executor
from kedi.promise import KediPromise, force
from kedi.run_budget import RunBudget
from kedi.utils import is_integer

if TYPE_CHECKING:
    from kedi.agent_adapter import AgentAdapter
    from kedi.agent_adapter.conversation import ConversationState, ConversationTurnTicket
    from kedi.agent_adapter.request import (
        AgentRunRequest,
        InstructionPart,
        OutputContract,
        PromptDraft,
    )
    from kedi.agent_adapter.subagents import DelegationResult, SubagentOutputState
    from kedi.agent_adapter.subagents.budget import DelegationBudget, DelegationConcurrency
    from kedi.agent_adapter.subagents.limits import SubagentUsageLimits
    from kedi.agent_adapter.tools.specs import ToolSpec
    from kedi.agent_profile import AgentProfile
    from kedi.agent_surface import AgentSurface
    from kedi.artifacts import ArtifactManager
    from kedi.lang.ast import EvalSuite, TestSuite

DEFAULT_LOOP_ITERATION_LIMIT = 10_000


async def _nothing_to_close() -> None:
    """The cleanup of an adapter without ``aclose``."""


class KediRuntime:
    """Isolated kedi runtime with its own registry and environment."""

    def __init__(
        self,
        *,
        adapter: AgentAdapter[Any] | None = None,
        agent: AgentAdapter[Any] | None = None,
        executor: Executor | None = None,
        engine: Any | None = None,
        default_agent_profile: Any | None = None,
        subagent_max_depth: int = 5,
        subagent_max_concurrency: int = 4,
        subagent_timeout_seconds: float | None = 120.0,
        subagent_usage_limits: "SubagentUsageLimits | None" = None,
        subagent_state_path: str | Path | None = None,
        conversation_state: "ConversationState | None" = None,
        loop_iteration_limit: int = DEFAULT_LOOP_ITERATION_LIMIT,
        run_budget: RunBudget | None = None,
    ) -> None:
        from kedi.agent_profile import AgentProfile
        from kedi.artifacts import ArtifactManager

        if adapter is not None and agent is not None:
            raise ValueError("adapter and agent are mutually exclusive")
        if adapter is not None and getattr(adapter, "kind", None) == "agent-harness":
            raise TypeError(
                f"{getattr(adapter, 'shortname', type(adapter).__name__)!r} is an agent harness, "
                "which runs in agent mode: pass it as agent=, not adapter="
            )
        # ``adapter=`` is the client of direct mode, ``agent=`` runs agent mode (#172): a call
        # whose profile names neither mode runs in this one.
        self.adapter = agent if agent is not None else adapter
        self.default_mode: Literal["direct", "agent"] = "agent" if agent is not None else "direct"
        self.run_budget = run_budget
        self.executor = executor or DefaultExecutor()
        self._engine = engine if engine is not None else _default_engine()
        self._selected_adapters: dict[tuple[str, str | None], AgentAdapter[Any]] = {}
        # Adapters whose connection the runtime launched for a profile command; closed with it.
        self._connection_adapters: dict[tuple[Any, ...], AgentAdapter[Any]] = {}
        from kedi.packages.adapters import PackageAdapterTable

        # The adapters this module's imported packages declare (> import: pi, then > agent: pi).
        self.package_adapters = PackageAdapterTable()
        # Package adapters built for profiles, by package adapter and model; closed with us.
        self._package_adapter_instances: dict[tuple[Any, ...], AgentAdapter[Any]] = {}
        self._connection_lock = Lock()
        # Outstanding produce Futures are owned by one outer invocation. Concurrent runs on the
        # same runtime must never drain or surface one another's work.
        self._outstanding: dict[object, list[Any]] = {}
        # Owners whose drain saw a failure: their jobs that have not started do not start.
        self._failed_owners: set[object] = set()
        # By owner, the errors of its requests that the program's Python caught. Python can still
        # catch those of the requests it made itself.
        self._caught_errors: dict[object, list[BaseException]] = {}
        self._asked_by_python: WeakSet[Any] = WeakSet()
        self._outstanding_lock = Lock()
        self._origin_counter_lock = Lock()
        self._conversation_state_lock = Lock()
        self._lifecycle = RuntimeLifecycle()
        self._processing_scope: ContextVar[ProcessingScope | None] = ContextVar(
            "kedi_processing_scope", default=None
        )
        self._root_procedures: Dict[str, Callable[..., Any]] = {}
        self._main: Optional[Callable[..., Any]] = None
        self._import_env: ValueEnv = {}
        self._current_env: ContextVar[Optional[ValueEnv]] = ContextVar(
            "kedi_current_env", default=None
        )
        self._procedure_env_observer: ContextVar[Callable[[ValueEnv], None] | None] = ContextVar(
            "kedi_procedure_env_observer",
            default=None,
        )
        self._trace_stack: ContextVar[Tuple[KediTraceFrame, ...]] = ContextVar(
            "kedi_trace_stack", default=()
        )
        self._subagent_stack: ContextVar[tuple[tuple[str, str], ...]] = ContextVar(
            "kedi_subagent_stack", default=()
        )
        # Tracks procedure-call nesting so the end-of-run drain fires exactly once, at the
        # outermost invocation, regardless of entry point (run_main / query / direct invoke).
        self._invoke_depth: ContextVar[int] = ContextVar("kedi_invoke_depth", default=0)
        self._invocation_id: ContextVar[object | None] = ContextVar(
            "kedi_invocation_id",
            default=None,
        )
        self._native_subagent_owner: ContextVar[Any | None] = ContextVar(
            "kedi_native_subagent_owner", default=None
        )
        # The sessions the outermost invocation opened (#248).
        self._session_owner: ContextVar[Any | None] = ContextVar("kedi_session_owner", default=None)
        from kedi.agent_adapter.request.budget import ModelRequestBudget

        self._request_budget: ContextVar[ModelRequestBudget | None] = ContextVar(
            "kedi_model_request_budget",
            default=None,
        )
        self._initial_globals_env: ValueEnv = {}
        self._globals_env: ValueEnv = {}
        self._python_origin_counter = 0
        self._python_origins: Dict[str, KediPythonOrigin] = {}
        self._python_origin_keys: Dict[tuple[Any, ...], str] = {}
        # Physical cache ownership is not restored from executable snapshots.
        self._python_source_files: set[str] = set()
        self._program: Any | None = None
        # The module's import name as the root program sees it; it scopes group identities.
        self.module_name = "main"
        # Every module of the program by name, shared by the runtimes of one compilation.
        self._module_runtimes: dict[str, KediRuntime] = {}
        self._owns_module_runtimes = True
        self._source_map: Any | None = None
        self._source_text: str | None = None
        self._root_type_env_stack: list[dict[str, Any]] = []
        self._profile_registry: dict[str, Any] = {}
        self.default_agent_profile = (
            default_agent_profile
            if isinstance(default_agent_profile, AgentProfile)
            else AgentProfile.empty()
        )
        self._prelude_env: ValueEnv | None = None
        self._validation_tests: list[TestSuite] = []
        self._validation_evals: list[EvalSuite] = []
        self.conversation_state = conversation_state
        if not is_integer(loop_iteration_limit) or loop_iteration_limit <= 0:
            raise ValueError("loop_iteration_limit must be a positive integer")
        self.loop_iteration_limit = loop_iteration_limit
        self._implicit_conversation_state: ConversationState | None = None
        self._artifacts = (
            conversation_state.artifacts if conversation_state is not None else ArtifactManager()
        )
        from kedi.agent_adapter.subagents.coordinator import (
            SubagentCoordinator,
            SubagentCoordinatorDependencies,
        )

        self._subagent_coordinator = SubagentCoordinator(
            SubagentCoordinatorDependencies(
                profile_registry=lambda: self._profile_registry,
                evaluate_profile=lambda definition: self._evaluate_profile_definition(definition),
                resolve_adapter=lambda profile: self._resolve_adapter(profile),
                assert_profile_override_supported=lambda profile, adapter: (
                    self._assert_profile_override_supported(profile, adapter)
                ),
                resolve_tools=lambda profile, adapter, messages_parent: (
                    self._resolve_agent_tool_specs(
                        profile, adapter, messages_parent=messages_parent
                    )
                ),
                instruction_parts_for_profile=lambda profile, adapter: (
                    self._agent_instruction_parts(profile, adapter)
                ),
                trace_frame=lambda frame: self.trace_frame(frame),
                active_stack=self._subagent_stack,
                default_cwd=Path.cwd,
            ),
            max_depth=subagent_max_depth,
            max_concurrency=subagent_max_concurrency,
            timeout_seconds=subagent_timeout_seconds,
            usage_limits=subagent_usage_limits,
            state_path=subagent_state_path,
        )

    @property
    def artifacts(self) -> ArtifactManager:
        """This runtime's artifact inventory; inside an evaluation row, the row's copy (#409)."""

        from kedi.core.rows import current_row

        row = current_row()
        if row is None:
            return self._artifacts
        return row.conversation(self._conversation_owner(), self._artifacts).artifacts

    @artifacts.setter
    def artifacts(self, manager: ArtifactManager) -> None:
        self._artifacts = manager

    def _conversation_owner(self) -> object:
        """What this runtime's conversation is: the one the host passed in, or its own history."""

        return self.conversation_state if self.conversation_state is not None else self

    # Expressions
    def i(self, key: str) -> InputExpr:
        return i(key)

    def o(
        self,
        key: str,
        pytype: Optional[Any] = None,
        *,
        binding_contract: Optional[Any] = None,
        tools: Tuple[str, ...] = (),
    ) -> OutputExpr:
        return o(key, pytype, binding_contract=binding_contract, tools=tools)

    def c(self, func_name: str, *args: Any) -> CallExpr:
        return c(func_name, *args)

    def bind_agent(
        self,
        *,
        adapter: AgentAdapter[Any] | None = None,
        profile: AgentProfile | None = None,
        close_conversation_state: bool = False,
    ) -> AgentSurface:
        """Assemble Kedi runtime services for a native embedded-agent lifecycle."""

        with self._lifecycle.admission():
            return self._bind_agent(
                adapter=adapter,
                profile=profile,
                close_conversation_state=close_conversation_state,
            )

    def _bind_agent(
        self,
        *,
        adapter: AgentAdapter[Any] | None,
        profile: AgentProfile | None,
        close_conversation_state: bool,
    ) -> AgentSurface:
        from kedi.agent_surface import AgentSurface

        selected_profile = (profile or self.default_agent_profile).frozen_copy()
        selected_adapter = self._concrete_adapter(
            adapter if adapter is not None else self._resolve_adapter(selected_profile)
        )
        self._assert_profile_override_supported(selected_profile, selected_adapter)
        tool_specs = cast(
            "tuple[ToolSpec, ...]",
            self._resolve_agent_tool_specs(selected_profile, selected_adapter),
        )
        instructions = self._agent_instructions(selected_profile, selected_adapter)
        effective_profile = replace(selected_profile, system=instructions)
        conversation_state = self._conversation_state_for_profile(selected_profile)
        return AgentSurface(
            agent=selected_adapter,
            profile=effective_profile,
            tool_specs=tool_specs,
            conversation_state=conversation_state,
            artifact_manager=self.artifacts,
            close_conversation_state=close_conversation_state,
        )

    async def aclose(self) -> None:
        """Cancel owned child runs and close runtime-owned session resources."""

        from kedi.agent_adapter.execution import _run_cleanups

        runtimes = tuple(
            dict.fromkeys(
                (self, *self._module_runtimes.values()) if self._owns_module_runtimes else (self,)
            )
        )
        # The root's lifecycle closes first; a failure there must not leave module runtimes open.
        cleanups: list[Callable[[], Awaitable[None] | None]] = [
            runtime._lifecycle.aclose for runtime in runtimes
        ]
        for runtime in runtimes:
            cleanups.append(runtime._subagent_coordinator.aclose)
            if runtime._implicit_conversation_state is not None:
                cleanups.append(runtime._implicit_conversation_state.close)
            if runtime.conversation_state is None:
                cleanups.append(runtime._artifacts.close)
            cleanups.append(lambda runtime=runtime: _tracing.clear_python_origins(runtime))
            for adapter in runtime._connection_adapters.values():
                # Connection adapters own a process and close it (AdapterFactory.owns_connection).
                cleanups.append(cast("Any", adapter).aclose)
            runtime._connection_adapters.clear()
            for adapter in runtime._package_adapter_instances.values():
                # A package's bridge or adapter closes with us, if it has anything to close.
                cleanups.append(getattr(adapter, "aclose", _nothing_to_close))
            runtime._package_adapter_instances.clear()
        await _run_cleanups(cleanups)

    # Decorators
    def procedure(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        # Allow re-registration for AI-generated procedures from cache
        from kedi.lang.procedure_introspection import callable_display_name

        name = callable_display_name(fn)
        if name in self._procedures:
            pass  # Silently replace
        self._procedures[name] = fn
        return fn

    def main(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        # Allow overriding main for test isolation
        self._main = fn
        return fn

    # Public API
    def m(self, expressions: Sequence[Expression]) -> Dict[str, Any]:
        env = self._current_env.get()
        if env is None:
            raise RuntimeError("m() called outside of a kedi procedure context")
        return self._kedi_run(expressions, env)

    def invoke(
        self,
        expressions: Sequence[Expression],
        *,
        capture: str | None = None,
        output_type: Any | None = None,
        binding_contract: Any | None = None,
        tools: tuple[str, ...] = (),
    ) -> Any:
        """Send a raw prompt; ``output_type`` requests that type instead of the text reply, and
        ``tools`` (`[x @tool] << ...`) makes the answer a call of one of them, whose result the
        capture holds."""
        env = self._current_env.get()
        if env is None:
            raise RuntimeError("invoke() called outside of a kedi procedure context")

        parts: List[Any] = []
        deps: List[Any] = []
        for expr in expressions:
            text, out = self._evaluate_expression(expr, env)
            if out is not None:
                raise ValueError("Raw invoke prompts cannot contain output fields.")
            if text is not None:
                parts.append(text)
                if isinstance(text, KediPromise):
                    deps.append(text._future)

        result = self._invoke_text_parts(
            parts,
            deps,
            env,
            capture_key=capture,
            output_type=output_type,
            binding_contract=binding_contract,
            attaches=any(isinstance(expr, ReferenceExpr) for expr in expressions),
            capture_tools=tools,
        )
        if capture is None:
            return None
        return result[capture]

    def run_main(self) -> Any:
        from kedi._durability import _running

        with self._lifecycle.admission(), _running(self):
            return self._run_main()

    def _run_main(self) -> Any:
        if self._main is None:
            return None
        result = self._invoke_procedure(self._main, [])
        # Drain awaits every scheduled template (parallel mode) so side effects fire and errors
        # surface; force resolves a promise result before handing it to the caller.
        self.drain()
        from kedi.lang.compiler.environment import native_value

        return native_value(force(result))

    def propose_form(
        self, group: str, text: str, *, parent: str | None = None, note: str | None = None
    ) -> str:
        """Gate a form for a group and run it from the group's next execution in this process.

        ``group`` is named as in a forms file, and ``parent`` is the fingerprint of the form
        this one derives from. Returns the form's fingerprint. A rejected form raises
        :class:`kedi.forms.FormError` naming the broken rule, and the active form keeps
        running. Keeping an accepted form beyond this process is the caller's job.
        """
        from kedi.forms import Form, propose_form

        return propose_form(self, group, Form(text, parent, note, f"<proposed {group}>"))

    def set_initial_globals(self, values: ValueEnv) -> None:
        self._initial_globals_env = dict(values)
        self._globals_env = dict(values)

    # Internal helpers
    def _get_proc(self, name: str) -> Callable[..., Any]:
        try:
            return self._procedures[name]
        except KeyError as e:
            raise KeyError(f"Unknown procedure: {name}") from e

    def _lookup_value(self, key: str, env: ValueEnv) -> Any:
        return _expressions._lookup_value(self, key, env)

    @staticmethod
    def _validate_adapter_output(value: Any, expected_type: Any, *, explicit_type: bool) -> Any:
        return _expressions._validate_adapter_output(
            value, expected_type, explicit_type=explicit_type
        )

    def _evaluate_expression(
        self, expr: Expression, env: ValueEnv
    ) -> Tuple[Any, Optional[OutputExpr]]:
        return _expressions._evaluate_expression(self, expr, env)

    def _evaluate_value(self, value: Any, env: ValueEnv) -> Any:
        # Procedure arguments are forced to concrete values at the call boundary.
        return _expressions._evaluate_value(self, value, env)

    def _invoke_procedure(self, fn: Callable[..., Any], args: Sequence[Any]) -> Any:
        with self._lifecycle.admission():
            return _expressions._invoke_procedure(self, fn, args)

    def _drain_outermost(self, primary_exc: BaseException | None) -> None:
        try:
            self.drain(failed=primary_exc is not None)
        except BaseException as failure:
            if primary_exc is None:
                raise
            if failure is primary_exc:
                # The failed template is what raised the primary error: already reported.
                return
            import logging

            logging.getLogger("kedi").error(
                "Template failure during drain after a primary error", exc_info=True
            )

    @contextmanager
    def trace_frame(self, frame: KediTraceFrame):
        yield from _tracing.trace_frame(self, frame)

    def current_trace_frames(self) -> tuple[KediTraceFrame, ...]:
        return _tracing.current_trace_frames(self)

    def build_execution_error(self, exc: BaseException) -> KediExecutionError:
        return _tracing.build_execution_error(self, exc)

    def _last_python_origin_traceback(self, exc: BaseException) -> TracebackType | None:
        return _tracing._last_python_origin_traceback(self, exc)

    def register_python_origin(
        self,
        *,
        kind: str,
        code: str,
        span: Any,
        compile_line_offset: int = 0,
        kedi_line_offset: int = 0,
        procedure_name: str | None = None,
        traceback_code: str | None = None,
    ) -> str:
        return _tracing.register_python_origin(
            self,
            kind=kind,
            code=code,
            span=span,
            compile_line_offset=compile_line_offset,
            kedi_line_offset=kedi_line_offset,
            procedure_name=procedure_name,
            traceback_code=traceback_code,
        )

    def _hydrate_frame(self, frame: KediTraceFrame) -> KediTraceFrame:
        return _tracing._hydrate_frame(self, frame)

    def _invoke_text_parts(
        self,
        parts: Sequence[Any],
        deps: Sequence[Any],
        env: ValueEnv,
        *,
        capture_key: str | None,
        output_type: Any | None = None,
        binding_contract: Any | None = None,
        attaches: bool = False,
        capture_tools: tuple[str, ...] = (),
    ) -> Dict[str, Any]:
        return _model_calls._invoke_text_parts(
            self,
            parts,
            deps,
            env,
            capture_key=capture_key,
            output_type=output_type,
            binding_contract=binding_contract,
            attaches=attaches,
            capture_tools=capture_tools,
        )

    def _evaluate_claim(self, claim: str | Sequence[Any]) -> bool:
        """Classify a rendered control-flow claim (text, or parts with references)."""
        return _model_calls._evaluate_claim(self, claim)

    def _kedi_run(self, expressions: Sequence[Expression], env: ValueEnv) -> Dict[str, Any]:
        return _model_calls._kedi_run(self, expressions, env)

    def _run_conversation_call(
        self,
        adapter: Any,
        prompt: PromptDraft,
        call: Callable[[AgentRunRequest], Any],
        *,
        instructions: Sequence[InstructionPart] = (),
        tools: Sequence[ToolSpec] = (),
        profile: AgentProfile,
        call_kind: Literal["produce", "invoke"],
        output: OutputContract,
        conversation_state: ConversationState | None = None,
        conversation_ticket: ConversationTurnTicket | None = None,
        lane_identity: str | None = None,
        retain_failed_turn: bool = False,
        direct: bool = False,
        native: bool = True,
    ) -> Any:
        """Assemble and execute one adapter-neutral request transaction."""
        return _conversation._run_conversation_call(
            self,
            adapter,
            prompt,
            call,
            instructions=instructions,
            tools=tools,
            profile=profile,
            call_kind=call_kind,
            output=output,
            conversation_state=conversation_state,
            conversation_ticket=conversation_ticket,
            lane_identity=lane_identity,
            retain_failed_turn=retain_failed_turn,
            direct=direct,
            native=native,
        )

    def _conversation_state_for_profile(
        self,
        profile: AgentProfile,
    ) -> ConversationState | None:
        return _conversation._conversation_state_for_profile(self, profile)

    def _reserve_conversation_turn(
        self,
        profile: AgentProfile,
        adapter: Any,
        tools: Sequence[ToolSpec],
    ) -> tuple[ConversationState | None, ConversationTurnTicket | None, str | None]:
        return _conversation._reserve_conversation_turn(self, profile, adapter, tools)

    @staticmethod
    def _cancel_conversation_turn(
        state: ConversationState | None,
        ticket: ConversationTurnTicket | None,
    ) -> None:
        return _conversation._cancel_conversation_turn(state, ticket)

    @staticmethod
    def _assert_profile_override_supported(profile: Any, adapter: Any) -> None:
        """Raise if the adapter can't honor a requested model/effort/mcp/settings override.

        Called on the main thread at the template call site so the error surfaces synchronously in
        both modes — symmetric with the tool guard in :meth:`_resolve_tool_specs`. ``_produce`` then
        only has to enter the override scope, never re-validate (which would defer the error to a
        worker in parallel mode).
        """
        from kedi.agent_adapter.hooks import HOOK_EVENT_NAMES
        from kedi.agent_adapter.meta import (
            SupportsProfileOverride,
            adapter_supports,
            declared_capabilities,
        )
        from kedi.agent_adapter.requirements import validate_adapter_requirements
        from kedi.agent_adapter.telemetry import adapter_shortname
        from kedi.agent_profile import MODEL_SETTING_KEYS, AgentProfileOverrideUnsupported
        from kedi.agent_profile.compaction import CompactionSettingsError
        from kedi.agent_profile.native import check_native_capabilities

        validate_adapter_requirements(
            adapter=adapter,
            requirements=profile.requirements,
            origins=dict(profile.requirement_origins),
        )
        check_native_capabilities(profile, adapter)
        if profile.fallback_models:
            validate_adapter_requirements(adapter=adapter, requirements=("model_fallback",))

        if profile.history_processing is not None and (
            profile.history_processing.processor is not None
            or profile.history_processing.condition is not None
        ):
            validate_adapter_requirements(adapter=adapter, requirements=("history_processing",))

        # A name Kedi does not know is one the selected adapter declares: a package adapter in
        # its capabilities, a JSON-RPC bridge in its handshake (negotiated, and checked by the
        # bridge adapter itself when the profile is entered).
        capabilities = declared_capabilities(adapter)
        model_settings: frozenset[str] = frozenset()
        if profile.package_model is not None:
            from kedi.agent_adapter.models import package_model_class

            # A package model runs only on the framework adapters its package names.
            model_class = package_model_class(profile.package_model, adapter_shortname(adapter))
            model_settings = frozenset(getattr(model_class, "kedi_settings", ()))
        foreign = sorted(set(profile.settings) - MODEL_SETTING_KEYS - model_settings)
        if foreign and not (capabilities is not None and capabilities.supports_settings is None):
            declared = capabilities.settings if capabilities is not None else frozenset()
            if undeclared := [name for name in foreign if name not in declared]:
                shortname = adapter_shortname(adapter)
                raise AgentProfileOverrideUnsupported(
                    f"adapter {shortname!r} does not take the settings {', '.join(undeclared)}"
                )

        if profile.settings.get("tool_reason") is True:
            capabilities = declared_capabilities(adapter)
            if capabilities is None or "tool_reason" not in capabilities.settings:
                shortname = adapter_shortname(adapter)
                raise AgentProfileOverrideUnsupported(
                    f"tool_reason is not supported by adapter {shortname!r}"
                )

        compaction = profile.compaction
        if compaction is not None and compaction.mode == "native" and profile.history is not True:
            raise CompactionSettingsError("native compaction requires history to be enabled")
        if profile.history is True and compaction is not None and compaction.mode == "native":
            if not adapter_supports(adapter, "native_compaction"):
                shortname = adapter_shortname(adapter)
                raise CompactionSettingsError(
                    f"native compaction is not supported by adapter {shortname!r}"
                )

        codemode = profile.codemode
        if codemode is not None and codemode.enabled:
            capabilities = declared_capabilities(adapter)
            if capabilities is None or not capabilities.supports("codemode"):
                shortname = adapter_shortname(adapter)
                raise AgentProfileOverrideUnsupported(
                    f"CodeMode is not supported by adapter {shortname!r}"
                )
            if codemode.submit_outputs and not capabilities.supports("codemode_submit_outputs"):
                shortname = adapter_shortname(adapter)
                raise AgentProfileOverrideUnsupported(
                    f"CodeMode submit_outputs is not supported by adapter {shortname!r}"
                )

        hooks = profile.hooks
        guards = profile.guards
        if (hooks is not None and hooks.active) or (guards is not None and guards.active):
            capabilities = declared_capabilities(adapter)
            shortname = adapter_shortname(adapter)
            if capabilities is None or capabilities.hooks is None:
                raise AgentProfileOverrideUnsupported(
                    f"Agent hooks are not supported by adapter {shortname!r}"
                )
            from kedi.agent_adapter.meta import HookCapabilityEvent

            # A guard runs as the last handler of its event's hook chain.
            events: tuple[HookCapabilityEvent, ...] = tuple(
                event
                for event in HOOK_EVENT_NAMES
                if (hooks is not None and hooks.handlers_for(event))
                or (guards is not None and guards.judges_for(event))
            )
            unsupported = capabilities.hooks.unsupported(events)
            if unsupported:
                names = ", ".join(unsupported)
                raise AgentProfileOverrideUnsupported(
                    f"Agent hook events {names} are not supported by adapter {shortname!r}"
                )

        if isinstance(adapter, SupportsProfileOverride):
            return
        if (
            profile.model is not None
            or profile.fallback_models is not None
            or profile.effort is not None
            or profile.mcp_servers
            or profile.settings
            or profile.compaction is not None
            or profile.codemode is not None
        ):
            raise AgentProfileOverrideUnsupported(
                "Active adapter does not support agent profile override "
                f"(requested model={profile.model!r}, effort={profile.effort!r}, "
                f"mcp_servers={profile.mcp_servers!r}, settings={dict(profile.settings)!r}, "
                f"compaction={profile.compaction!r}, codemode={profile.codemode!r})"
            )

    def call_mode(self, profile: Any, adapter: Any) -> Literal["direct", "agent"]:
        """How a call under ``profile`` runs on ``adapter``: its ``> adapter:`` (direct) or
        ``> agent:`` (agent), else the runtime's default. A harness only runs agents, whatever
        selected it (a profile built in code, or a session saved before modes existed)."""
        mode = getattr(profile, "mode", None)
        if mode is not None:
            return mode
        if getattr(adapter, "kind", None) == "agent-harness":
            return "agent"
        return self.default_mode

    def _check_direct(self, profile: Any, adapter: Any) -> None:
        """Reject a direct-mode call that needs an agent: an adapter without direct requests,
        or a setting only agent mode has (``K-AGENT-ONLY``)."""
        from kedi.agent_adapter.direct import SupportsDirectRequest, agent_only_settings
        from kedi.agent_adapter.telemetry import adapter_shortname

        if not isinstance(adapter, SupportsDirectRequest):
            name = adapter_shortname(adapter)
            raise KediExecutionError(
                f"{name!r} cannot make a direct request: it runs in agent mode. "
                f"Write > agent: {name}"
            )
        # An adapter may say what it was built with that only an agent run uses.
        features = getattr(adapter, "agent_only_features", None)
        own = cast("list[str]", features()) if callable(features) else []
        found = [*agent_only_settings(profile), *own]
        if found:
            raise KediExecutionError(
                f"{', '.join(found)} {'is an' if len(found) == 1 else 'are'} agent-mode "
                f"feature{'' if len(found) == 1 else 's'}, and this call runs in direct mode "
                "(one request). Select agent mode with > agent: pydantic, or > agent: langchain"
            )

    def _resolve_adapter(self, profile: Any) -> AgentAdapter[Any]:
        shortname = getattr(profile, "adapter_shortname", None)
        if shortname is None:
            if self.adapter is None:
                raise RuntimeError("No adapter provided to KediRuntime")
            return self.adapter
        package_adapter = getattr(profile, "package_adapter", None)
        if package_adapter is not None:
            return self._package_adapter(package_adapter, getattr(profile, "model", None))

        from kedi.agent_adapter.registry import adapter_factory, build_adapter, owns_connection

        adapter_shortname = (
            getattr(self.adapter, "shortname", None) if self.adapter is not None else None
        )
        selected_instance = self.adapter is not None and shortname == adapter_shortname
        if owns_connection(shortname) and not (
            selected_instance and getattr(profile, "agent_command", None) is None
        ):
            # A program's own `command:` launches its bridge; without one, a bridge instance
            # passed from Python (agent=JsonRpcAdapter(...)) serves it.
            return self._connection_adapter(shortname, profile)
        if selected_instance:
            return cast("AgentAdapter[Any]", self.adapter)

        model = getattr(profile, "model", None)
        if getattr(profile, "package_model", None) is not None:
            # The adapter cannot build a package's model from its id alone: each call's profile
            # override does, with the package that serves it.
            model = None
        elif model is None and getattr(self.adapter, "kind", None) == "agent-framework":
            from kedi.agent_adapter.adapters.lazy import LazyAdapter
            from kedi.agent_adapter.meta import SupportsProfileOverride

            if adapter_factory(shortname).kind == "agent-framework":
                if isinstance(self.adapter, LazyAdapter):
                    model = self.adapter.configured_model
                elif isinstance(self.adapter, SupportsProfileOverride):
                    model = self.adapter.default_model()
        cache_key = (shortname, model)
        selected = self._selected_adapters.get(cache_key)
        if selected is None:
            selected = build_adapter(shortname, model)
            self._selected_adapters[cache_key] = selected
        return selected

    def _package_adapter(self, package_adapter: Any, model: str | None) -> AgentAdapter[Any]:
        """The adapter an imported package declares, built once per model and closed with us."""

        from kedi.agent_adapter.registry import build_package_adapter

        cache_key = (package_adapter, model)
        with self._connection_lock:
            selected = self._package_adapter_instances.get(cache_key)
            if selected is None:
                selected = build_package_adapter(package_adapter, model)
                self._package_adapter_instances[cache_key] = selected
        return selected

    def _connection_adapter(self, shortname: str, profile: Any) -> AgentAdapter[Any]:
        """The adapter for a profile's connection command, launched once and closed with us."""

        import shlex

        from kedi.agent_adapter.registry import build_adapter

        command = getattr(profile, "agent_command", None)
        if command is None:
            raise KediExecutionError(f"> agent: {shortname}: needs a connection with 'command'")
        parts = tuple(shlex.split(command) if isinstance(command, str) else command)
        model = getattr(profile, "model", None)
        cache_key = (shortname, model, parts)
        with self._connection_lock:
            selected = self._connection_adapters.get(cache_key)
            if selected is None:
                selected = build_adapter(shortname, model, command=parts)
                self._connection_adapters[cache_key] = selected
        return selected

    @staticmethod
    def _concrete_adapter(adapter: AgentAdapter[Any]) -> AgentAdapter[Any]:
        from kedi.agent_adapter.adapters.lazy import concrete_adapter

        return cast("AgentAdapter[Any]", concrete_adapter(adapter))

    def _direct_tool_specs(self, profile: Any) -> tuple[Any, ...]:
        """The tools a direct-mode call offers: the ones it names, approved per call."""
        return _tool_binding._direct_tool_specs(self, profile)

    def _resolve_tool_specs(self, profile: Any, adapter: Any) -> tuple[Any, ...]:
        """Resolve a template's tools to fully-bound ToolSpecs (on the main thread, in scope).

        Returns () when the template has no tools. Raises if the adapter cannot register tools or
        a named tool is unknown — surfaced synchronously at the call site, not deferred.
        """
        return _tool_binding._resolve_tool_specs(self, profile, adapter)

    def _resolve_agent_tool_specs(
        self,
        profile: Any,
        adapter: Any,
        *,
        artifact_manager: ArtifactManager | None = None,
        messages_parent: bool = False,
    ) -> tuple[Any, ...]:
        """Resolve explicit Kedi tools plus the opt-in project-local skill tools."""
        return _tool_binding._resolve_agent_tool_specs(
            self,
            profile,
            adapter,
            artifact_manager=artifact_manager,
            messages_parent=messages_parent,
        )

    def _start_subagent(
        self,
        *,
        allowed_subagents: tuple[str, ...],
        subagent: str,
        task: str,
        final_schema: dict[str, Any] | None,
        output_state: SubagentOutputState | None = None,
        parent_profile: Any,
        parent_budget: "DelegationBudget",
        parent_concurrency: "DelegationConcurrency",
        subagent_definitions: Mapping[str, Any] | None = None,
        evaluated_profile: Any | None = None,
        retain_for_native_owner: bool = False,
    ) -> Any:
        return self._subagent_coordinator.start(
            allowed_subagents=allowed_subagents,
            subagent=subagent,
            task=task,
            final_schema=final_schema,
            output_state=output_state,
            parent_profile=parent_profile,
            parent_budget=parent_budget,
            parent_concurrency=parent_concurrency,
            subagent_definitions=subagent_definitions,
            evaluated_profile=evaluated_profile,
            retain_for_native_owner=retain_for_native_owner,
        )

    async def _wait_subagent(
        self,
        run_id: str,
        *,
        timeout: float | None = None,
    ) -> DelegationResult:
        return await self._subagent_coordinator.wait(run_id, timeout=timeout)

    def _cancel_subagent(self, run_id: str) -> bool:
        return self._subagent_coordinator.cancel(run_id)

    def _subagent_status(self, run_id: str) -> Any:
        return self._subagent_coordinator.status(run_id)

    def _new_subagent_concurrency(self) -> "DelegationConcurrency":
        return self._subagent_coordinator.new_concurrency()

    def subagents(self, *, parent: str) -> Any:
        """Open a program-controlled subagent scope for an async Python caller."""
        from kedi.agent_adapter.subagents.native import SubagentScope

        return SubagentScope(self, parent)

    def _evaluate_profile_definition(self, definition: Any) -> Any:
        from kedi.agent_profile.compile import build_capture_env
        from kedi.agent_profile.evaluation import eval_profile_definition

        return eval_profile_definition(self, definition, build_capture_env(self))

    @staticmethod
    def _adapter_uses_native_approvals(adapter: Any) -> bool:
        return _tool_binding._adapter_uses_native_approvals(adapter)

    def _skill_base_dir(self) -> Path:
        """Resolve the project base beside the executed Kedi source."""
        return _tool_binding._skill_base_dir(self)

    @staticmethod
    def _skills_settings(profile: Any) -> Any:
        return _tool_binding._skills_settings(profile)

    def _agent_instruction_parts(self, profile: Any, adapter: Any) -> tuple[Any, ...]:
        """Resolve cache-stable instruction fragments with explicit provenance."""
        return _tool_binding._agent_instruction_parts(self, profile, adapter)

    def _agent_instructions(self, profile: Any, adapter: Any) -> str | None:
        """Append enabled runtime contracts without replacing user instructions."""
        return _tool_binding._agent_instructions(self, profile, adapter)

    def _artifact_contract_needed(
        self,
        profile: Any,
        adapter: Any,
        *,
        has_tools: bool,
    ) -> bool:
        """Choose a cache-stable artifact contract from static call capabilities."""
        return _tool_binding._artifact_contract_needed(self, profile, adapter, has_tools=has_tools)

    def _register_outstanding(self, future: Any) -> None:
        from kedi._durability import _requested
        from kedi.agent_adapter.subagents.groups import register_process_future

        register_process_future(future)
        _requested(future)
        owner = self._outstanding_owner()
        with self._outstanding_lock:
            self._outstanding.setdefault(owner, []).append(future)
            if in_python():
                self._asked_by_python.add(future)
            failed = owner in self._failed_owners
        if failed:
            # The owner's drain already saw a failure: new work does not start.
            future.cancel()

    def _caught(self, errors: Iterable[BaseException]) -> None:
        """The program's Python caught these errors: the run does not raise them as it ends."""
        found = [cause for error in errors for cause in causes(error)]
        if found:
            with self._outstanding_lock:
                self._caught_errors.setdefault(self._outstanding_owner(), []).extend(found)

    def _is_caught(self, owner: object, error: BaseException) -> bool:
        with self._outstanding_lock:
            return any(error is caught for caught in self._caught_errors.get(owner, ()))

    def _outstanding_owner(self) -> object:
        scope = self._processing_scope.get()
        if scope is not None:
            return scope.work_owner
        invocation_id = self._invocation_id.get()
        if invocation_id is not None:
            return invocation_id
        return ("unscoped", id(self), get_ident())

    @property
    def _procedures(self) -> dict[str, Callable[..., Any]]:
        scope = self._processing_scope.get()
        return scope.procedures if scope is not None else self._root_procedures

    @_procedures.setter
    def _procedures(self, value: dict[str, Callable[..., Any]]) -> None:
        scope = self._processing_scope.get()
        if scope is not None:
            scope.procedures = value
        else:
            self._root_procedures = value

    @property
    def _type_env_stack(self) -> list[dict[str, Any]]:
        scope = self._processing_scope.get()
        return scope.types if scope is not None else self._root_type_env_stack

    @_type_env_stack.setter
    def _type_env_stack(self, value: list[dict[str, Any]]) -> None:
        scope = self._processing_scope.get()
        if scope is not None:
            scope.types = value
        else:
            self._root_type_env_stack = value

    def drain(self, *, failed: bool = False) -> None:
        """Await every scheduled produce Future (parallel mode) at the end of an invocation.

        On success every scheduled template runs, consumed or not, so its side effects fire.
        Once a failure is seen - the invocation's body raised (``failed``) or a drained job
        failed - this invocation's jobs that have not started are cancelled and new ones do not
        start; running jobs finish. The first failure in scheduling order is raised and the
        others are logged; never silently swallowed, but for those the program's Python caught.
        Loops until no new work appears (a drained template may have scheduled more).
        """
        import logging
        from concurrent.futures import CancelledError

        from kedi.engine import waiting

        owner = self._outstanding_owner()
        failures: list[BaseException] = []
        closed = False

        def cancel_unstarted() -> None:
            with self._outstanding_lock:
                if closed:
                    # A Future wakes its waiters before running its callbacks: this one fired
                    # after the drain ended, and the owner key may already serve the next run.
                    return
                self._failed_owners.add(owner)
                queued = [*drained, *self._outstanding.get(owner, ())]
            for future in queued:
                future.cancel()  # a no-op once the job runs or is done

        def on_done(future: Any) -> None:
            if future.cancelled() or future in self._asked_by_python:
                return
            error = future.exception()
            if error is not None and not self._is_caught(owner, error):
                cancel_unstarted()

        drained: list[Any] = []
        try:
            if failed:
                cancel_unstarted()
            while True:
                with self._outstanding_lock:
                    pending = self._outstanding.pop(owner, [])
                    drained.extend(pending)
                if not pending:
                    break
                for fut in pending:
                    fut.add_done_callback(on_done)
                with waiting(*pending):
                    for fut in pending:
                        try:
                            fut.result()
                        except BaseException as failure:  # noqa: BLE001 - raised after every future is awaited
                            if isinstance(failure, CancelledError):
                                with self._outstanding_lock:
                                    if owner in self._failed_owners:
                                        # Cancelled here after a failure, or failed on a job cancelled here.
                                        continue
                            failures.append(failure)
        finally:
            with self._outstanding_lock:
                # The unscoped owner key is reused by the next run on this thread.
                closed = True
                self._failed_owners.discard(owner)
                caught = {id(error) for error in self._caught_errors.pop(owner, ())}
        failures = [failure for failure in failures if id(failure) not in caught]
        for failure in failures[1:]:
            logging.getLogger("kedi").error(
                "Suppressed additional template failure during drain: %r", failure
            )
        if failures:
            raise failures[0]
