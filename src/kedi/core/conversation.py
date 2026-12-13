from __future__ import annotations

from collections.abc import Generator
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Literal,
    Sequence,
)

from kedi.candidates import SpanCall, current_span_trace
from kedi.debugging import checkpoint, execution_frame, execution_observed, observation_only
from kedi.errors import KediExecutionError

if TYPE_CHECKING:
    from kedi.agent_adapter.conversation import (
        ConversationState,
        ConversationTurnTicket,
    )
    from kedi.agent_adapter.request import (
        AgentRunRequest,
        InstructionPart,
        OutputContract,
        PromptDraft,
    )
    from kedi.agent_adapter.tools.specs import ToolSpec
    from kedi.agent_profile import AgentProfile
    from kedi.core.runtime import KediRuntime


_PUBLISHED: ContextVar[dict[str, str] | None] = ContextVar("kedi_published_fields", default=None)


def snapshot_published_field(name: str, value: Any) -> None:
    fields = _PUBLISHED.get()
    if fields is not None and current_span_trace() is not None:
        fields[name] = repr(value)


@contextmanager
def _trace_call() -> Generator[SpanCall | None, None, None]:
    trace = current_span_trace()
    if trace is None:
        yield None
        return
    call = SpanCall("", ())
    trace.calls.append(call)
    token = _PUBLISHED.set({})
    try:
        yield call
    except Exception as exc:
        call.error = str(exc)
        raise
    finally:
        _PUBLISHED.reset(token)


def _run_conversation_call(
    self: KediRuntime,
    adapter: Any,
    prompt: PromptDraft,
    call: Callable[[AgentRunRequest], Any],
    **kwargs: Any,
) -> Any:
    """Model-lane safe points surround the entire conversation transaction."""
    env = self._current_env.get()
    if env is None:
        env = {}
    with execution_frame(self, "<model>", env):
        if execution_observed():
            payload: dict[str, Any] = {"rendered_input": prompt.content}
            if prompt.media:
                from dataclasses import asdict

                payload["media"] = [asdict(item.summary) for item in prompt.media]
            checkpoint(self, "model_input", payload=payload)
        try:
            with observation_only(), _trace_call() as recorded:
                result = _execute_conversation_call(
                    self, adapter, prompt, call, recorded=recorded, **kwargs
                )
                if recorded is not None:
                    fields = _PUBLISHED.get()
                    if fields and isinstance(result, dict):
                        items = (
                            f"{k!r}: {fields[k] if k in fields else repr(v)}"
                            for k, v in result.items()
                        )
                        recorded.output = "{" + ", ".join(items) + "}"
                    else:
                        recorded.output = str(result)
        except KediExecutionError as exc:
            # Nested tool failures were observed inside the transaction. Stop
            # only after its lock and other request-owned resources are released.
            checkpoint(self, "exception", payload=exc.original if exc.original is not None else exc)
            raise
        if execution_observed():
            checkpoint(self, "model_result", payload={"result": result})
        return result


def _execute_conversation_call(
    self: KediRuntime,
    adapter: Any,
    prompt: PromptDraft,
    call: Callable[[AgentRunRequest], Any],
    *,
    recorded: SpanCall | None = None,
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
    from functools import partial
    from uuid import uuid4

    from kedi.agent_adapter.hooks import HookRegistrationMixin, prepared_agent_hook_run
    from kedi.agent_adapter.request import (
        AdapterRunOutcome,
        ConversationCoordinates,
        RunRequestAssembler,
        media_summaries,
    )
    from kedi.agent_adapter.request.protocol import request_protocol
    from kedi.agent_adapter.request_budget import ModelRequestBudget
    from kedi.core.request_execution import execute_request

    frames = self.current_trace_frames()
    execute = partial(
        execute_request,
        adapter=adapter,
        call=call,
        profile=profile,
        tools=tools,
        budget=self._request_budget.get() or ModelRequestBudget(),
        artifacts=self.artifacts,
        source_frame=frames[-1] if frames else None,
        checkpoint_event=partial(checkpoint, self),
    )
    assembler = RunRequestAssembler()

    if prompt.media:
        from kedi.agent_adapter.request.media import require_media_input

        require_media_input(adapter)
    runtime_adapter: Any = adapter
    if isinstance(runtime_adapter, HookRegistrationMixin):
        hook_context = prepared_agent_hook_run(
            runtime_adapter, prompt.content, media=media_summaries(prompt.media)
        )
    else:
        hook_context = nullcontext(None)

    state = conversation_state
    from kedi.agent_adapter.request.context import (
        conversation_media_scope,
        conversation_sandbox_scope,
    )

    try:
        with (
            conversation_media_scope(state.media_namer if state is not None else None),
            conversation_sandbox_scope(state.sandbox_snapshots if state is not None else None),
            hook_context as prepared,
        ):
            if prepared is None:
                active_prompt = prompt
                run_id = f"agent_{uuid4().hex}"
            else:
                active_prompt = prompt.with_content(prepared.content)
                run_id = prepared.identity.run_id

            if recorded is not None:
                recorded.prompt = active_prompt.content
                recorded.media = media_summaries(active_prompt.media)

            if state is None:
                request = assembler.assemble(
                    prompt=active_prompt,
                    instructions=instructions,
                    conversation=None,
                    tool_specs=tools,
                    output=output,
                    run_id=run_id,
                    turn_sequence=0,
                    call_kind=call_kind,
                    direct=direct,
                    native=native,
                    protocol=request_protocol(getattr(adapter, "capabilities", None)),
                )
                return execute(request)

            from kedi.agent_adapter.conversation import SupportsConversationState
            from kedi.agent_adapter.request import SubmittedOutput
            from kedi.lang.compiler.environment import model_value

            capabilities = adapter.capabilities
            adapter_shortname = adapter.shortname
            if profile.history is True and not (
                capabilities.supports("stateful_history")
                and isinstance(adapter, SupportsConversationState)
            ):
                raise RuntimeError(
                    f"Adapter {adapter_shortname!r} does not support stateful history"
                )
            with state.adapter_turn(
                adapter_shortname,
                ticket=conversation_ticket,
                lane_identity=lane_identity,
                retain_failed_turn=retain_failed_turn,
            ) as conversation:
                coordinates = ConversationCoordinates(
                    session_id=conversation.session_id,
                    lane_identity=conversation.lane_identity,
                    cache_epoch=conversation.cache_epoch,
                    cache_key=conversation.cache_key,
                    history_count=len(state.snapshot()),
                )
                request = assembler.assemble(
                    prompt=active_prompt,
                    instructions=instructions,
                    conversation=coordinates,
                    tool_specs=tools,
                    output=output,
                    run_id=run_id,
                    turn_sequence=conversation.turn_sequence,
                    call_kind=call_kind,
                    direct=direct,
                    native=native,
                    protocol=request_protocol(getattr(adapter, "capabilities", None)),
                )
                adapter_scope = (
                    adapter.conversation_scope(conversation)
                    if capabilities.supports("stateful_history")
                    and isinstance(adapter, SupportsConversationState)
                    else nullcontext()
                )
                result = execute(
                    request,
                    resume_state=conversation.resume_state,
                    conversation_scope=adapter_scope,
                    live_conversation=conversation,
                )
                conversation.apply_outcome(
                    request.prompt.content,
                    AdapterRunOutcome(
                        value=result,
                        # Submitted fields are recorded as the cell results reported them:
                        # inline under the artifact threshold, as references above it.
                        portable_result=(
                            output.fields.history_records()
                            if isinstance(output, SubmittedOutput)
                            else model_value(result)
                        ),
                        continuation_state=conversation.result_state,
                        cleanup=conversation.cleanup,
                        cache_prefix_changed=conversation.cache_prefix_changed,
                    ),
                )
                return result
    except BaseException:
        if not retain_failed_turn:
            self._cancel_conversation_turn(state, conversation_ticket)
        raise


# A session's turns run in the session's own conversation (#248), whatever the program's
# history setting: the session is the conversation.
_SESSION_CONVERSATION: ContextVar[ConversationState | None] = ContextVar(
    "kedi_session_conversation", default=None
)


@contextmanager
def session_conversation(state: ConversationState) -> Generator[None, None, None]:
    """Run the calls made in this scope in ``state``, a session's own conversation."""

    token = _SESSION_CONVERSATION.set(state)
    try:
        yield
    finally:
        _SESSION_CONVERSATION.reset(token)


_EXAMPLE_CONVERSATION: ContextVar[ConversationState | None] = ContextVar(
    "kedi_example_conversation", default=None
)


@contextmanager
def example_conversation() -> Generator[None, None, None]:
    """Isolate history-enabled turns for one metric invocation."""
    from kedi.agent_adapter.conversation import ConversationState

    with closing(ConversationState()) as state:
        token = _EXAMPLE_CONVERSATION.set(state)
        parent = _SESSION_CONVERSATION.set(None)
        try:
            yield
        finally:
            _SESSION_CONVERSATION.reset(parent)
            _EXAMPLE_CONVERSATION.reset(token)


def _conversation_state_for_profile(
    self: KediRuntime,
    profile: AgentProfile,
) -> ConversationState | None:
    if (session := _SESSION_CONVERSATION.get()) is not None:
        return session
    if profile.history is False:
        return None
    if self.conversation_state is None and profile.history is not True:
        return None
    if (example := _EXAMPLE_CONVERSATION.get()) is not None:
        return example
    if self.conversation_state is not None:
        return self.conversation_state
    with self._conversation_state_lock:
        if self._implicit_conversation_state is None:
            from kedi.agent_adapter.conversation import ConversationState

            self._implicit_conversation_state = ConversationState(artifacts=self.artifacts)
        return self._implicit_conversation_state


def _reserve_conversation_turn(
    self: KediRuntime,
    profile: AgentProfile,
    adapter: Any,
    tools: Sequence[ToolSpec],
) -> tuple[ConversationState | None, ConversationTurnTicket | None, str | None]:
    state = self._conversation_state_for_profile(profile)
    if state is None:
        return None, None, None
    from kedi.agent_adapter.request import conversation_lane_identity

    lane_identity = conversation_lane_identity(adapter, profile, tools)
    return state, state.reserve_turn(), lane_identity


def _cancel_conversation_turn(
    state: ConversationState | None,
    ticket: ConversationTurnTicket | None,
) -> None:
    if state is not None and ticket is not None:
        state.cancel_turn(ticket)


def _retire_conversation_turn_after_failed_future(
    cls: type[KediRuntime],
    state: ConversationState | None,
    ticket: ConversationTurnTicket | None,
    completed: Any,
) -> None:
    """Release a reservation when an engine fails before or outside the job body."""

    failed = completed.cancelled() or completed.exception() is not None
    if failed:
        cls._cancel_conversation_turn(state, ticket)
