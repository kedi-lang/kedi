from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from pydantic import TypeAdapter

from kedi.agent_adapter.adapters.lazy import concrete_adapter
from kedi.agent_adapter.events import bind_agent_run, current_agent_run_identity
from kedi.agent_adapter.hooks import prepared_prompt
from kedi.agent_adapter.invocation import observe_invocations
from kedi.agent_adapter.meta import AdapterCapabilities
from kedi.agent_adapter.request.context import (
    conversation_sandbox_scope,
    notify_request_observers,
    subagent_entry_scope,
    take_task_instructions,
)
from kedi.agent_adapter.subagents import (
    _NO_TYPED_OUTPUT,
    DelegationResult,
    SubagentConversationContext,
    SubagentExecutionRequest,
    SubagentOutputState,
    SubagentTurn,
    SupportsSubagentExecution,
    effective_final_schema,
    validate_structured_result,
    wrapped_final_schema,
)
from kedi.agent_adapter.subagents.budget import DelegationBudget, DelegationConcurrency
from kedi.agent_adapter.subagents.context import SubagentExecutionContext, _subagent_execution_scope
from kedi.agent_adapter.subagents.control import RunInterrupted, live_input_scope
from kedi.agent_adapter.subagents.runs import SubagentCancelled, SubagentCompleted, SubagentFailed
from kedi.agent_adapter.subagents.safety import SubagentSafetyCeiling
from kedi.agent_adapter.telemetry import current_tool_call_name
from kedi.agent_adapter.tools.execution import with_approval_policies
from kedi.agent_adapter.tools.scope import required_tool_call_scope
from kedi.errors import KediExecutionError, KediTraceFrame
from kedi.telemetry import TelemetrySpan, current_span
from kedi.telemetry import span as telemetry_span

if TYPE_CHECKING:
    from kedi.agent_adapter.request.models import RenderedRequest
    from kedi.agent_adapter.subagents.coordinator import SubagentCoordinator


def _subagent_run_span(
    attributes: Mapping[str, Any],
) -> AbstractContextManager[TelemetrySpan]:
    current = current_span()
    tool_name = current_tool_call_name()
    profile = attributes.get("kedi.subagent.profile")
    span_name = f"{profile} run" if isinstance(profile, str) and profile else "subagent run"
    if current.is_recording() and tool_name in _DELEGATION_TOOL_NAMES:
        current.update_name(span_name)
        current.set_attribute("kedi.operation.name", "run_agent")
        current.set_attribute("gen_ai.operation.name", "invoke_agent")
        for key, value in attributes.items():
            if isinstance(value, (bool, str, int, float)):
                current.set_attribute(key, value)
        return nullcontext(current)
    return telemetry_span(
        "agent",
        span_name,
        "run_agent",
        attributes={
            key: value
            for key, value in attributes.items()
            if isinstance(value, (bool, str, int, float))
        },
    )


async def _execute_run(
    self: SubagentCoordinator,
    *,
    run_id: str,
    root_run_id: str,
    parent_run_id: str | None,
    child_depth: int,
    definition: Any,
    evaluated_profile: Any | None,
    subagent: str,
    task: str,
    final_schema: dict[str, Any] | None,
    output_state: SubagentOutputState | None,
    parent_profile: Any,
    parent_ceiling: SubagentSafetyCeiling,
    budgets: tuple[DelegationBudget, ...],
    concurrency: DelegationConcurrency,
    stack: tuple[tuple[str, str], ...],
    conversation_id: str,
) -> DelegationResult:
    active_agent_run = current_agent_run_identity()
    event_parent_run_id = parent_run_id or (
        active_agent_run.run_id if active_agent_run is not None else None
    )
    token = self._deps.active_stack.set((*stack, (run_id, subagent)))
    budget_token = self._budget_stack.set(budgets)
    concurrency_token = self._concurrency.set(concurrency)
    safety_token = None
    with _subagent_run_span(
        {
            "kedi.subagent.run_id": run_id,
            "kedi.subagent.root_run_id": root_run_id,
            "kedi.subagent.profile": subagent,
            "kedi.subagent.depth": child_depth,
            "kedi.subagent.structured_output": final_schema is not None,
        },
    ) as span:
        if parent_run_id is not None:
            span.set_attribute("kedi.subagent.parent_run_id", parent_run_id)
        try:
            child_profile = (
                evaluated_profile
                if evaluated_profile is not None
                else self._deps.evaluate_profile(definition)
            )
            enforcement = getattr(parent_profile, "_hook_enforcement", None)
            if enforcement is not None and enforcement.active:
                child_hooks = getattr(child_profile, "hooks", None)
                child_profile = replace(
                    child_profile,
                    hooks=enforcement.compose_enforced(child_hooks),
                    _hook_enforcement=enforcement,
                )
            guard_enforcement = getattr(parent_profile, "_guard_enforcement", None)
            if guard_enforcement is not None and guard_enforcement.active:
                child_guards = getattr(child_profile, "guards", None)
                child_profile = replace(
                    child_profile,
                    guards=(
                        guard_enforcement
                        if child_guards is None
                        else guard_enforcement.merge(child_guards)
                    ),
                    _guard_enforcement=guard_enforcement,
                )
            if child_profile.guards is not None and child_profile.guards.output:
                # An output guard holds the program's own request. A child's output reaches
                # its parent as the delegation's result, which a post_tool_use guard holds.
                child_profile = replace(
                    child_profile, guards=replace(child_profile.guards, output=())
                )
            child_profile, child_ceiling = parent_ceiling.constrain_child(child_profile)
            uses_profile_output = final_schema is None and child_profile.output_type is not None
            final_schema = effective_final_schema(child_profile, final_schema)
            if output_state is None and uses_profile_output:
                output_state = SubagentOutputState(
                    TypeAdapter(cast(Any, child_profile.output_type))
                )
            span.set_attribute(
                "kedi.subagent.structured_output",
                final_schema is not None,
            )
            # The child runs on the adapter a lazy wrapper resolves to; check that one (K17).
            child_adapter = concrete_adapter(self._deps.resolve_adapter(child_profile))
            if not isinstance(child_adapter, SupportsSubagentExecution):
                raise KediExecutionError(
                    f"Adapter {getattr(child_adapter, 'shortname', type(child_adapter).__name__)!r} "
                    "does not implement Kedi child execution"
                )
            model = child_profile.model or child_adapter.telemetry_model_name()
            self.runs.describe(
                run_id,
                adapter_shortname=child_adapter.shortname,
                model=model,
                structured_output=final_schema is not None,
            )
            span.set_attribute("kedi.subagent.adapter", child_adapter.shortname)
            if model is not None:
                span.set_attribute("gen_ai.request.model", model)
            self._deps.assert_profile_override_supported(child_profile, child_adapter)
            with live_input_scope(self._controls[run_id]):
                child_tools = self._deps.resolve_tools(child_profile, child_adapter)
            if not _uses_native_approvals(child_adapter):
                # Native-approval adapters apply the ceiling from subagent_scope; for the
                # others Kedi's tool wrappers are the only approval boundary.
                child_tools = tuple(
                    with_approval_policies(
                        tool,
                        parent_ceiling.approval_policies,
                        adapter_shortname=child_adapter.shortname,
                    )
                    for tool in child_tools
                )
            from kedi.run_budget import assert_run_budget_supported, run_budget_scope

            with run_budget_scope(child_profile.run_budget):
                assert_run_budget_supported(
                    child_adapter,
                    opaque_tools=bool(child_profile.mcp_servers),
                )
            self._assert_token_limits_supported(child_adapter)
            # The child's model gets one instructions text; the parts it is made of (the task's
            # template rules, then its profile's) are what its request shows.
            instruction_parts = (
                *take_task_instructions(),
                *self._deps.instruction_parts_for_profile(child_profile, child_adapter),
            )
            instructions = "\n\n".join(part.content for part in instruction_parts) or None
            conversation = self._conversation_context(conversation_id)
            control = self._controls[run_id]
            safety_token = self._safety_ceiling.set(child_ceiling)
            with (
                live_input_scope(control),
                bind_agent_run(
                    run_id,
                    parent_run_id=event_parent_run_id,
                    agent_name=subagent,
                ),
            ):
                with run_budget_scope(child_profile.run_budget):
                    with observe_invocations(
                        lambda usage: self._record_and_assert_usage(run_id, span, usage)
                    ):
                        attempt_task = task
                        while True:
                            if output_state is not None:
                                output_state.typed_output = _NO_TYPED_OUTPUT
                            revision = control.begin_attempt()
                            inputs = control.take_pending()
                            if inputs:
                                attempt_task = (
                                    attempt_task
                                    + "\n\n"
                                    + "\n\n".join(item.render() for item in inputs)
                                )
                            try:
                                with live_input_scope(control, revision=revision):
                                    result = await self._run_child(
                                        run_id=run_id,
                                        subagent=subagent,
                                        task=attempt_task,
                                        final_schema=final_schema,
                                        output_state=output_state,
                                        adapter=child_adapter,
                                        profile=child_profile,
                                        tools=child_tools,
                                        instructions=instructions,
                                        instruction_parts=instruction_parts,
                                        approval_ceiling=parent_ceiling.approval_policies,
                                        conversation=conversation,
                                    )
                            except RunInterrupted:
                                await self.stop_descendants(run_id)
                                conversation.resume_state.update(conversation.result_state)
                                attempt_task = "Continue with the updated task input."
                                continue
                            self._assert_usage_limits(run_id)
                            if self.runs.get(run_id).status != "running":
                                raise asyncio.CancelledError

                            def publish() -> None:
                                self._record_success(
                                    conversation_id=conversation_id,
                                    run_id=run_id,
                                    task=task,
                                    result=result,
                                    adapter_state=conversation.result_state,
                                )
                                completed = self.runs.transition(run_id, "completed")
                                self.events.append(SubagentCompleted(completed))

                            if control.try_finish(revision, publish):
                                break
                            if control.revision != revision:
                                await self.stop_descendants(run_id)
                            conversation.resume_state.update(conversation.result_state)
                            attempt_task = "Continue with the additional task input."
            self._persist_state()
            span.set_attribute("kedi.subagent.status", "completed")
            return result
        except asyncio.CancelledError as exc:
            self._controls[run_id].close()
            if self.runs.get(run_id).status == "running":
                cancelled = self.runs.transition(run_id, "cancelled", error=exc)
                self.events.append(SubagentCancelled(cancelled))
                span.set_attribute("kedi.subagent.status", "cancelled")
            else:
                span.set_attribute("kedi.subagent.status", "timed_out")
            self._deactivate_conversation(conversation_id, run_id)
            self._persist_state()
            await self.stop_descendants(run_id)
            raise
        except BaseException as exc:
            self._controls[run_id].close()
            current = self.runs.get(run_id)
            if current.status == "running":
                failed = self.runs.transition(run_id, "failed", error=exc)
                self.events.append(SubagentFailed(failed))
                span.set_attribute("kedi.subagent.status", "failed")
            else:
                span.set_attribute("kedi.subagent.status", current.status)
            self._deactivate_conversation(conversation_id, run_id)
            self._persist_state()
            try:
                await self.stop_descendants(run_id)
            except Exception as cleanup_error:
                raise exc from cleanup_error
            raise
        finally:
            run = self.runs.get(run_id)
            assert run.started_at is not None
            assert run.finished_at is not None
            span.set_attribute(
                "kedi.subagent.duration_ms",
                (run.finished_at - run.started_at) * 1000,
            )
            if safety_token is not None:
                self._safety_ceiling.reset(safety_token)
            self._release_slot(concurrency)
            self._concurrency.reset(concurrency_token)
            self._budget_stack.reset(budget_token)
            self._deps.active_stack.reset(token)


async def _run_child(
    self: SubagentCoordinator,
    *,
    run_id: str,
    subagent: str,
    task: str,
    final_schema: dict[str, Any] | None,
    output_state: SubagentOutputState | None,
    adapter: SupportsSubagentExecution,
    profile: Any,
    tools: tuple[Any, ...],
    instructions: str | None,
    instruction_parts: tuple[Any, ...],
    approval_ceiling: tuple[Any, ...],
    conversation: SubagentConversationContext,
) -> DelegationResult:
    remaining = self.usage_limits.remaining(self.runs.get(run_id))
    if remaining.request_limit == 0:
        raise KediExecutionError("Subagent request_limit exhausted; task was not restarted")
    run_kwargs = dict(adapter.subagent_run_kwargs(remaining))
    if instructions is not None:
        run_kwargs["instructions"] = instructions

    request = SubagentExecutionRequest(
        profile=profile,
        tools=tools,
        instructions=instructions,
        approval_ceiling=approval_ceiling,
        usage_limits=remaining,
        output_state=output_state,
        conversation=conversation,
    )
    effective_task = task
    if conversation.turns and not bool(getattr(adapter, "supports_native_subagent_resume", False)):
        effective_task = _task_with_verified_history(conversation.turns, task)
    execution_context = SubagentExecutionContext(
        run_id=run_id,
        profile=profile,
        conversation_id=conversation.conversation_id,
    )
    with (
        self._deps.trace_frame(KediTraceFrame(kind="subagent", label=f"delegate {subagent}")),
        _subagent_execution_scope(execution_context),
        adapter.subagent_scope(request),
        # The child runs inside the parent's request, which is not its own: neither are the
        # tools that request requires (its `@` captures); the child's own tools are.
        subagent_entry_scope(),
        required_tool_call_scope(tools),
        # Its CodeMode sandboxes are its own, for its run: not its parent's slots or checkpoint.
        conversation_sandbox_scope(None),
    ):
        schema = None if final_schema is None else wrapped_final_schema(final_schema)
        async with prepared_prompt(adapter, effective_task) as text:
            notify_request_observers(
                lambda: _child_request(adapter, profile, tools, instruction_parts, text, schema)
            )
            if schema is None:
                task_summary = await adapter.invoke(prompt=text, **run_kwargs)
                return DelegationResult(
                    run_id=run_id,
                    subagent=subagent,
                    task_summary=task_summary,
                )

            produced = await adapter.produce_subagent(
                template=text,
                output_schema=schema,
                **run_kwargs,
            )
        result = validate_structured_result(produced, schema)
        if output_state is not None and output_state.typed_output is _NO_TYPED_OUTPUT:
            typed = output_state.validate_candidate(result["final_result"])
            result = validate_structured_result(
                {**result, "final_result": output_state.adapter.dump_python(typed, mode="json")},
                schema,
            )
            output_state.typed_output = typed
        return DelegationResult(
            run_id=run_id,
            subagent=subagent,
            task_summary=result["task_summary"],
            final_result=result["final_result"],
        )


def _uses_native_approvals(adapter: object) -> bool:
    capabilities = getattr(adapter, "capabilities", None)
    return isinstance(capabilities, AdapterCapabilities) and capabilities.supports(
        "native_approvals"
    )


def _task_with_verified_history(turns: tuple[SubagentTurn, ...], task: str) -> str:
    from kedi.agent_adapter.request_budget import project_media_payloads

    # A media capture is stored as a data URI; the child reads a short label, not base64.
    history, _ = project_media_payloads(
        [
            {
                "task": turn.task,
                "task_summary": turn.task_summary,
                "final_result": turn.final_result,
            }
            for turn in turns
        ]
    )
    return (
        "Continue the same child task using this verified prior conversation state:\n"
        f"{json.dumps(history, ensure_ascii=False)}\n\n"
        f"New task:\n{task}"
    )


_DELEGATION_TOOL_NAMES = frozenset({"delegate_task", "continue_subagent"})


def _child_request(
    adapter: Any,
    profile: Any,
    tools: tuple[Any, ...],
    instruction_parts: tuple[Any, ...],
    task: str,
    schema: dict[str, Any] | None,
) -> RenderedRequest:
    """The child's request as its model sees it: the request Kedi would make from the call's
    arguments, which an adapter builds with ``call_request``."""

    from kedi.agent_adapter.request.assembler import call_request
    from kedi.agent_adapter.request.models import JsonSchemaOutput, TextOutput

    output = TextOutput() if schema is None else JsonSchemaOutput(schema=schema)
    return call_request(
        prompt=task,
        output=output,
        instructions=instruction_parts,
        profile=profile,
        capabilities=getattr(adapter, "capabilities", None),
        tools=tools,
    ).render()
