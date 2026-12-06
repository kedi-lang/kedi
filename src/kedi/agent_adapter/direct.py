"""Direct mode (#172): a model call is exactly one request.

No agent loop, no tools the program did not ask for, no hidden retries. A typed call asks for one
structured object: the provider's native structured output where it has one, else one output tool,
else instructions in the prompt.

Tools in direct mode are structured output too. The tools a statement may call (``> use:``) are
offered under one reserved optional key of the output object, a list of calls; Kedi validates the
whole answer, runs the calls after approval, and never sends their results back. They are offered
only where the statement already asks for an object: a template with a capture, or a typed
invoke. A plain text call and a claim offer none.

This module holds what does not depend on the framework: the output object and its schema, how an
answer is read, and how the calls run. Each framework adapter sends the request.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, TypeAdapter, ValidationError

if TYPE_CHECKING:
    from kedi.agent_adapter.approvals.policy import ApprovalPolicy
    from kedi.agent_adapter.request import AgentRunRequest
    from kedi.agent_adapter.tools.specs import ToolSpec
    from kedi.agent_profile import AgentProfile
    from kedi.streams import StreamBuffer

# The output object's key for the calls of uncaptured tools.
TOOL_CALLS_KEY = "kedi_tool_calls"
# Where a non-object value sits in the output object.
WRAPPED_KEY = "response"
OUTPUT_NAME = "final_result"

T = TypeVar("T")


class DirectAnswerError(ValueError):
    """The answer of a direct request did not validate; ``> retries:`` may ask again."""

    def __init__(self, message: str, *, answer: str) -> None:
        super().__init__(message)
        self.answer = answer


class DirectRetriesExhausted(ValueError):
    """Every attempt of a direct request answered with an invalid object."""

    def __init__(self, error: DirectAnswerError, *, attempts: int) -> None:
        super().__init__(
            f"The model's answer did not validate after {attempts} attempt"
            f"{'' if attempts == 1 else 's'}: {error}. Its last answer: {error.answer[:2000]}"
        )
        self.answer = error.answer
        self.attempts = attempts


@dataclass(frozen=True)
class DirectOutput:
    """What one direct request asks for, and how its answer is read.

    ``output_type`` ``None`` asks for text. Otherwise the request asks for ``json_schema``: the
    type's object, under ``WRAPPED_KEY`` when the type is not an object, with ``TOOL_CALLS_KEY``
    when ``tools`` are offered.
    """

    output_type: Any | None
    json_schema: Mapping[str, Any] | None
    wrapped: bool
    tools: tuple[ToolSpec, ...]
    # A template's fields, by name, when the output is a template's object.
    fields: Mapping[str, Any] | None = None
    # The buffer a ``Stream[str]`` call publishes this text request's deltas to: passed by the
    # capturing call, so a nested call never writes into another call's stream.
    stream: StreamBuffer | None = None

    @property
    def text(self) -> bool:
        return self.output_type is None


@runtime_checkable
class SupportsDirectRequest(Protocol):
    """A framework adapter that makes direct-mode requests."""

    def direct_sync(
        self,
        *,
        prompt: str,
        output: DirectOutput,
        instructions: str | None = None,
        retries: int = 0,
    ) -> Any: ...


def lower_direct_request_sync(
    adapter: SupportsDirectRequest,
    request: AgentRunRequest,
    *,
    tools: Sequence[ToolSpec] = (),
    retries: int = 0,
    stream: StreamBuffer | None = None,
) -> Any:
    """Make ``request`` one direct request (plus ``retries`` corrections). A text request of a
    ``Stream[str]`` call publishes its deltas to ``stream``."""

    from kedi.agent_adapter.request import (
        SchemaOutput,
        TextOutput,
        TypedOutput,
        agent_run_request_scope,
    )

    contract = request.output
    if isinstance(contract, TextOutput):
        output = replace(direct_output(None), stream=stream)
    elif isinstance(contract, SchemaOutput):
        from kedi.agent_adapter.output_schema import build_output_model

        fields = dict(contract.schema)
        output = replace(direct_output(build_output_model(fields), tools), fields=fields)
    else:
        # CodeMode's submitted outputs belong to agent mode, refused before any request.
        assert isinstance(contract, TypedOutput)
        output = direct_output(contract.output_type, tools)
    with agent_run_request_scope(request):
        return adapter.direct_sync(
            prompt=request.prompt.content,
            output=output,
            instructions=request.instruction_text,
            retries=retries,
        )


def direct_output(output_type: Any | None, tools: Sequence[ToolSpec] = ()) -> DirectOutput:
    """The output of a direct request for ``output_type`` (``None``: text), offering ``tools``."""

    if output_type is None:
        return DirectOutput(output_type=None, json_schema=None, wrapped=False, tools=())
    schema = TypeAdapter(output_type).json_schema()
    wrapped = not _is_object_model(output_type)
    if wrapped:
        defs = schema.pop("$defs", None)
        schema = {
            "type": "object",
            "properties": {WRAPPED_KEY: schema},
            "required": [WRAPPED_KEY],
            **({"$defs": defs} if defs else {}),
        }
    offered = tuple(tools)
    if offered:
        schema = _with_tool_calls(schema, offered)
    return DirectOutput(output_type=output_type, json_schema=schema, wrapped=wrapped, tools=offered)


def read_answer(
    output: DirectOutput, data: Any, *, answer: str
) -> tuple[Any, list[tuple[ToolSpec, dict[str, Any]]]]:
    """The value of a direct answer and the validated calls it asks for."""

    from kedi.agent_adapter.request.media import media_validation_context

    assert output.output_type is not None
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as exc:
            raise DirectAnswerError(f"The answer is not JSON: {exc}", answer=answer) from exc
    if not isinstance(data, dict):
        raise DirectAnswerError("The answer is not a JSON object", answer=answer)
    fields = dict(data)
    raw_calls = fields.pop(TOOL_CALLS_KEY, None) if output.tools else None
    try:
        value = TypeAdapter(output.output_type).validate_python(
            fields[WRAPPED_KEY] if output.wrapped else fields,
            context=media_validation_context(),
        )
    except KeyError as exc:
        raise DirectAnswerError(f"The answer has no {WRAPPED_KEY!r} field", answer=answer) from exc
    except ValidationError as exc:
        raise DirectAnswerError(str(exc), answer=answer) from exc
    return value, _calls(output.tools, raw_calls, answer=answer)


def _calls(
    tools: Sequence[ToolSpec], raw: Any, *, answer: str
) -> list[tuple[ToolSpec, dict[str, Any]]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise DirectAnswerError(f"{TOOL_CALLS_KEY} must be a list of calls", answer=answer)
    by_name = {tool.name: tool for tool in tools}
    calls: list[tuple[ToolSpec, dict[str, Any]]] = []
    for item in raw:
        name = item.get("tool") if isinstance(item, dict) else None
        tool = by_name.get(name) if isinstance(name, str) else None
        if tool is None:
            raise DirectAnswerError(
                f"{TOOL_CALLS_KEY} names no available tool: {item!r}; available: "
                f"{', '.join(sorted(by_name))}",
                answer=answer,
            )
        arguments = item.get("args")
        if not isinstance(arguments, dict):
            raise DirectAnswerError(f"The call of {name!r} has no 'args' object", answer=answer)
        if tool.argument_validator is not None:
            try:
                arguments = dict(tool.argument_validator(arguments))
            except Exception as exc:  # the validator's own error type, with its message
                raise DirectAnswerError(
                    f"Invalid arguments for {name!r}: {exc}", answer=answer
                ) from exc
        calls.append((tool, arguments))
    return calls


async def run_tool_calls(
    calls: Sequence[tuple[ToolSpec, dict[str, Any]]],
    *,
    profile: AgentProfile,
    adapter_shortname: str,
    ceilings: Sequence[ApprovalPolicy | None] = (),
) -> None:
    """Run the calls a direct answer asked for, in order, each as any Kedi tool call: its
    record, ``pre_tool_use`` hooks, the approval ceilings and its own policy, then its body.

    The results go nowhere: in direct mode the model never sees them. A denied or failing call
    fails the statement.
    """

    from kedi.agent_adapter.codemode.tool_specs import approval_policies
    from kedi.agent_adapter.tools.invoke import invoke_tool_call
    from kedi.agent_adapter.tools.specs import tool_approval_policy

    for tool, arguments in calls:
        await invoke_tool_call(
            tool,
            arguments,
            policies=approval_policies(
                tool_approval_policy(tool, profile.approval, arguments), ceilings
            ),
            adapter_shortname=adapter_shortname,
        )


async def send_with_fallback(
    candidates: Sequence[Callable[[], Awaitable[T]]],
    *,
    retries: int,
    stream: StreamBuffer | None,
) -> T:
    """The response of the first candidate request that succeeds: the primary model's, then each
    ``> fallback:`` model's, in order, as in agent mode.

    A transient provider error retries the same candidate up to ``retries`` times, then moves to
    the next one; any other error is raised. Once ``stream`` has published, nothing is sent again.
    """

    from kedi.agent_adapter.request_retry import transient_provider_error, wait_for_request_retry

    index = attempt = 0
    while True:
        attempt += 1
        try:
            return await candidates[index]()
        except Exception as exc:
            if stream is not None and stream.started:
                raise
            if await wait_for_request_retry(exc, attempt=attempt, retries=retries):
                continue
            if index + 1 == len(candidates) or not transient_provider_error(exc):
                raise
            index, attempt = index + 1, 0


def answer_text(value: Any) -> str:
    """How a direct answer is kept in history: text as it came, a value as compact JSON."""

    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    try:
        return json.dumps(TypeAdapter(type(value)).dump_python(value, mode="json"))
    except Exception:  # a value without a JSON form keeps its text form
        return str(value)


def retry_message(error: DirectAnswerError) -> str:
    return f"The answer did not validate: {error}. Answer again with a corrected object."


def agent_only_settings(profile: AgentProfile) -> list[str]:
    """The settings of ``profile`` that only agent mode has (``K-AGENT-ONLY``): what an agent's
    loop or session does, which one request has no place for."""

    from kedi.agent_profile import CodeModeSettings, SkillsSettings

    codemode = profile.codemode
    found = []
    if profile.hooks is not None and profile.hooks.active:
        found.append("> hooks:")
    if profile.mcp_servers:
        found.append("> mcp:")
    if profile.subagents or profile.subagent_bindings:
        found.append("> subagent:")
    if profile.max_agents is not None:
        found.append("> max_agents:")
    if profile.workflow_mode is not None or profile.workflow_tools is not None:
        found.append("> workflow:")
    skills = profile.skills
    if skills is True or (isinstance(skills, SkillsSettings) and skills.enabled):
        found.append("> skills:")
    if codemode is True or (isinstance(codemode, CodeModeSettings) and codemode.enabled):
        found.append("> codemode:")
    if profile.capabilities:
        found.append("> capability:")
    artifacts = profile.artifacts
    if artifacts is not None and artifacts.is_explicit and artifacts.enabled:
        found.append("> artifacts:")
    if profile.compaction is not None and profile.compaction.mode == "native":
        found.append("> history: compaction")
    if profile.history_processing is not None and profile.history_processing.processor is not None:
        found.append("> history: processor")
    return found


def _is_object_model(output_type: Any) -> bool:
    return inspect.isclass(output_type) and issubclass(output_type, BaseModel)


def _with_tool_calls(schema: dict[str, Any], tools: Sequence[ToolSpec]) -> dict[str, Any]:
    from kedi.agent_adapter.tools.specs import tool_parameters_schema

    schema = dict(schema)
    defs = dict(schema.pop("$defs", None) or {})
    variants = []
    described = []
    for tool in tools:
        params = _hoist(dict(tool_parameters_schema(tool)), defs, prefix=f"{tool.name}__")
        variants.append(
            {
                "type": "object",
                "title": f"{tool.name} call",
                "properties": {"tool": {"const": tool.name}, "args": params},
                "required": ["tool", "args"],
                "additionalProperties": False,
            }
        )
        described.append(f"{tool.name}: {tool.description}" if tool.description else tool.name)
    item = variants[0] if len(variants) == 1 else {"anyOf": variants}
    properties = dict(schema.get("properties") or {})
    properties[TOOL_CALLS_KEY] = {
        "anyOf": [{"type": "array", "items": item}, {"type": "null"}],
        "default": None,
        "description": (
            "Tool calls this request asks for, each run by the program after your answer; their "
            "results do not come back to you. Leave it null when the request asks for none. "
            "Tools: " + "; ".join(described)
        ),
    }
    schema["properties"] = properties
    if defs:
        schema["$defs"] = defs
    return schema


def _hoist(schema: dict[str, Any], defs: dict[str, Any], *, prefix: str) -> dict[str, Any]:
    """Move ``schema``'s ``$defs`` into ``defs`` under ``prefix``, rewriting its references."""

    own = schema.pop("$defs", None) or {}
    renamed = {name: f"{prefix}{name}" for name in own}

    def rewrite(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                target = ref.removeprefix("#/$defs/")
                node = {**node, "$ref": f"#/$defs/{renamed.get(target, target)}"}
            return {key: rewrite(value) for key, value in node.items()}
        if isinstance(node, list):
            return [rewrite(value) for value in node]
        return node

    for name, definition in own.items():
        defs[renamed[name]] = rewrite(definition)
    return rewrite(schema)


__all__ = [
    "SupportsDirectRequest",
    "lower_direct_request_sync",
    "OUTPUT_NAME",
    "TOOL_CALLS_KEY",
    "WRAPPED_KEY",
    "DirectAnswerError",
    "DirectOutput",
    "DirectRetriesExhausted",
    "agent_only_settings",
    "answer_text",
    "direct_output",
    "read_answer",
    "retry_message",
    "run_tool_calls",
]
