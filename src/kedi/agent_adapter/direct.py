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

from pydantic import BaseModel, TypeAdapter, ValidationError, create_model

from kedi.agent_adapter.output_schema import validate_answer

if TYPE_CHECKING:
    from kedi.agent_adapter.approvals.policy import ApprovalPolicy
    from kedi.agent_adapter.request import AgentRunRequest
    from kedi.agent_adapter.tools.specs import ToolSpec
    from kedi.agent_profile import AgentProfile
    from kedi.realtime.streams import FieldSink, StreamBuffer

# The output object's key for the calls of uncaptured tools.
TOOL_CALLS_KEY = "kedi_tool_calls"
# Where a non-object value sits in the output object.
WRAPPED_KEY = "response"
OUTPUT_NAME = "final_result"
# Claude's APIs refuse a request whose messages have tool calls, such as those of an agent's turns
# of the same conversation, and that defines no tools. A direct request then defines this one.
NO_TOOL_NAME = "no_tool"
NO_TOOL_DESCRIPTION = "Not available: this request takes no tool calls."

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
    # The buffer a ``Stream[str]`` call publishes this text request's deltas to, or the sink a
    # ``Stream[Report]`` call's fields settle in: passed by the capturing call, so a nested call
    # never writes into another call's stream.
    stream: StreamBuffer | FieldSink | None = None
    # `@` captures (#172): each field, with the tools whose call fills it. The answer holds the
    # call's arguments; the field holds the call's result.
    captures: tuple[tuple[str, tuple[ToolSpec, ...]], ...] = ()
    # A raw invoke's `@` capture (`[x @tool] << ...`): the whole answer is that capture's call.
    call: str | None = None
    # ``tool_reason``: a call of a tool that may need approval carries an optional ``reason``,
    # which goes to the approval, not to the tool.
    tool_reason: bool = False

    @property
    def text(self) -> bool:
        return self.output_type is None


@dataclass(frozen=True)
class DirectCall:
    """A tool call a direct answer asks for: under ``TOOL_CALLS_KEY``, or as the arguments of
    the `@` capture its result fills."""

    tool: ToolSpec
    arguments: dict[str, Any]
    capture: str | None = None
    # What the model wrote: a capture's arguments, or the ``{"tool", "args"}`` call it chose.
    written: Any = None
    # The ``reason`` the model gave for a call that may need approval (``tool_reason``).
    reason: str | None = None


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
    stream: StreamBuffer | FieldSink | None = None,
    captures: Mapping[str, Sequence[str]] | None = None,
) -> Any:
    """Make ``request`` one direct request (plus ``retries`` corrections). A text request of a
    ``Stream[str]`` call publishes its deltas to ``stream``, and a typed request of a
    ``Stream[Report]`` call, or a template's under ``early_fields``, its fields; ``captures``
    names the tools of a template's `@` captures."""

    from kedi.agent_adapter.approvals.reason import TOOL_REASON_INSTRUCTIONS, accepts_tool_reason
    from kedi.agent_adapter.request import (
        SchemaOutput,
        TextOutput,
        TypedOutput,
        agent_run_request_scope,
    )
    from kedi.agent_adapter.tools.capture_results import procedure_name
    from kedi.agent_profile.settings import tool_reason_enabled

    profile = getattr(adapter, "active_profile", None)
    reason = profile is not None and tool_reason_enabled(
        profile.settings, default=getattr(adapter, "tool_reason", False)
    )
    contract = request.output
    # A capture names its procedure; ``> tool:`` metadata may give the tool another name.
    by_name = {procedure_name(tool): tool for tool in tools}
    captured = tuple(
        (field, tuple(by_name[name] for name in names)) for field, names in (captures or {}).items()
    )
    if isinstance(contract, TextOutput) and captured:
        # `[x @tool] << ...`: the answer is the call.
        [(capture, alternatives)] = captured
        output = call_output(capture, alternatives, tool_reason=reason)
    elif isinstance(contract, TextOutput):
        output = replace(direct_output(None), stream=stream)
    elif isinstance(contract, SchemaOutput):
        from kedi.agent_adapter.output_schema import build_output_model

        fields = dict(contract.schema)
        if TOOL_CALLS_KEY in fields:
            raise ValueError(
                f"{TOOL_CALLS_KEY} is reserved for the tool calls of a direct answer; rename the "
                "capture (K-RESERVED-FIELD)"
            )
        plain = {key: value for key, value in fields.items() if key not in (captures or {})}
        # A template whose fields are all `@` captures asks for their calls only.
        model = build_output_model(plain) if plain else create_model("KediCaptures")
        output = replace(
            direct_output(model, tools, captured, tool_reason=reason), fields=fields, stream=stream
        )
    else:
        # CodeMode's submitted outputs belong to agent mode, refused before any request.
        assert isinstance(contract, TypedOutput)
        output = replace(
            direct_output(contract.output_type, tools, tool_reason=reason), stream=stream
        )
    instructions = request.instruction_text
    offered = [
        *output.tools,
        *(tool for _, alternatives in output.captures for tool in alternatives),
    ]
    if output.tool_reason and any(accepts_tool_reason(tool) for tool in offered):
        instructions = "\n\n".join(
            part for part in (instructions, TOOL_REASON_INSTRUCTIONS) if part
        )
    with agent_run_request_scope(request, output_schema=output.json_schema):
        return adapter.direct_sync(
            prompt=request.prompt.content,
            output=output,
            instructions=instructions,
            retries=retries,
        )


def direct_output(
    output_type: Any | None,
    tools: Sequence[ToolSpec] = (),
    captures: tuple[tuple[str, tuple[ToolSpec, ...]], ...] = (),
    *,
    tool_reason: bool = False,
) -> DirectOutput:
    """The output of a direct request for ``output_type`` (``None``: text), offering ``tools``:
    a captured tool's call is its capture's field, the others go under ``TOOL_CALLS_KEY``."""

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
    if captures:
        schema = _with_captures(schema, captures, reason=tool_reason)
    captured = {tool.name for _, alternatives in captures for tool in alternatives}
    offered = tuple(tool for tool in tools if tool.name not in captured)
    if offered:
        schema = _with_tool_calls(schema, offered, reason=tool_reason)
    return DirectOutput(
        output_type=output_type,
        json_schema=schema,
        wrapped=wrapped,
        tools=offered,
        captures=captures,
        tool_reason=tool_reason,
    )


def call_output(
    capture: str, alternatives: tuple[ToolSpec, ...], *, tool_reason: bool = False
) -> DirectOutput:
    """The output of a raw invoke's `@` capture: the whole answer is the tool's arguments, or
    for ``@a | @b`` one ``{"tool", "args"}`` choice (under ``WRAPPED_KEY``, since it is not an
    object)."""

    defs: dict[str, Any] = {}
    description = _capture_description(capture, alternatives)
    wrapped = len(alternatives) != 1
    if len(alternatives) == 1:
        schema: dict[str, Any] = {
            **_parameters(alternatives[0], defs, reason=tool_reason),
            "description": description,
        }
    else:
        choice = {"anyOf": [_call_variant(tool, defs, reason=tool_reason) for tool in alternatives]}
        schema = {
            "type": "object",
            "properties": {WRAPPED_KEY: {**choice, "description": description}},
            "required": [WRAPPED_KEY],
        }
    if defs:
        schema["$defs"] = defs
    return DirectOutput(
        output_type=dict,
        json_schema=schema,
        wrapped=wrapped,
        tools=(),
        captures=((capture, alternatives),),
        call=capture,
        tool_reason=tool_reason,
    )


def _json_text(text: str) -> str:
    """The JSON of a text answer. One rule for every adapter: an answer that starts with a
    fence is read up to its last closing fence (text after it is ignored, a missing one is
    tolerated). Text before the JSON is never removed."""

    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.rsplit("```", 1)[0]
    return stripped.strip()


def read_answer(output: DirectOutput, data: Any, *, answer: str) -> tuple[Any, list[DirectCall]]:
    """The value of a direct answer and the validated calls it asks for: each `@` capture's
    call, then the calls under ``TOOL_CALLS_KEY``. A call answer's value is the call itself."""

    from kedi.agent_adapter.request.media import media_validation_context

    assert output.output_type is not None
    if isinstance(data, str):
        try:
            data = json.loads(_json_text(data))
        except json.JSONDecodeError as exc:
            raise DirectAnswerError(f"The answer is not JSON: {exc}", answer=answer) from exc
    if not isinstance(data, dict):
        raise DirectAnswerError("The answer is not a JSON object", answer=answer)
    if output.call is not None:
        [(name, alternatives)] = output.captures
        raw = data.get(WRAPPED_KEY) if output.wrapped else data
        return data, [
            _captured_call(name, alternatives, raw, answer=answer, reason=output.tool_reason)
        ]
    fields = dict(data)
    raw_calls = fields.pop(TOOL_CALLS_KEY, None) if output.tools else None
    captured = [
        _captured_call(
            name, alternatives, fields.pop(name, None), answer=answer, reason=output.tool_reason
        )
        for name, alternatives in output.captures
    ]
    try:
        value = validate_answer(
            TypeAdapter(output.output_type),
            fields[WRAPPED_KEY] if output.wrapped else fields,
            context=media_validation_context(),
        )
    except KeyError as exc:
        raise DirectAnswerError(f"The answer has no {WRAPPED_KEY!r} field", answer=answer) from exc
    except ValidationError as exc:
        raise DirectAnswerError(str(exc), answer=answer) from exc
    return value, [
        *captured,
        *_calls(output.tools, raw_calls, answer=answer, reason=output.tool_reason),
    ]


def _captured_call(
    capture: str, alternatives: tuple[ToolSpec, ...], raw: Any, *, answer: str, reason: bool
) -> DirectCall:
    """The call of an `@` capture: the tool's arguments, or one ``{"tool", "args"}`` choice."""

    if len(alternatives) == 1:
        tool = alternatives[0]
        if not isinstance(raw, dict):
            raise DirectAnswerError(
                f"{capture!r} must hold the arguments of {tool.name!r}", answer=answer
            )
        arguments, given = _arguments(tool, raw, answer=answer, reason=reason)
        return DirectCall(tool, arguments, capture, raw, given)
    [call] = _calls(alternatives, [raw], answer=answer, field=capture, reason=reason)
    return replace(call, capture=capture, written=raw)


def _calls(
    tools: Sequence[ToolSpec],
    raw: Any,
    *,
    answer: str,
    reason: bool,
    field: str = TOOL_CALLS_KEY,
) -> list[DirectCall]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise DirectAnswerError(f"{field} must be a list of calls", answer=answer)
    by_name = {tool.name: tool for tool in tools}
    calls: list[DirectCall] = []
    for item in raw:
        name = item.get("tool") if isinstance(item, dict) else None
        tool = by_name.get(name) if isinstance(name, str) else None
        if tool is None:
            raise DirectAnswerError(
                f"{field} names no available tool: {item!r}; available: "
                f"{', '.join(sorted(by_name))}",
                answer=answer,
            )
        arguments = item.get("args")
        if not isinstance(arguments, dict):
            raise DirectAnswerError(f"The call of {name!r} has no 'args' object", answer=answer)
        values, given = _arguments(tool, arguments, answer=answer, reason=reason)
        calls.append(DirectCall(tool, values, written=item, reason=given))
    return calls


def _arguments(
    tool: ToolSpec, arguments: dict[str, Any], *, answer: str, reason: bool
) -> tuple[dict[str, Any], str | None]:
    """The tool's validated arguments, and the ``reason`` given for its approval."""

    from kedi.agent_adapter.approvals.reason import accepts_tool_reason, split_tool_reason

    given = None
    if reason and accepts_tool_reason(tool):
        try:
            arguments, given = split_tool_reason(arguments)
        except ValueError as exc:
            raise DirectAnswerError(f"{tool.name!r}: {exc}", answer=answer) from exc
    if tool.argument_validator is None:
        return arguments, given
    try:
        return dict(tool.argument_validator(arguments)), given
    except Exception as exc:  # the validator's own error type, with its message
        raise DirectAnswerError(
            f"Invalid arguments for {tool.name!r}: {exc}", answer=answer
        ) from exc


async def run_tool_calls(
    value: Any,
    calls: Sequence[DirectCall],
    *,
    profile: AgentProfile,
    adapter_shortname: str,
    ceilings: Sequence[ApprovalPolicy | None] = (),
    tool_reason: bool = False,
) -> Any:
    """Run the calls a direct answer asked for as any Kedi tool call, and return the answer's
    value with each `@` capture holding its call's result. Every call first goes through its
    record, ``pre_tool_use`` hooks, the approval ceilings and its own policy; then the bodies run,
    in order.

    The model never sees a result. A denied call fails the statement before any call ran, and a
    failing call fails it then; either way no capture is bound. The results of uncaptured calls
    are dropped.
    """

    from kedi.agent_adapter.codemode.tool_specs import approval_policies
    from kedi.agent_adapter.tools.invoke import prepare_tool_call
    from kedi.agent_adapter.tools.specs import tool_approval_policy

    prepared = [
        await prepare_tool_call(
            call.tool,
            call.arguments,
            policies=approval_policies(
                tool_approval_policy(call.tool, profile.approval, call.arguments), ceilings
            ),
            adapter_shortname=adapter_shortname,
            reason=call.reason,
            tool_reason_enabled=tool_reason,
        )
        for call in calls
    ]
    from kedi import _durability

    hook = _durability._active()
    captured: dict[str, Any] = {}
    for call, ready in zip(calls, prepared, strict=True):
        if hook is None:
            result = await ready.run()
        else:
            # A durability hook (#119) sees each call after its approval, before its body runs.
            result = await hook.tool_call(
                _durability._ToolCall(
                    "langchain" if adapter_shortname == "langchain" else "pydantic",
                    "direct",
                    _durability._frames(),
                    call.tool.name,
                    call.arguments,
                    None,
                    call.tool.risk,
                    fn=call.tool.fn,
                ),
                ready.run,
            )
        if call.capture is not None:
            captured[call.capture] = result
    if not captured:
        return value
    if not isinstance(value, BaseModel):
        # A raw invoke's call answer: only its capture binds.
        return captured
    from kedi.agent_adapter.output_schema import output_value

    names = [info.alias or name for name, info in type(value).model_fields.items()]
    return {**{name: output_value(value, name, None) for name in names}, **captured}


async def send_with_fallback(
    candidates: Sequence[Callable[[], Awaitable[T]]],
    *,
    retries: int,
    stream: StreamBuffer | FieldSink | None,
) -> T:
    """The response of the first candidate request that succeeds: the primary model's, then each
    ``> fallback:`` model's, in order, as in agent mode.

    A transient provider error retries the same candidate up to ``retries`` times, then moves to
    the next one; any other error is raised. Once ``stream`` has published, nothing is sent again.
    """

    from kedi.agent_adapter.request.retry import transient_provider_error, wait_for_request_retry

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


def written_answer(value: Any, calls: Sequence[DirectCall]) -> Any:
    """The model's own answer, as history keeps it: its fields, with each `@` capture holding
    the call it wrote and the other calls under ``TOOL_CALLS_KEY`` as it chose them. The calls'
    results never reached the model, so they stay out."""

    written = {call.capture: call.written for call in calls if call.capture is not None}
    chosen = [call.written for call in calls if call.capture is None]
    if chosen:
        written[TOOL_CALLS_KEY] = chosen
    elif not written or not isinstance(value, BaseModel):
        # Text, a typed value, or a raw invoke's call answer: already what the model wrote.
        return value
    if isinstance(value, BaseModel):
        return {**value.model_dump(mode="json", by_alias=True), **written}
    # A typed value under its wrapper, next to the calls it asked for.
    return {WRAPPED_KEY: TypeAdapter(type(value)).dump_python(value, mode="json"), **written}


def answer_text(value: Any) -> str:
    """How a direct answer is kept in history: text as it came, a value as compact JSON."""

    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    try:
        return json.dumps(TypeAdapter(type(value)).dump_python(value, mode="json"))
    except Exception:  # noqa: BLE001 - a value without a JSON form keeps its text form
        return str(value)


def one_output_call(arguments: Sequence[Any], *, answer: str) -> None:
    """Several output calls in one answer are one answer only when their arguments are the same
    JSON. Kedi never picks one of different answers: they fail as one invalid answer, which
    ``> retries:`` may send back. This is the rule LangChain's agent mode applies to duplicate
    structured outputs: wire values are compared (``"4"`` and ``4`` differ), so a valid and an
    invalid candidate conflict too."""

    if len({_wire_value(value) for value in arguments}) > 1:
        raise DirectAnswerError(
            f"The answer has {len(arguments)} output calls with different arguments; "
            "give exactly one",
            answer=answer,
        )


def _wire_value(value: Any) -> str:
    """A call's arguments as canonical JSON; arguments that are not JSON stay their text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=repr)


def retry_message(error: DirectAnswerError) -> str:
    return f"The answer did not validate: {error}. Answer again with a corrected object."


def adapter_agent_only_features(adapter: Any) -> list[str]:
    """What a framework adapter was built with that only an agent run uses (``K-AGENT-ONLY``):
    its own ``codemode=`` and ``history_processor=``."""

    found = []
    codemode = getattr(adapter, "codemode", None)
    if codemode is not None and codemode.enabled:
        found.append("the adapter's codemode")
    if getattr(adapter, "_default_history_processor", None) is not None:
        found.append("the adapter's history_processor")
    return found


def agent_only_settings(profile: AgentProfile) -> list[str]:
    """The settings of ``profile`` that only agent mode has (``K-AGENT-ONLY``): what an agent's
    loop or session does, which one request has no place for."""

    from kedi.agent_profile import CodeModeSettings, SkillsSettings

    codemode = profile.codemode
    found = []
    if profile.hooks is not None and profile.hooks.active:
        found.append("> hooks:")
    if profile.guards is not None and profile.guards.active:
        found.append("> guards:")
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
    if profile.output_type is not None:
        found.append("> output:")
    return found


def _is_object_model(output_type: Any) -> bool:
    return inspect.isclass(output_type) and issubclass(output_type, BaseModel)


def _parameters(tool: ToolSpec, defs: dict[str, Any], *, reason: bool) -> dict[str, Any]:
    from kedi.agent_adapter.approvals.reason import accepts_tool_reason, reason_schema
    from kedi.agent_adapter.tools.specs import tool_parameters_schema

    schema = dict(tool_parameters_schema(tool))
    if reason and accepts_tool_reason(tool):
        schema = reason_schema(schema, name=tool.name)
    return _hoist(schema, defs, prefix=f"{tool.name}__")


def _call_variant(tool: ToolSpec, defs: dict[str, Any], *, reason: bool) -> dict[str, Any]:
    return {
        "type": "object",
        "title": f"{tool.name} call",
        "properties": {
            "tool": {"type": "string", "const": tool.name},
            "args": _parameters(tool, defs, reason=reason),
        },
        "required": ["tool", "args"],
        "additionalProperties": False,
    }


def _described(tool: ToolSpec) -> str:
    return f"{tool.name}: {tool.description}" if tool.description else tool.name


def _capture_description(name: str, alternatives: tuple[ToolSpec, ...]) -> str:
    if len(alternatives) == 1:
        what = f"the arguments of {_described(alternatives[0])}"
    else:
        what = "one call of " + "; ".join(_described(tool) for tool in alternatives)
    return (
        f"Write {what}. The program makes the call after your answer, and {name!r} holds its "
        "result; the result does not come back to you."
    )


def _with_captures(
    schema: dict[str, Any], captures: tuple[tuple[str, tuple[ToolSpec, ...]], ...], *, reason: bool
) -> dict[str, Any]:
    """Each `@` capture becomes a required field: the arguments of its one tool, or one
    ``{"tool", "args"}`` choice among its tools."""

    schema = dict(schema)
    defs = dict(schema.pop("$defs", None) or {})
    properties = dict(schema.get("properties") or {})
    for name, alternatives in captures:
        if len(alternatives) == 1:
            field = _parameters(alternatives[0], defs, reason=reason)
        else:
            field = {"anyOf": [_call_variant(tool, defs, reason=reason) for tool in alternatives]}
        properties[name] = {**field, "description": _capture_description(name, alternatives)}
    schema["properties"] = properties
    schema["required"] = [*schema.get("required", ()), *(name for name, _ in captures)]
    if defs:
        schema["$defs"] = defs
    return schema


def _with_tool_calls(
    schema: dict[str, Any], tools: Sequence[ToolSpec], *, reason: bool
) -> dict[str, Any]:
    schema = dict(schema)
    defs = dict(schema.pop("$defs", None) or {})
    variants = [_call_variant(tool, defs, reason=reason) for tool in tools]
    described = [_described(tool) for tool in tools]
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
    "DirectCall",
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
    "written_answer",
    "direct_output",
    "read_answer",
    "retry_message",
    "run_tool_calls",
]
