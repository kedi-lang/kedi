from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Iterable
from uuid import uuid4

from ..tools.scope import required_alone
from ..tools.specs import ToolSpec, told_parameters

if TYPE_CHECKING:
    from ...agent_profile import AgentProfile
from .models import (
    AgentRunRequest,
    CallKind,
    ConversationCoordinates,
    InstructionPart,
    JsonSchemaOutput,
    OutputContract,
    PromptDraft,
    RunMetadata,
    SchemaOutput,
    SubmittedOutput,
    TextOutput,
    ToolDefinition,
    TypedOutput,
)


@dataclass(frozen=True, slots=True)
class RunRequestAssembler:
    """Build immutable adapter-neutral requests from already resolved inputs."""

    def assemble(
        self,
        *,
        prompt: PromptDraft,
        instructions: Iterable[InstructionPart],
        conversation: ConversationCoordinates | None,
        tool_specs: Iterable[ToolSpec],
        output: OutputContract,
        run_id: str,
        turn_sequence: int,
        call_kind: CallKind,
        protocol: Iterable[str] = (),
        direct: bool = False,
        native: bool = True,
    ) -> AgentRunRequest:
        """``protocol`` names the protocol parts the adapter's backend needs; see
        :func:`kedi.agent_adapter.request.protocol.request_protocol`."""
        if not run_id:
            raise ValueError("run_id must not be empty")
        if turn_sequence < 0:
            raise ValueError("turn_sequence must be non-negative")
        if call_kind not in {"invoke", "produce"}:
            raise ValueError(f"unsupported agent call kind {call_kind!r}")
        if not isinstance(
            output, (TextOutput, SchemaOutput, TypedOutput, JsonSchemaOutput, SubmittedOutput)
        ):
            raise TypeError(f"unsupported Kedi output contract {type(output).__name__}")
        if isinstance(output, TextOutput) != (call_kind == "invoke"):
            raise ValueError("invoke requires text output; produce requires structured output")
        instruction_parts = tuple(instructions)
        instruction_identities = tuple(part.identity for part in instruction_parts)
        if len(set(instruction_identities)) != len(instruction_identities):
            raise ValueError("instruction identities must be unique within one request")
        return AgentRunRequest(
            prompt=prompt,
            instructions=instruction_parts,
            conversation=conversation,
            tool_definitions=tuple(tool_definition(tool) for tool in tool_specs),
            output=output,
            protocol=frozenset(protocol),
            metadata=RunMetadata(
                run_id=run_id,
                turn_sequence=turn_sequence,
                prompt_kind=prompt.kind,
                call_kind=call_kind,
                direct=direct,
                native=native,
            ),
        )


_ENDPOINT_SETTINGS = ("api_key", "base_url", "model_provider", "organization")
"""The settings that say where a model runs, and for whom: under another, it is another model."""


def conversation_lane_identity(
    adapter: object,
    profile: object,
    tools: Iterable[ToolSpec],
) -> str:
    """Fingerprint what a conversation runs on, without exposing the values in the lane name.

    The part before the slash is the agent and the model: under another, a call does not know the
    turns before it. The part after it is the tools, which may change as a conversation goes on.
    """

    from ..telemetry import adapter_shortname

    default_model = getattr(adapter, "default_model", None)
    model = default_model() if callable(default_model) else None
    shortname = adapter_shortname(adapter)
    settings = getattr(profile, "settings", {})
    runs_on = {
        "adapter": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
        "shortname": shortname,
        "model": getattr(profile, "model", None) or model,
        "endpoint": {name: settings[name] for name in _ENDPOINT_SETTINGS if name in settings},
        "agent_command": getattr(profile, "agent_command", None),
        "a2a": getattr(getattr(profile, "a2a_connection", None), "endpoint", None),
    }
    offered = {
        "mcp": [_mcp_definition_payload(server) for server in getattr(profile, "mcp_servers", ())],
        # Agent mode's artifact tools are not the program's: a lane mixes direct and agent
        # turns (#172).
        "tools": [
            _tool_definition_payload(tool_definition(tool))
            for tool in tools
            if (tool.metadata or {}).get("kedi_tool_kind") != "artifact_management"
        ],
    }
    return f"{shortname}:{_digest(runs_on)}/{_digest(offered)}"


def _digest(payload: object) -> str:
    material = json.dumps(
        payload, default=repr, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )
    return sha256(material.encode()).hexdigest()[:24]


def tool_definition(tool: ToolSpec) -> ToolDefinition:
    """The immutable contract Kedi renders for a tool spec."""

    return ToolDefinition(
        name=tool.name,
        description=tool.description,
        input_schema=told_parameters(tool),
        output_schema=tool.return_schema,
        risk=tool.risk,
        # A tool that is only a choice of `@a | @b` captures is not required on its own; Kedi
        # enforces the group.
        required_before_output=required_alone(tool),
        artifact_result=tool.artifact_result,
        sequential=tool.sequential,
        capability_owners=() if tool.capability_policy is None else tool.capability_policy.owners,
        deferred_capability=tool.deferred_capability,
    )


def _tool_definition_payload(tool: ToolDefinition) -> dict[str, object]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input": _plain_value(tool.input_schema),
        "output": _plain_value(tool.output_schema),
        "risk": tool.risk,
        "required_before_output": tool.required_before_output,
        "artifact_result": tool.artifact_result,
        "sequential": tool.sequential,
        "capability_owners": tool.capability_owners,
        "deferred_capability": tool.deferred_capability,
    }


def _mcp_definition_payload(server: object) -> object:
    if is_dataclass(server) and not isinstance(server, type):
        return _plain_value(asdict(server))
    return repr(server)


def _plain_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    return value


def call_request(
    *,
    prompt: str,
    output: OutputContract,
    instructions: str | tuple[InstructionPart, ...] | None,
    profile: AgentProfile,
    capabilities: Any,
    tools: Iterable[ToolSpec] = (),
) -> AgentRunRequest:
    """The request for an adapter call.

    Kedi's own request when Kedi makes the call. Otherwise, for a direct call outside a Kedi
    program or a subagent child, the request Kedi would make from the call's arguments:
    ``instructions`` is the call's one text, or the parts Kedi built them from.
    """

    from .context import current_request, has_current_request
    from .prompts import RawPromptBuilder
    from .protocol import request_protocol

    if has_current_request():
        return current_request()
    if isinstance(instructions, tuple):
        parts = instructions
    else:
        text = profile.call_instructions(instructions)
        parts = (
            (InstructionPart(identity="profile.instructions", source="profile", content=text),)
            if text
            else ()
        )
    return RunRequestAssembler().assemble(
        prompt=RawPromptBuilder(content=prompt).build(),
        instructions=parts,
        conversation=None,
        tool_specs=tuple(tools),
        output=output,
        run_id=f"direct_{uuid4().hex}",
        turn_sequence=0,
        call_kind="invoke" if isinstance(output, TextOutput) else "produce",
        protocol=request_protocol(capabilities),
    )


__all__ = ["RunRequestAssembler", "call_request", "conversation_lane_identity", "tool_definition"]
