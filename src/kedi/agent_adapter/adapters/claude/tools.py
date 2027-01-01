from __future__ import annotations

import sys
from importlib.util import find_spec
from typing import Any, Mapping, Sequence

from kedi import _durability
from kedi.agent_adapter.adapters.claude.fatal_errors import record_fatal_error
from kedi.agent_adapter.approvals.policy import ToolRisk
from kedi.agent_adapter.run_ending import RUN_ENDING_ERRORS, ends_run
from kedi.agent_adapter.subagents.runs import safe_subagent_error_message
from kedi.agent_adapter.tools.execution import arguments_target_secret_file, tool_result_text
from kedi.agent_adapter.tools.invoke import run_tool_body
from kedi.agent_adapter.tools.specs import ToolSpec, tool_parameters_schema
from kedi.agent_profile import AgentProfile
from kedi.errors import KediExecutionError
from kedi.media import MediaError


def _claude_sdk() -> Any:
    if "claude_agent_sdk" in sys.modules:
        return sys.modules["claude_agent_sdk"]
    if find_spec("claude_agent_sdk") is not None:
        return __import__("claude_agent_sdk")
    raise ModuleNotFoundError(
        "ClaudeAdapter requires claude-agent-sdk. In a Kedi source checkout, run "
        "`uv sync --extra claude`; for an installed package, run "
        "`uv pip install 'kedi[claude]'`."
    )


def _claude_sdk_mcp_server(sdk: Any, tools: Sequence[ToolSpec]) -> Any:
    sdk_tools = [_claude_sdk_tool(sdk, tool) for tool in tools]
    create_server = getattr(sdk, "create_sdk_mcp_server")
    # Claude Code gives a model the names of an MCP server's tools only, and the model has to look
    # one up before it can call it. It sees the tools of its request from the start here, as with
    # every other adapter.
    return {**create_server(name="kedi", tools=sdk_tools), "alwaysLoad": True}


def _claude_sdk_tool(sdk: Any, tool: ToolSpec) -> Any:
    from kedi.artifacts.errors import ArtifactError, artifact_tool_error_message

    decorator = getattr(sdk, "tool")
    json_schema = tool_parameters_schema(tool)
    description = tool.description or tool.name

    async def _run(arguments: dict[str, Any]) -> Any:
        try:
            return await run_tool_body(tool.fn, arguments)
        except Exception:
            await _durability._unless_stopped()
            raise

    async def _call(args: dict[str, Any]) -> dict[str, Any]:
        arguments = _validated_tool_arguments(tool, args)
        try:
            result = await _run(arguments)
        except (KediExecutionError, *RUN_ENDING_ERRORS) as exc:
            if ends_run(tool, exc):
                record_fatal_error(exc)
                raise
            if tool.metadata is None or tool.metadata.get("kind") != "subagent":
                raise
            return {
                "content": [
                    {
                        "type": "text",
                        "text": safe_subagent_error_message(exc) or "Subagent failed",
                    }
                ],
                "is_error": True,
            }
        except ArtifactError as exc:
            metadata = tool.metadata or {}
            if (metadata.get("kedi_tool_kind") or metadata.get("kind")) != "artifact_management":
                raise
            message = artifact_tool_error_message(exc)
            if message is None:
                raise
            return {"content": [{"type": "text", "text": message}], "is_error": True}
        try:
            text = _tool_result_text(result)
        except MediaError as exc:
            # As on Codex, the model sees the refusal as the tool's error.
            return {"content": [{"type": "text", "text": str(exc)}], "is_error": True}
        return {"content": [{"type": "text", "text": text}]}

    _call.__name__ = tool.name
    _call.__doc__ = description
    return decorator(name=tool.name, description=description, input_schema=json_schema)(_call)


def _claude_tool_call_input(
    hook_input: Any,
    event: str,
) -> tuple[str, Mapping[str, Any]]:
    if not isinstance(hook_input, Mapping):
        raise TypeError(f"Claude supplied invalid {event} hook input")
    tool_name = hook_input.get("tool_name")
    arguments = hook_input.get("tool_input")
    if not isinstance(tool_name, str) or not isinstance(arguments, Mapping):
        raise TypeError(f"Claude supplied incomplete {event} hook input")
    return tool_name, arguments


def _claude_tool_specs_by_native_name(tools: Sequence[ToolSpec]) -> dict[str, ToolSpec]:
    specs: dict[str, ToolSpec] = {}
    for tool in tools:
        specs[tool.name] = tool
        specs[f"{_CLAUDE_KEDI_MCP_TOOL_PREFIX}{tool.name}"] = tool
    return specs


def _claude_native_tool_spec(name: str) -> ToolSpec:
    risk: ToolRisk = "read_only" if name in _CLAUDE_READ_ONLY_TOOLS else "mutating"
    return ToolSpec(
        fn=lambda **_kwargs: None,
        name=name,
        description="Claude native or MCP tool",
        metadata={"source": "claude-native"},
        risk=risk,
        risk_resolver=_claude_native_tool_risk,
    )


def _claude_native_tool_risk(arguments: Mapping[str, Any]) -> ToolRisk:
    return "sensitive" if arguments_target_secret_file(arguments) else "read_only"


def _validated_tool_arguments(
    tool: ToolSpec,
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    if tool.argument_validator is None:
        return dict(arguments)
    return tool.argument_validator(arguments)


_tool_result_text = tool_result_text


def _claude_external_mcp_servers(profile: AgentProfile) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {}
    for index, spec in enumerate(profile.mcp_servers):
        name = f"kedi_mcp_{index}"
        config: dict[str, Any]
        if spec.transport == "stdio":
            if spec.command is None:
                raise ValueError("MCP stdio transport requires a command.")
            config = {
                "type": "stdio",
                "command": spec.command,
                "args": list(spec.args),
            }
            if spec.env is not None:
                config["env"] = spec.env
        elif spec.transport == "sse":
            if spec.url is None:
                raise ValueError("MCP sse transport requires a url.")
            config = {"type": "sse", "url": spec.url}
            if spec.headers is not None:
                config["headers"] = spec.headers
        elif spec.transport == "http":
            if spec.url is None:
                raise ValueError("MCP http transport requires a url.")
            config = {"type": "http", "url": spec.url}
            if spec.headers is not None:
                config["headers"] = spec.headers
        else:
            raise ValueError(f"Unsupported MCP transport: {spec.transport}")
        configs[name] = config
    return configs


# ToolSearch only loads the definitions of deferred tools.
_CLAUDE_READ_ONLY_TOOLS = frozenset({"Read", "Glob", "Grep", "WebFetch", "WebSearch", "ToolSearch"})


_CLAUDE_KEDI_MCP_TOOL_PREFIX = "mcp__kedi__"
