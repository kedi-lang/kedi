from __future__ import annotations

import inspect
from dataclasses import replace
from functools import wraps
from typing import (
    Any,
    Callable,
    Coroutine,
    Mapping,
    cast,
)

from kedi.agent_adapter.adapters.langchain.messages import _raise_langchain_codemode_error
from kedi.agent_adapter.approvals.policy import ToolRisk
from kedi.agent_adapter.codemode import CodeModeError
from kedi.agent_adapter.codemode.tool_specs import CodeModeProjection
from kedi.agent_adapter.execution import off_the_loop
from kedi.agent_adapter.subagents.tool_activity import with_live_tool_tracking
from kedi.agent_adapter.tools.errors import correctable_tool_error, terminal_tool_failure
from kedi.agent_adapter.tools.execution import arguments_target_secret_file
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import AgentProfile
from kedi.agent_profile.capabilities import capability_mcp_policy, capability_native_policy
from kedi.agent_profile.native import NATIVE_CAPABILITY_KEY
from kedi.media import contains_media


def _langchain_tool_from_spec(tool: ToolSpec) -> Any:
    try:
        from langchain_core.tools import StructuredTool
    except ImportError as exc:
        raise ModuleNotFoundError(
            "LangChainAdapter tool support requires langchain-core. "
            "Install with: uv add 'kedi[langchain]'"
        ) from exc

    description = tool.description or tool.name
    kwargs: dict[str, Any] = {
        "name": tool.name,
        "description": description,
        "args_schema": tool.json_schema,
        # Argument corrections use ToolException; terminal execution failures are handled by
        # the run middleware without consuming its correction counter.
        "handle_tool_error": True,
    }
    metadata = tool.metadata or {}
    if _is_async_callable(tool.fn):
        kwargs["coroutine"] = _langchain_async_tool_function(tool)
    else:
        kwargs["func"] = _langchain_sync_tool_function(tool)
        kwargs["coroutine"] = off_the_loop(kwargs["func"])
    native_tool = StructuredTool.from_function(**kwargs)
    native_tool.metadata = (
        {**metadata, "kedi_sequential": True} if tool.sequential else tool.metadata
    )
    return native_tool


def _langchain_projection_tools(projection: CodeModeProjection) -> list[Any]:
    if not projection.enabled:
        return list(projection.tools)
    return [
        _langchain_tool_from_spec(tool) if isinstance(tool, ToolSpec) else tool
        for tool in projection.tools
    ]


def _langchain_tool_parameters_schema(tool: Any) -> dict[str, Any]:
    # Without the arguments LangChain injects, which have no JSON schema and no place in a call.
    args_schema = getattr(tool, "tool_call_schema", None) or getattr(tool, "args_schema", None)
    if isinstance(args_schema, Mapping):
        return dict(args_schema)
    model_json_schema = getattr(args_schema, "model_json_schema", None)
    return (
        cast(dict[str, Any], model_json_schema())
        if callable(model_json_schema)
        else {"type": "object", "properties": {}}
    )


def _langchain_tool_spec_from_native(tool: Any, profile: AgentProfile | None = None) -> ToolSpec:
    name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name:
        raise TypeError("LangChain CodeMode tools must expose a non-empty name")
    json_schema = _langchain_tool_parameters_schema(tool)

    async def invoke(**arguments: Any) -> Any:
        ainvoke = getattr(tool, "ainvoke", None)
        if callable(ainvoke):
            result = ainvoke(arguments)
            if inspect.isawaitable(result):
                return await result
            return result
        invoke_sync = getattr(tool, "invoke", None)
        if not callable(invoke_sync):
            raise TypeError(f"LangChain tool {name!r} is not invokable")
        result = invoke_sync(arguments)
        if inspect.isawaitable(result):
            return await result
        return result

    invoke.__name__ = name
    description = getattr(tool, "description", None)
    metadata = getattr(tool, "metadata", None)
    owner = metadata.get(NATIVE_CAPABILITY_KEY) if isinstance(metadata, Mapping) else None
    server_identity = metadata.get("kedi_mcp_server") if isinstance(metadata, Mapping) else None
    return ToolSpec(
        fn=invoke,
        name=name,
        description=description if isinstance(description, str) else name,
        json_schema=json_schema,
        metadata=dict(metadata) if isinstance(metadata, Mapping) else {"source": "langchain"},
        sequential=isinstance(metadata, Mapping) and metadata.get("kedi_sequential") is True,
        risk="mutating",
        risk_resolver=_langchain_external_tool_risk,
        capability_policy=(
            capability_mcp_policy(profile, server_identity)
            if profile is not None and isinstance(server_identity, str)
            else capability_native_policy(profile, owner)
            if profile is not None and isinstance(owner, str)
            else None
        ),
    )


def _langchain_sync_tool_function(tool: ToolSpec) -> Callable[..., Any]:
    @wraps(tool.fn)
    def _tool(*args: Any, **kwargs: Any) -> Any:
        from kedi.agent_adapter.adapters.langchain.runtime import record_live_tool_result
        from kedi.agent_adapter.execution import run_sync

        execution_started = False
        try:
            arguments = _validated_tool_arguments(tool, kwargs)
            execution_started = True
            result = tool.fn(*args, **arguments)
            if inspect.isawaitable(result):
                result = run_sync(cast(Coroutine[Any, Any, Any], result))
            if contains_media(result) or _is_codemode_control(tool):
                result = run_sync(_lowered(tool, result))
            # The journal replays this result after an interrupt, so it holds what the model reads.
            record_live_tool_result(result)
            return result
        except CodeModeError as exc:
            _raise_langchain_codemode_error(exc)
        except Exception as exc:
            _raise_langchain_tool_error(tool, exc, execution_started=execution_started)
            raise

    # The native result journal must settle before the physical tool barrier opens.
    return with_live_tool_tracking(replace(tool, fn=_tool)).fn


def _langchain_async_tool_function(tool: ToolSpec) -> Callable[..., Any]:
    @wraps(tool.fn)
    async def _tool(*args: Any, **kwargs: Any) -> Any:
        from kedi.agent_adapter.adapters.langchain.runtime import record_live_tool_result

        execution_started = False
        try:
            arguments = _validated_tool_arguments(tool, kwargs)
            execution_started = True
            result = tool.fn(*args, **arguments)
            if inspect.isawaitable(result):
                result = await result
            if contains_media(result) or _is_codemode_control(tool):
                result = await _lowered(tool, result)
            # The journal replays this result after an interrupt, so it holds what the model reads.
            record_live_tool_result(result)
            return result
        except CodeModeError as exc:
            _raise_langchain_codemode_error(exc)
        except Exception as exc:
            _raise_langchain_tool_error(tool, exc, execution_started=execution_started)
            raise

    return with_live_tool_tracking(replace(tool, fn=_tool)).fn


def _is_codemode_control(tool: ToolSpec) -> bool:
    metadata = tool.metadata or {}
    return (
        metadata.get("kedi_codemode_control") is True or metadata.get("kind") == "codemode_control"
    )


async def _lowered(tool: ToolSpec, result: Any) -> Any:
    """Media in a tool result, or named by a CodeMode result, as content blocks."""

    from kedi.agent_adapter.adapters.langchain.tool_media import (
        lower_codemode_result,
        lower_tool_result,
    )

    if _is_codemode_control(tool):
        return await lower_codemode_result(result)
    return await lower_tool_result(result, tool_name=tool.name)


def _raise_langchain_tool_error(
    tool: ToolSpec, exc: Exception, *, execution_started: bool = False
) -> None:
    if execution_started and (failure := terminal_tool_failure(tool, exc)) is not None:
        raise failure from exc
    message = correctable_tool_error(tool, exc)
    if message is not None:
        from langchain_core.tools import ToolException

        raise ToolException(message) from exc


def _langchain_tool_error(tool_name: str, tool_call_id: object, message: str) -> Any:
    from langchain.messages import ToolMessage

    return ToolMessage(
        content=message,
        name=tool_name,
        tool_call_id=str(tool_call_id or "kedi-approval"),
        status="error",
    )


def _validated_tool_arguments(tool: ToolSpec, arguments: Mapping[str, Any]) -> dict[str, Any]:
    if tool.argument_validator is None:
        return dict(arguments)
    return tool.argument_validator(arguments)


def _is_async_callable(fn: Callable[..., Any]) -> bool:
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
        getattr(fn, "__call__", None)
    )


def _langchain_external_tool_spec(name: str) -> ToolSpec:
    return ToolSpec(
        fn=lambda **_kwargs: None,
        name=name,
        description="External LangChain or MCP tool",
        metadata={"source": "langchain-external"},
        risk="mutating",
        risk_resolver=_langchain_external_tool_risk,
    )


def _langchain_external_tool_risk(arguments: Mapping[str, Any]) -> ToolRisk:
    return "sensitive" if arguments_target_secret_file(arguments) else "mutating"


def _langchain_mcp_server_configs(profile: AgentProfile) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {}
    for index, spec in enumerate(profile.mcp_servers):
        name = f"kedi_mcp_{index}"
        config: dict[str, Any]
        if spec.transport == "stdio":
            if spec.command is None:
                raise ValueError("MCP stdio transport requires a command.")
            config = {
                "transport": "stdio",
                "command": spec.command,
                "args": list(spec.args),
            }
            if spec.env is not None:
                config["env"] = spec.env
        elif spec.transport == "sse":
            if spec.url is None:
                raise ValueError("MCP sse transport requires a url.")
            config = {"transport": "sse", "url": spec.url}
            if spec.headers is not None:
                config["headers"] = spec.headers
        elif spec.transport == "http":
            if spec.url is None:
                raise ValueError("MCP http transport requires a url.")
            config = {"transport": "streamable_http", "url": spec.url}
            if spec.headers is not None:
                config["headers"] = spec.headers
        else:
            raise ValueError(f"Unsupported MCP transport: {spec.transport}")
        configs[name] = config
    return configs
