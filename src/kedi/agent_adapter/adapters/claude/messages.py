from __future__ import annotations

import json
from dataclasses import asdict, replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence, cast
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, TypeAdapter

from kedi.agent_adapter.codemode.tool_specs import append_codemode_instructions
from kedi.agent_adapter.conversation import SESSION_INSTRUCTIONS, session_instructions
from kedi.agent_adapter.events import AgentMessageResolver
from kedi.agent_adapter.hooks import HOOK_EVENT_NAMES, current_hook_dispatcher, handler_identity
from kedi.agent_adapter.invocation import InvocationUsage
from kedi.agent_adapter.output_schema import validate_answer
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile.settings import CLAUDE_AGENT_SETTING_KEYS


def _claude_session_place(options: Mapping[str, Any]) -> str:
    """Where Claude Code keeps the session of a run with ``options``: by the run's directory, under
    its configuration directory."""

    environment = options.get("env") or {}
    place = [str(options.get("cwd") or Path.cwd()), environment.get("CLAUDE_CONFIG_DIR")]
    return sha256(json.dumps(place).encode()).hexdigest()


def _turn_subject(
    prompt: str, attachments: Sequence[Any], options: Any, tools: Sequence[ToolSpec]
) -> dict[str, Any]:
    """What names one query as a durable run's turn (#119): what is asked (media by its
    summary, which holds no bytes), of a session set up how, with which tools and hooks, for
    which output. The session's id is not part of it: every attempt has a session of its own."""
    settings = ("model", "effort", "system_prompt", *sorted(CLAUDE_AGENT_SETTING_KEYS))
    dispatcher = current_hook_dispatcher()
    return {
        "prompt": prompt,
        "media": [asdict(attachment.summary) for attachment in attachments],
        "session": {name: getattr(options, name, None) for name in settings},
        "servers": {
            name: server
            for name, server in (getattr(options, "mcp_servers", None) or {}).items()
            if name != "kedi"  # Kedi's own tools, which are named below
        },
        "tools": [
            (tool.name, tool.description, tool.json_schema, tool.return_schema, tool.risk)
            for tool in tools
        ],
        "hooks": {
            event: [handler_identity(handler) for handler in dispatcher.handlers_for(event)]
            for event in HOOK_EVENT_NAMES
        }
        if dispatcher is not None
        else {},
        "output": getattr(options, "output_format", None),
    }


_CONTINUE = (
    "Your previous attempt at this request was interrupted before it finished. Continue from "
    "where you left off, without repeating steps that already finished, and give your final "
    "answer."
)


def _turn_attempt(sdk: Any, options: Any, prompt: Any, notes: Any) -> tuple[Any, Any]:
    """The options and the prompt of one attempt at a durable run's turn (#119).

    The run names the turn (``notes.name``), and each attempt at it runs on a session of its
    own, named from that: nothing is written anywhere before a crash, and the next attempt
    finds the session by its name. A Claude Code process outlives a Kedi process that dies, and
    goes on with the turn by itself: it ends the call the run died in as an error, makes it
    again, is refused (its approvals died with Kedi), and ends the turn (all seen live).

    - No attempt reached Claude yet: the turn is sent as written, on a new session (a fork of
      the conversation's session, when it has one).
    - An earlier attempt did: this one forks that attempt's session up to its last tool result
      that is not an error, and asks Claude to continue. What follows that result is the cut
      call, or what the surviving process wrote, and a continue that read it obeyed the refusal
      and never made the call. Claude keeps the calls before, so the turn's notes say so
      (``kept``). An answer the session may hold is never taken from it.
    """
    if notes is None or notes.name is None:
        return options, prompt
    name = notes.name

    def session(attempt: int) -> str:
        return str(uuid5(NAMESPACE_URL, f"kedi:{name}:{attempt}"))

    attempt = 0
    while sdk.get_session_info(session(attempt)) is not None:
        attempt += 1
    if attempt == 0:
        forked = {"fork_session": True} if options.resume is not None else {}
        return replace(options, session_id=session(0), **forked), prompt
    notes.kept = True
    earlier = session(attempt - 1)
    return (
        replace(
            options,
            resume=earlier,
            resume_session_at=_last_kept_entry(sdk.get_session_messages(earlier)),
            fork_session=True,
            session_id=session(attempt),
        ),
        _CONTINUE,
    )


def _last_kept_entry(entries: Sequence[Any]) -> str | None:
    """Where a continue takes a cut attempt's session up: its last tool result that is not an
    error, or the request itself when no call finished (not an earlier continue message: what
    was kept then is before it)."""
    for entry in reversed(entries):
        content = entry.message.get("content") if entry.type == "user" else None
        if isinstance(content, str):
            asked, results = content, []
        else:
            blocks = [block for block in content or [] if isinstance(block, Mapping)]
            asked = "".join(
                block.get("text", "") for block in blocks if block.get("type") == "text"
            )
            results = [block for block in blocks if block.get("type") == "tool_result"]
        if any(not block.get("is_error") for block in results) or (
            not results and asked and asked != _CONTINUE
        ):
            return cast(str, entry.uuid)
    return None


def _claude_instructions(system_prompt: str | Mapping[str, Any]) -> str | None:
    """What the program says in ``system_prompt``: all of it, or what it adds to the preset."""

    return system_prompt if isinstance(system_prompt, str) else system_prompt.get("append")


def _set_claude_system_prompt(
    options: dict[str, Any],
    instructions: str | None,
    *,
    codemode_enabled: bool,
    codemode_preloaded_tools: Sequence[Mapping[str, Any]] = (),
) -> None:
    existing = options.get("system_prompt")
    if existing is None:
        prompt = dict(CLAUDE_CODE_SYSTEM_PROMPT_PRESET)
        if instructions is not None:
            prompt["append"] = instructions
        options["system_prompt"] = prompt
        return
    if not codemode_enabled:
        return
    if isinstance(existing, str):
        options["system_prompt"] = append_codemode_instructions(
            existing,
            enabled=True,
            preloaded_tools=codemode_preloaded_tools,
        )
        return
    if isinstance(existing, Mapping):
        prompt = dict(existing)
        append = prompt.get("append")
        if append is not None and not isinstance(append, str):
            raise TypeError("Claude system_prompt append must be a string")
        prompt["append"] = append_codemode_instructions(
            append,
            enabled=True,
            preloaded_tools=codemode_preloaded_tools,
        )
        options["system_prompt"] = prompt
        return
    raise TypeError("Claude system_prompt must be a string or preset mapping")


# Claude Code returns structured output as the input of a tool call, and a tool's input is an
# object: an output whose schema is not an object (`bool`, `str`, a list) travels as this field.
_WRAPPED_OUTPUT_FIELD = "value"


def _output_json_schema(output_type: type[Any]) -> dict[str, Any]:
    if isinstance(output_type, type) and issubclass(output_type, BaseModel):
        return output_type.model_json_schema()
    schema = TypeAdapter(output_type).json_schema()
    # An unconstrained type has no schema of its own; keep the object shape the
    # SDK expects instead of sending an empty schema.
    if not schema:
        return {"type": "object"}
    if not _wraps_output(schema):
        return schema
    definitions = schema.pop("$defs", None)
    wrapped: dict[str, Any] = {
        "type": "object",
        "properties": {_WRAPPED_OUTPUT_FIELD: schema},
        "required": [_WRAPPED_OUTPUT_FIELD],
        "additionalProperties": False,
    }
    if definitions is not None:
        wrapped["$defs"] = definitions
    return wrapped


def _wraps_output(schema: Mapping[str, Any]) -> bool:
    return bool(schema) and schema.get("type") != "object"


def _structured_output_value(value: Any, output_type: type[Any]) -> Any:
    from kedi.agent_adapter.request.media import media_validation_context

    # A media field names one of the request's attachments.
    context = media_validation_context()
    if isinstance(output_type, type) and issubclass(output_type, BaseModel):
        if isinstance(value, output_type):
            return value
        return validate_answer(TypeAdapter(output_type), value, context=context)
    adapter = TypeAdapter(output_type)
    if (
        _wraps_output(adapter.json_schema())
        and isinstance(value, Mapping)
        and _WRAPPED_OUTPUT_FIELD in value
    ):
        value = value[_WRAPPED_OUTPUT_FIELD]
    return validate_answer(adapter, value, context=context)


def _claude_final_text(message: Any, *, may_be_empty: bool) -> str:
    """The run's final text. With ``submit_outputs`` the fields are the result, so a model
    that ends with no text after ``finalize()`` is done (``may_be_empty``)."""

    if may_be_empty and not isinstance(getattr(message, "result", None), str):
        return ""
    return _claude_text_response(message)


def _claude_text_response(message: Any) -> str:
    result = getattr(message, "result", None)
    if isinstance(result, str):
        return result
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(result, Mapping):
        text = result.get("text")
        if isinstance(text, str):
            return text
    raise ValueError("Claude Agent SDK did not return a text response.")


def _observe_claude_message(
    sdk: Any,
    message: Any,
    resolver: AgentMessageResolver,
    message_index: int,
) -> int:
    stream_cls = getattr(sdk, "StreamEvent", None)
    if stream_cls is not None and isinstance(message, stream_cls):
        # Only the run's own visible text: a subagent's deltas carry its parent tool use, and
        # thinking and tool-input deltas are not text deltas.
        event = message.event
        if message.parent_tool_use_id is None and isinstance(event, Mapping):
            delta = event.get("delta")
            if (
                event.get("type") == "content_block_delta"
                and isinstance(delta, Mapping)
                and delta.get("type") == "text_delta"
                and isinstance(delta.get("text"), str)
            ):
                resolver.stream_text(delta["text"])
        return message_index

    assistant_cls = getattr(sdk, "AssistantMessage", None)
    if assistant_cls is not None and isinstance(message, assistant_cls):
        text = _claude_assistant_text(sdk, message)
        if text:
            message_index += 1
            resolver.complete_message(f"claude:{message_index}", text)
            resolver.mark_message_boundary()
        if _claude_has_tool_use(sdk, message):
            resolver.mark_tool_boundary()
        return message_index

    user_cls = getattr(sdk, "UserMessage", None)
    if user_cls is not None and isinstance(message, user_cls):
        resolver.mark_tool_boundary()
    return message_index


def _claude_assistant_text(sdk: Any, message: Any) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
        return ""
    text_cls = getattr(sdk, "TextBlock", None)
    if text_cls is None:
        return ""
    parts = [block.text for block in content if isinstance(block, text_cls) and block.text]
    return "".join(parts).strip()


def _claude_has_tool_use(sdk: Any, message: Any) -> bool:
    content = message.content
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
        return False
    tool_use_cls = getattr(sdk, "ToolUseBlock", None)
    return tool_use_cls is not None and any(isinstance(block, tool_use_cls) for block in content)


def _is_result_message(sdk: Any, message: Any) -> bool:
    result_cls = getattr(sdk, "ResultMessage", None)
    if result_cls is not None and isinstance(message, result_cls):
        return True
    return hasattr(message, "structured_output") or hasattr(message, "is_error")


def _claude_terminal_error(sdk: Any, message: Any, sources: Sequence[str]) -> str | None:
    """Why the session ends with ``message``: no login, or an answer the API will not change."""

    assistant = getattr(sdk, "AssistantMessage", None)
    if assistant is not None and isinstance(message, assistant):
        if getattr(message, "error", None) != "authentication_failed":
            return None
        return (
            f"Claude authentication failed: {_claude_assistant_text(sdk, message)}; log in with "
            f"Claude Code or set ANTHROPIC_API_KEY{_login_in_a_settings_file(sources)}"
        )
    system_message = getattr(sdk, "SystemMessage", None)
    if (
        system_message is None
        or not isinstance(message, system_message)
        or message.subtype != "api_retry"
    ):
        return None
    status = message.data.get("error_status")
    if status not in {400, 401, 403, 404, 422}:
        return None
    error = message.data.get("error")
    detail = f": {error}" if isinstance(error, str) and error else ""
    if status in {401, 403}:
        return (
            f"Claude authentication failed (HTTP {status}){detail}; check ANTHROPIC_API_KEY and "
            f"Claude endpoint settings{_login_in_a_settings_file(sources)}"
        )
    return f"Claude request failed with non-retryable HTTP {status}{detail}"


def _login_in_a_settings_file(sources: Sequence[str]) -> str:
    """A login or an endpoint can stand in Claude Code's settings, which a run reads when asked."""

    if sources:
        return ""
    return (
        ". Kedi does not read Claude Code's settings files: for a login or an endpoint in "
        '~/.claude/settings.json, add setting_sources: `["user"]` to > settings:'
    )


def _claude_session_state(result: Any, options: Any, *, compacted: bool) -> dict[str, Any]:
    """What a conversation keeps of the session a turn ran in, with its cost so far."""

    return {
        "claude_session_id": result.session_id,
        "claude_session_place": _claude_session_place({"cwd": options.cwd, "env": options.env}),
        SESSION_INSTRUCTIONS: session_instructions(
            _claude_instructions(options.system_prompt), compacted=compacted
        ),
        "claude_session_cost": getattr(result, "total_cost_usd", None),
    }


def _claude_session_cost_before(conversation: Any, result: Any) -> Decimal:
    """What ``result``'s session had cost before the query that ended in ``result``.

    Claude Code reports a session's cost so far, not the query's, and a conversation's turns
    resume one session. The session's last figure is in this turn's state after an earlier
    query of the turn, and otherwise in the state the turn resumed from.
    """

    if conversation is None:
        return Decimal(0)
    for state in (conversation.result_state, conversation.resume_state):
        if state.get("claude_session_id") == result.session_id:
            cost = state.get("claude_session_cost")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                return Decimal(str(cost))
    return Decimal(0)


def _claude_invocation_usage(
    result: Any, *, session_cost_before: Decimal = Decimal(0)
) -> InvocationUsage:
    usage = getattr(result, "usage", None)
    turns = getattr(result, "num_turns", 0)
    requests = turns if isinstance(turns, int) else 0
    if not isinstance(usage, Mapping):
        return InvocationUsage.unmeasured(requests=requests)
    values = usage
    # Anthropic counts cached prompt tokens beside input_tokens; Kedi's input count includes
    # them, as it does for the framework adapters.
    cache_read_tokens = _usage_int(values, "cache_read_input_tokens", "cacheReadInputTokens")
    cache_write_tokens = _usage_int(
        values, "cache_creation_input_tokens", "cacheCreationInputTokens"
    )
    input_tokens = (
        _usage_int(values, "input_tokens", "inputTokens") + cache_read_tokens + cache_write_tokens
    )
    output_tokens = _usage_int(values, "output_tokens", "outputTokens")
    total_tokens = _usage_int(values, "total_tokens", "totalTokens")
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens
    return InvocationUsage(
        requests=requests,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cost_usd=_claude_query_cost(result, session_cost_before),
    )


def _claude_query_cost(result: Any, session_cost_before: Decimal) -> Decimal | None:
    """The cost of one query: what its session's reported cost grew by."""

    cost = getattr(result, "total_cost_usd", None)
    if not isinstance(cost, (int, float)) or isinstance(cost, bool):
        return None
    so_far = Decimal(str(cost))
    # A figure below the session's last one is a count Claude Code started anew.
    return so_far - session_cost_before if so_far >= session_cost_before else so_far


def _usage_int(values: Mapping[str, Any], *names: str) -> int:
    for name in names:
        value = values.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


CLAUDE_CODE_SYSTEM_PROMPT_PRESET: Mapping[str, str] = {
    "type": "preset",
    "preset": "claude_code",
}
