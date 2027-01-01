"""How a typed output reaches a LangChain chat model: native structured output or a tool call.

Anthropic's native structured output closes every object of the schema (langchain-anthropic
sends it through the SDK's ``transform_schema``): a map such as ``dict[str, int]`` or an open
``dict`` becomes an empty object, and the model can only answer ``{}``.

LangChain reads what a model can do from its profile, and a Claude model newer than the
installed langchain-anthropic has none. It is then asked through a tool LangChain forces, which
Claude Sonnet, Opus and Fable since 5.5 refuse, with 4096 output tokens (#461). Kedi sets such a
model up as the nearest earlier version LangChain knows, and offers it the tool unforced.

The profile of Claude Haiku 5.5 says it has no native structured output, and it has. LangChain
then makes it call a tool in every turn of an agent; a model with nothing left to call repeats
its last call instead of answering.

An OpenAI model on the Responses API is asked for a typed answer through a tool call: on the
Codex backend, the format of its text output did not give the model a string's ``format``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from hashlib import sha256
from typing import Any, cast

from kedi.agent_adapter.direct import NO_TOOL_NAME, OUTPUT_NAME
from kedi.agent_adapter.output_schema import map_field
from kedi.agent_adapter.prefix_cache import langchain_provider_cache_policy
from kedi.errors import KediExecutionError

_CLAUDE_HAIKU = "claude-haiku-5-5"
_CLAUDE_VERSION = re.compile(r"^(?P<family>claude-[a-z]+)-(?P<major>\d+)-(?P<minor>\d{1,2})$")


def _known_profile(chat: Any, name: str) -> dict[str, Any]:
    """The profile LangChain has for the model ``name`` of ``chat``'s class, or none."""

    return dict(chat.model_copy(update={"model": name})._resolve_model_profile() or {})


def unknown_claude(chat: Any) -> bool:
    """Whether this is a Claude model the installed langchain-anthropic has no profile for."""

    return langchain_provider_cache_policy(chat).provider == "anthropic" and not _known_profile(
        chat, chat.model
    )


def as_earlier_claude(chat: Any, *, max_tokens_given: bool) -> Any:
    """``chat``, or for a Claude model LangChain has no profile for, a copy set up as the
    nearest earlier version it knows: that version's profile and output token limit.

    With langchain-anthropic 1.9.1, `claude-sonnet-5-6` is set up as `claude-sonnet-5-5`; 1.9.3
    has a profile for it. A model with no earlier version
    LangChain knows, one with a profile of its own, and a given ``max_tokens`` are left alone.
    """

    if getattr(chat, "profile", None) or not unknown_claude(chat):
        return chat
    version = _CLAUDE_VERSION.match(chat.model)
    if version is None:
        return chat
    family, major = version["family"], version["major"]
    earlier = next(
        (
            profile
            for minor in range(int(version["minor"]) - 1, -1, -1)
            if (profile := _known_profile(chat, f"{family}-{major}-{minor}"))
        ),
        _known_profile(chat, f"{family}-{major}"),
    )
    if not earlier:
        return chat
    max_tokens = (
        chat.max_tokens if max_tokens_given else earlier.get("max_output_tokens", chat.max_tokens)
    )
    return chat.model_copy(update={"profile": earlier, "max_tokens": max_tokens})


def with_native_output(chat: Any) -> Any:
    """``chat``, or for Claude Haiku 5.5 a copy whose profile has the native structured output
    langchain-anthropic (1.9.3) leaves out."""

    if getattr(chat, "model", None) != _CLAUDE_HAIKU:
        return chat
    return chat.model_copy(update={"profile": {**(chat.profile or {}), "structured_output": True}})


def as_output_tool(schema: dict[str, Any]) -> dict[str, Any]:
    """The schema of an agent's typed answer. LangChain reads the name and the description of the
    tool that takes the answer from it: they are those of the tool on the Pydantic AI adapter."""

    description = schema.get("description") or "The final response which ends this conversation"
    return {**schema, "title": OUTPUT_NAME, "description": description}


def native_structured_output(chat: Any) -> bool:
    """Whether LangChain asks this model for its native structured output (its profile says it
    has one); otherwise it asks through a tool call."""

    profile = getattr(chat, "profile", None) or {}
    return isinstance(profile, dict) and profile.get("structured_output") is True


def asks_through_a_tool(chat: Any) -> bool:
    """Whether Kedi asks this model for a typed answer through a tool call, although the model
    has native structured output: an OpenAI model on the Responses API.

    Observed on the Codex backend with gpt-6.3-astra: asked for a ``date`` through the text
    format, the model wrote "3 November 2026" as the prompt had it. A direct call then fails
    validation, and an agent call sends a second request to correct it. Under a strict text
    format the answer validated with a date that fits the format and is wrong ("3333-11-03").
    A tool's parameters reach the model with their formats, and a tool call is how the Pydantic
    AI adapter asks too.
    """

    return langchain_provider_cache_policy(chat).provider == "openai" and (
        getattr(chat, "use_responses_api", None) is True
        or getattr(chat, "output_version", None) == "responses/v1"
    )


def agent_output_strategy(chat: Any, response_format: Any) -> Any:
    """How one agent request asks ``chat`` for the run's typed answer.

    LangChain picks the model's native structured output when its profile has one. A model that
    is asked through a tool call, or whose native output would lose a map, gets LangChain's tool
    strategy instead, as a model without native output does. The choice is per request: a
    fallback model keeps its own.
    """

    from langchain.agents.structured_output import AutoStrategy, ToolStrategy

    if not isinstance(response_format, AutoStrategy):
        return response_format
    schema = cast(dict[str, Any], response_format.schema)  # what Kedi gives LangChain
    if asks_through_a_tool(chat) or not native_output_keeps(chat, schema):
        return ToolStrategy(schema=schema)
    return response_format


def answer_tool_digest(
    chat: Any, history: Sequence[Any], *, schema: dict[str, Any] | None, tools: Sequence[Any]
) -> str | None:
    """A digest of what a request after ``history`` offers Claude besides the program's
    ``tools``: the tool that takes an answer of ``schema``, the one that may not be called
    (``closed_tool``), or none. ``None`` for another provider's model."""

    if langchain_provider_cache_policy(chat).provider not in {"anthropic", "bedrock"}:
        return None
    offered: Any = None
    if schema is not None and not (
        native_structured_output(chat) and native_output_keeps(chat, schema)
    ):
        offered = schema
    elif not tools and any(getattr(message, "tool_calls", None) for message in history):
        offered = NO_TOOL_NAME
    return sha256(json.dumps(offered, sort_keys=True).encode()).hexdigest()[:16]


def native_output_keeps(chat: Any, schema: dict[str, Any]) -> bool:
    """Whether the model's native structured output can carry ``schema`` as it is."""

    return (
        langchain_provider_cache_policy(chat).provider != "anthropic" or map_field(schema) is None
    )


def agent_response_format(chat: Any, schema: dict[str, Any]) -> dict[str, Any]:
    """The agent's ``response_format``, refused before the request when it would lose a map.

    A direct call asks such a schema through a tool call instead. An agent can only on Claude
    Haiku: LangChain's tool strategy forces the tool, and the other Claude models with native
    structured output refuse a forced tool choice. A model without native structured output
    already gets the tool call.
    """

    if (
        not native_structured_output(chat)
        or native_output_keeps(chat, schema)
        or getattr(chat, "model", None) == _CLAUDE_HAIKU
    ):
        return schema
    raise KediExecutionError(
        f"The output field {map_field(schema)!r} is a map (a dict), and Claude's structured output "
        "on LangChain cannot carry one in agent mode: it would arrive empty. Use the Pydantic AI "
        "adapter, direct mode (`> adapter: langchain`), or a list of key and value pairs."
    )
