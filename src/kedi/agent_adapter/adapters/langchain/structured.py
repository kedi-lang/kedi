"""How a typed output reaches a LangChain chat model: native structured output or a tool call.

Anthropic's native structured output closes every object of the schema (langchain-anthropic
sends it through the SDK's ``transform_schema``): a map such as ``dict[str, int]`` or an open
``dict`` becomes an empty object, and the model can only answer ``{}``.
"""

from __future__ import annotations

from typing import Any

from kedi.agent_adapter.prefix_cache import langchain_provider_cache_policy
from kedi.errors import KediExecutionError


def native_structured_output(chat: Any) -> bool:
    """Whether LangChain asks this model for its native structured output (its profile says it
    has one); otherwise it asks through a tool call."""

    profile = getattr(chat, "profile", None) or {}
    return isinstance(profile, dict) and profile.get("structured_output") is True


def native_output_keeps(chat: Any, schema: dict[str, Any]) -> bool:
    """Whether the model's native structured output can carry ``schema`` as it is."""

    return (
        langchain_provider_cache_policy(chat).provider != "anthropic" or _map_field(schema) is None
    )


def agent_response_format(chat: Any, schema: dict[str, Any]) -> dict[str, Any]:
    """The agent's ``response_format``, refused before the request when it would lose a map.

    A direct call asks such a schema through a tool call instead. An agent cannot: LangChain's
    tool strategy forces the tool, and the Claude models with native structured output refuse a
    forced tool choice. A model without native structured output already gets the tool call.
    """

    if not native_structured_output(chat) or native_output_keeps(chat, schema):
        return schema
    raise KediExecutionError(
        f"The output field {_map_field(schema)!r} is a map (a dict), and Claude's structured output "
        "on LangChain cannot carry one in agent mode: it would arrive empty. Use the Pydantic AI "
        "adapter, direct mode (`> adapter: langchain`), or a list of key and value pairs."
    )


def _map_field(schema: dict[str, Any]) -> str | None:
    """The dotted name of the first field holding a map, or ``None``."""

    definitions = schema.get("$defs", {})

    def visit(node: Any, path: str, seen: frozenset[str]) -> str | None:
        if not isinstance(node, dict):
            return None
        reference = node.get("$ref")
        if isinstance(reference, str) and reference.startswith("#/$defs/"):
            name = reference.removeprefix("#/$defs/")
            return None if name in seen else visit(definitions.get(name), path, seen | {name})
        if node.get("type") == "object":
            extra = node.get("additionalProperties")
            if extra is True or isinstance(extra, dict):
                return path or "the output"
            if "properties" not in node and extra is not False:
                return path or "the output"
        for key, child in (node.get("properties") or {}).items():
            found = visit(child, f"{path}.{key}" if path else key, seen)
            if found is not None:
                return found
        for key in ("items", "anyOf", "oneOf", "allOf", "prefixItems"):
            children = node.get(key)
            for child in children if isinstance(children, list) else [children]:
                found = visit(child, path, seen)
                if found is not None:
                    return found
        return None

    return visit(schema, "", frozenset())
