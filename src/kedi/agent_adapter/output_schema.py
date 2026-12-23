from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ..dynamic_models import build_dynamic_model
from ..resolved_types import ResolvedKediType, annotated_field_metadata


class OutputCorrection(ValueError):
    """Structured output the model can correct; the message is the feedback it receives."""


def validate_answer(validator: TypeAdapter[Any], value: Any, *, context: Any = None) -> Any:
    """Validate a value decoded from a model's JSON answer, as the JSON it arrived as.

    A `~Type` is a strict model. Strict validation takes a date, a UUID, a Decimal or a set from
    its JSON form only when it validates JSON; given the decoded object it refuses the string
    or the list. The answer is JSON, so every path that decoded it validates it as JSON.
    """

    return validator.validate_json(json.dumps(value), context=context)


def make_repr(cls: type) -> str:
    _type_repr = repr(cls)
    return _type_repr if not _type_repr.startswith("<class") else cls.__name__


def output_field_metadata(type_: ResolvedKediType) -> tuple[Any, str | None]:
    return annotated_field_metadata(type_)


def output_field_definition(
    type_: ResolvedKediType,
) -> tuple[Any, Any]:
    annotation, description = output_field_metadata(type_)
    if description is not None:
        return annotation, Field(description=description)
    return annotation, ...


def output_model_fields(
    output_schema: Mapping[str, ResolvedKediType],
) -> dict[str, tuple[Any, Any]]:
    """Field definitions for an output model, keyed so any Kedi output name works.

    Pydantic hides underscore names and refuses or shadows ``BaseModel`` members, so such an
    output gets an internal field name and keeps its Kedi name as the schema alias.
    """
    fields: dict[str, tuple[Any, Any]] = {}
    for name, type_ in output_schema.items():
        if not name.startswith(("_", "model_")) and not hasattr(BaseModel, name):
            fields[name] = output_field_definition(type_)
            continue
        annotation, description = output_field_metadata(type_)
        field_name = f"kedi_output_{len(fields)}"
        while field_name in output_schema:
            field_name += "_"
        fields[field_name] = (annotation, Field(alias=name, description=description))
    return fields


def output_value(result: Any, name: str, default: Any) -> Any:
    """Read one output by its Kedi name from a mapping or an ``output_model_fields`` model."""
    if isinstance(result, Mapping):
        return result.get(name, default)
    if isinstance(result, BaseModel):
        for field_name, info in type(result).model_fields.items():
            if info.alias == name:
                return getattr(result, field_name)
    return getattr(result, name, default)


def _portable_output_json_schema(schema: dict[str, Any]) -> None:
    """Replace fixed-tuple JSON Schema with the portable array subset used by LLM APIs."""

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            prefix_items = node.pop("prefixItems", None)
            if isinstance(prefix_items, list) and "items" not in node:
                if prefix_items and all(item == prefix_items[0] for item in prefix_items):
                    node["items"] = prefix_items[0]
                elif prefix_items:
                    node["items"] = {"anyOf": prefix_items}
                else:
                    node["items"] = {}
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(schema)


class _PortableOutputModel(BaseModel):
    model_config = ConfigDict(json_schema_extra=_portable_output_json_schema)


def build_output_model(output_schema: dict[str, ResolvedKediType]) -> type[BaseModel]:
    """The output model for template fields: their types and descriptions, no model
    description (how to fill a template is in the request's instructions)."""

    if not output_schema:
        raise ValueError("Output schema cannot be empty.")
    return build_dynamic_model(
        "_OutputModel", _PortableOutputModel, output_model_fields(output_schema)
    )


def map_field(schema: dict[str, Any]) -> str | None:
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
