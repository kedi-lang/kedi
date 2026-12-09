"""JSON Schema helpers for Kedi procedures."""

from __future__ import annotations

import copy
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ..core import KediRuntime
from ..dynamic_models import build_dynamic_model
from ..resolved_types import annotated_field_metadata
from .ast import ProcDefStmt, ProcedureDef, Program, ProgramWithValidation
from .compiler.environment import build_type_env
from .compiler.type_system import KediType
from .docstrings import parse_procedure_docstring


def procedure_json_schema(
    rt: KediRuntime,
    proc: ProcedureDef,
    local_env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON Schema for a procedure's input arguments."""
    parsed_docstring = parse_procedure_docstring(proc.docstring)
    default_env = build_type_env(rt, local_env or {})
    field_defs: dict[str, tuple[Any, Any]] = {}

    for param_name in proc.params:
        param_type = _resolve_param_type(rt, proc, param_name, local_env)
        annotation, description = annotated_field_metadata(param_type)
        default_expr = (proc.param_defaults or {}).get(param_name)
        if default_expr is None:
            field_defs[param_name] = (
                annotation,
                Field(description=description) if description is not None else ...,
            )
            continue
        default_value = rt.executor.evaluate_type_expression(rt, default_expr, default_env)
        field_defs[param_name] = (
            annotation,
            Field(default=copy.deepcopy(default_value), description=description)
            if description is not None
            else copy.deepcopy(default_value),
        )

    model = build_dynamic_model(
        f"_{proc.name}Parameters",
        BaseModel,
        field_defs,
        __config__=ConfigDict(extra="forbid", title=procedure_tool_name(proc)),
    )
    schema = model.model_json_schema()
    if parsed_docstring.description:
        schema["description"] = parsed_docstring.description.strip()
    _apply_parameter_descriptions(schema, parsed_docstring.parameter_descriptions)
    return schema


def procedure_parameter_types(
    rt: KediRuntime,
    proc: ProcedureDef,
    local_env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The Python type each procedure parameter declares (``str`` when it declares none)."""

    return {name: _resolve_param_type(rt, proc, name, local_env) for name in proc.params}


def procedure_return_type(
    rt: KediRuntime,
    proc: ProcedureDef,
    local_env: dict[str, Any] | None = None,
) -> Any | None:
    """The Python type a procedure declares it returns, or ``None`` when it declares none."""

    kedi_type = KediType.from_node(proc.return_type_expr, proc.return_type_annotation)
    if kedi_type.is_none():
        return None
    resolved = kedi_type.resolve(rt, local_env)
    if resolved is None:
        raise TypeError(f"Unknown return type annotation in procedure {proc.name!r}")
    return resolved


def procedure_return_json_schema(
    rt: KediRuntime,
    proc: ProcedureDef,
    local_env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON Schema for a procedure's return value."""
    parsed_docstring = parse_procedure_docstring(proc.docstring)
    resolved = procedure_return_type(rt, proc, local_env)
    if resolved is None:
        schema = TypeAdapter(str).json_schema()
        if parsed_docstring.return_description:
            schema["description"] = parsed_docstring.return_description
        return schema
    annotation, description = annotated_field_metadata(resolved)
    schema = TypeAdapter(annotation).json_schema()
    if description is not None:
        schema["description"] = description
    if parsed_docstring.return_description:
        schema["description"] = parsed_docstring.return_description
    return schema


def program_procedure_json_schemas(
    rt: KediRuntime,
    prog: Program | ProgramWithValidation,
    *,
    include_nested: bool = False,
    local_env: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build input JSON Schemas for procedures in a parsed program."""
    procedures = _all_procedures(prog.procedures, include_nested=include_nested)
    return {proc.name: procedure_json_schema(rt, proc, local_env=local_env) for proc in procedures}


def procedure_tool_name(proc: ProcedureDef) -> str:
    """The name a procedure goes by as a tool: its ``> tool: name:``, else its own."""

    declaration = proc.tool
    return declaration.name if declaration is not None and declaration.name else proc.name


def _resolve_param_type(
    rt: KediRuntime,
    proc: ProcedureDef,
    param_name: str,
    local_env: dict[str, Any] | None,
) -> Any:
    kedi_type = KediType.from_node(
        (proc.param_type_exprs or {}).get(param_name),
        (proc.param_type_annotations or {}).get(param_name),
    )
    if kedi_type.is_none():
        return str
    resolved = kedi_type.resolve(rt, local_env)
    if resolved is None:
        raise TypeError(
            f"Unknown parameter type annotation for {param_name!r} in procedure {proc.name!r}"
        )
    return resolved


def _all_procedures(
    procedures: Iterable[ProcedureDef], *, include_nested: bool
) -> list[ProcedureDef]:
    out: list[ProcedureDef] = []

    def visit(proc: ProcedureDef) -> None:
        out.append(proc)
        if not include_nested:
            return
        for stmt in proc.body:
            if isinstance(stmt, ProcDefStmt) and stmt.proc is not None:
                visit(stmt.proc)

    for proc in procedures:
        visit(proc)
    return out


def _apply_parameter_descriptions(
    schema: dict[str, Any],
    descriptions: dict[str, str],
) -> None:
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return

    for param_name, description in descriptions.items():
        prop = properties.get(param_name)
        if isinstance(prop, dict):
            prop.setdefault("description", description)
