"""Compile a task template into one child request and its result contract."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter

from kedi.agent_adapter.output_schema import (
    _portable_output_json_schema,
    output_field_definition,
)
from kedi.agent_adapter.request.media import MediaAttachment, compose_prompt
from kedi.agent_adapter.request.models import InstructionPart
from kedi.agent_adapter.request.prompts import MEDIA_OUTPUT_INSTRUCTION, KediTemplatePromptBuilder
from kedi.agent_adapter.subagents import normalize_final_schema
from kedi.dynamic_models import build_dynamic_model
from kedi.errors import KediExecutionError
from kedi.lang.ast import OutputSegment, TaskStmt, TextSegment
from kedi.media import type_holds_media

from .evaluation import _segment_parts, merge_template_block_lines
from .type_system import KediType


class _TaskOutputBase(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra=_portable_output_json_schema,
    )


def prepare_subagent_task(
    rt: Any, stmt: TaskStmt, env: dict[str, Any]
) -> tuple[
    str,
    tuple[MediaAttachment, ...],
    dict[str, Any] | None,
    TypeAdapter[Any] | None,
    tuple[InstructionPart, ...],
]:
    """The child's task text and attachments, the result schema its captures form, and the
    instruction parts it adds to the child's own.

    A task with captures is a template, sent as a top-level template is: a field list, then
    the template with each field reduced to its name, under the template's rules.
    """
    merged = merge_template_block_lines(stmt.template.lines, loc=stmt.template.loc)
    prompt_segments = []
    field_types: dict[str, Any] = {}
    for segment in merged.segments:
        if not isinstance(segment, OutputSegment):
            prompt_segments.append(segment)
            continue
        contract = KediType.from_node(segment.type_expr, segment.type_annotation)
        resolved = contract.resolve_required(rt, env) or str
        field_types[segment.name] = resolved
        prompt_segments.append(TextSegment(text=f"[{segment.name}]", loc=segment.loc))

    # A task prompt is a model prompt: ``<<x>>`` attaches media for the child to read. The
    # child is not the parent's conversation, so its names start fresh.
    prompt, media = compose_prompt(
        _segment_parts(rt, prompt_segments, env, context="task", prompt=True)
    )
    instruction_parts: tuple[InstructionPart, ...] = ()
    if field_types:
        builder = KediTemplatePromptBuilder(template=prompt, output_fields=tuple(field_types))
        prompt = builder.build().content
        instruction_parts = builder.instruction_parts()
    if any(type_holds_media(field_type) for field_type in field_types.values()):
        # The child answers a media capture by name and does not get the program's
        # instructions, so the task prompt says so.
        prompt = f"{prompt}\n\n{MEDIA_OUTPUT_INSTRUCTION}"
    schema = None
    output_adapter = None
    if field_types:
        try:
            model: type[BaseModel] = build_dynamic_model(
                "SubagentTaskOutput",
                _TaskOutputBase,
                {
                    name: output_field_definition(field_type)
                    for name, field_type in field_types.items()
                },
            )
            output_adapter = TypeAdapter(model)
            schema = normalize_final_schema(output_adapter.json_schema())
        except Exception as exc:
            raise KediExecutionError(
                f"Task captures cannot form a valid result schema: {exc}"
            ) from exc
    return prompt, media, schema, output_adapter, instruction_parts
