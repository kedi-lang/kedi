from __future__ import annotations

from dataclasses import replace
from functools import wraps
from inspect import signature
from typing import Any, Literal

from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.media import Media

from .codemode import ARTIFACT_COMPUTE_GUIDANCE, artifact_code_provenance
from .codemode import run_artifact_code as execute_artifact_code
from .errors import ArtifactInputError
from .manager import ArtifactManager
from .models import ArtifactHandle
from .policy import ArtifactPolicy


def _validated_spec(tool: ToolSpec) -> ToolSpec:
    parameters = signature(tool.fn)

    @wraps(tool.fn)
    def invoke(**arguments: Any) -> Any:
        # Explicit JSON tool schemas do not guarantee native argument validation.
        try:
            parameters.bind(**arguments)
        except TypeError as exc:
            raise ArtifactInputError(f"{tool.name}: {exc}") from exc
        return tool.fn(**arguments)

    return replace(tool, fn=invoke)


MEDIA_ARTIFACT_SOURCE = "history:media"
"""The source of media that history compaction archives as artifacts of their own."""


def _archived_media(manager: ArtifactManager, ref_id: str) -> Media | None:
    metadata = manager.metadata(ref_id)
    if metadata.get("source") != MEDIA_ARTIFACT_SOURCE:
        return None
    provenance = metadata.get("provenance") or {}
    return Media.from_bytes(
        manager.get_value(ref_id),
        provenance.get("media_type"),
        name=provenance.get("name"),
    )


def artifact_tool_specs(
    manager: ArtifactManager,
    policy: ArtifactPolicy | None = None,
    *,
    query_artifact: bool = False,
) -> tuple[ToolSpec, ...]:
    """Build artifact management tools bound to one runtime-owned session."""

    if policy is not None:
        query_artifact = policy.queries_enabled(default=query_artifact)

    def read_artifact(
        *,
        ref_id: str,
        max_chars: int = -1,
        offset: int = 0,
        offset_from: Literal["start", "end"] = "start",
        path: str | None = None,
        pattern: str | None = None,
        max_matches: int = 20,
    ) -> dict[str, Any] | list[dict[str, Any]] | Media:
        """Read or search bounded artifact content in the active session."""

        media = _archived_media(manager, ref_id)
        if media is not None:
            # Media archived from history come back as media, which the tool bridge sends.
            if pattern is not None or path is not None or offset != 0 or max_chars != -1:
                raise ArtifactInputError(
                    f"{ref_id} is archived media; read it whole, without a pattern, path, "
                    "offset or limit"
                )
            return media
        if pattern is not None:
            if offset != 0 or offset_from != "start":
                raise ArtifactInputError(
                    "artifact pattern search cannot be combined with an offset"
                )
            if path is not None:
                raise ArtifactInputError(
                    "artifact pattern search does not support JSON Pointer path"
                )
            return manager.find(ref_id, pattern, max_matches=max_matches)
        return manager.read(
            ref_id,
            max_chars=max_chars,
            offset=offset,
            offset_from=offset_from,
            path=path,
        ).model_dump(mode="json")

    def search_artifacts(
        *,
        query: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Search active artifact metadata without reading payloads."""

        return [item.model_dump(mode="json") for item in manager.search(query, limit=limit)]

    def release_artifact(*, ref_id: str) -> dict[str, Any]:
        """Release an artifact payload without rewriting conversation history."""

        return manager.release(ref_id).model_dump(mode="json")

    def run_artifact_code(
        *,
        code: str,
        artifact_refs: list[str],
    ) -> dict[str, Any]:
        """Run bounded Python over explicitly allowed artifact references."""

        execution = execute_artifact_code(
            manager=manager,
            code=code,
            artifact_refs=artifact_refs,
        )
        # Unresolved, so a durable run can tell what the program set (#119).
        effective_policy = policy or ArtifactPolicy.patch({})
        sensitive = any(manager.metadata(ref)["sensitive"] for ref in execution.source_refs)
        provenance = artifact_code_provenance(
            code,
            execution.source_refs,
            derivation_depth=manager.derivation_depth(execution.source_refs),
        )
        stored = manager.artifactize(
            execution.result,
            policy=effective_policy,
            source="artifact_code",
            sensitive=sensitive,
            provenance=provenance,
        )
        if not isinstance(stored, ArtifactHandle):
            # The inline path has no byte bound of its own: route it through
            # the same bound tool results use, so an oversize value is stored
            # (or rejected when artifacts are disabled) instead of going
            # inline into model history.
            stored = manager.admit_tool_result(
                execution.result,
                policy=effective_policy,
                source="artifact_code",
                sensitive=sensitive,
                provenance=provenance,
            )
        result = (
            stored.as_ref().model_dump(mode="json")
            if isinstance(stored, ArtifactHandle)
            else stored
        )
        return execution.model_copy(update={"result": result}).model_dump(mode="json")

    metadata = {
        "kind": "artifact_management",
        "kedi_tool_kind": "artifact_management",
    }
    ref_id_schema = {
        "type": "string",
        "description": (
            "Copy the exact opaque ref_id from an artifact result or search_artifacts response. "
            "Never substitute a source name, tool name, summary, run_id, task_id, context_id, "
            "or guessed ID."
        ),
    }
    specs = (
        ToolSpec(
            fn=read_artifact,
            name="read_artifact",
            description=(
                "Read a bounded artifact chunk. A requested max_chars can be capped by policy; "
                "inspect applied_max_chars and complete. If complete is false, call the exact "
                "continuation returned in the result when more content is relevant instead of "
                "rerunning the source tool. Use an RFC 6901 JSON Pointer path for structured "
                "content, or pattern for literal search without path or offsets. For filtering "
                "or aggregation across a large artifact, prefer run_artifact_code."
            ),
            json_schema={
                "type": "object",
                "properties": {
                    "ref_id": ref_id_schema,
                    "max_chars": {
                        "type": "integer",
                        "default": -1,
                        "description": "-1 uses the configured bounded read limit.",
                    },
                    "offset": {"type": "integer", "default": 0, "minimum": 0},
                    "offset_from": {
                        "type": "string",
                        "enum": ["start", "end"],
                        "default": "start",
                    },
                    "path": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "RFC 6901 JSON Pointer for JSON artifacts; omit when using pattern.",
                    },
                    "pattern": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Optional non-empty literal substring. Requires path=null, "
                            "offset=0 and offset_from='start'; do not combine with pagination."
                        ),
                    },
                    "max_matches": {
                        "type": "integer",
                        "default": 20,
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "required": ["ref_id"],
                "additionalProperties": False,
            },
            metadata=metadata,
            risk="read_only",
            artifact_result="never",
        ),
        ToolSpec(
            fn=search_artifacts,
            name="search_artifacts",
            description="Search active artifact summaries and metadata without reading payloads.",
            json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                    },
                    "limit": {
                        "type": "integer",
                        "default": 20,
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "additionalProperties": False,
            },
            metadata=metadata,
            risk="read_only",
            artifact_result="never",
        ),
        ToolSpec(
            fn=release_artifact,
            name="release_artifact",
            description=(
                "Release an artifact after its needed content has been consumed and will not be "
                "needed again. This frees payload quota while preserving its history reference."
            ),
            json_schema={
                "type": "object",
                "properties": {"ref_id": ref_id_schema},
                "required": ["ref_id"],
                "additionalProperties": False,
            },
            metadata=metadata,
            risk="mutating",
            artifact_result="never",
        ),
        ToolSpec(
            fn=run_artifact_code,
            name="run_artifact_code",
            description=(
                "Run bounded Python to inspect, filter, join, or aggregate explicitly listed "
                "artifacts. Sandbox helpers: artifact_metadata(ref_id) -> dict; "
                "read_artifact(ref_id, offset=0, offset_from='start', max_chars=-1) -> page "
                "dict (text is page['content']); find_artifact(ref_id, pattern, "
                "max_matches=20, context_chars=120) -> list of {offset, match, context} "
                "dicts; iter_artifact(ref_id, chunk_chars=4000) -> list of str chunks "
                "(chunk_chars is a positive int); and "
                "get_artifact(ref_id) -> the small native value. Prefer find_artifact for a "
                "known literal. Avoid imports; host Python packages, model calls, and "
                "subagent calls are unavailable. " + ARTIFACT_COMPUTE_GUIDANCE
            ),
            json_schema={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": (
                            "Python code whose final expression is the result. Artifact helper "
                            "functions are already available; do not pass read_artifact the "
                            "outer tool's path, pattern, or max_matches arguments."
                        ),
                    },
                    "artifact_refs": {
                        "type": "array",
                        "items": ref_id_schema,
                        "maxItems": 32,
                        "description": "Exact artifact refs that this execution may access.",
                    },
                },
                "required": ["code", "artifact_refs"],
                "additionalProperties": False,
            },
            metadata=metadata,
            risk="read_only",
            artifact_result="never",
        ),
    )
    specs = tuple(_validated_spec(tool) for tool in specs)
    if not query_artifact:
        return specs

    def query_artifact_content(
        *, ref_id: str, query: str, max_chars: int = -1, top_k: int = 3
    ) -> dict[str, Any]:
        return manager.query(ref_id, query, max_chars=max_chars, top_k=top_k)

    return (
        *specs,
        _validated_spec(
            ToolSpec(
                fn=query_artifact_content,
                name="query_artifact",
                description=(
                    "Find relevant passages in one existing artifact by lexical BM25 search. "
                    "Use keywords or identifiers when the location is unknown. "
                    "Returns ranked, verbatim artifact excerpts with zero-based character offsets; "
                    "end_offset is exclusive. If the excerpts answer the question, answer directly; "
                    "do not reread them just to confirm their wording. Use read_artifact for missing "
                    "context, or run_artifact_code for exhaustive filtering or aggregation. "
                    "max_chars caps total excerpt characters subject to read policy. "
                    "Results are not exhaustive; no matches does not prove absence. "
                    "Scores indicate relative relevance, not confidence."
                ),
                json_schema={
                    "type": "object",
                    "properties": {
                        "ref_id": ref_id_schema,
                        "query": {"type": "string", "minLength": 1, "maxLength": 2048},
                        "max_chars": {
                            "type": "integer",
                            "default": -1,
                            "description": "Total excerpt characters; -1 uses the read limit.",
                        },
                        "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 10},
                    },
                    "required": ["ref_id", "query"],
                    "additionalProperties": False,
                },
                metadata=metadata,
                risk="read_only",
                artifact_result="never",
            )
        ),
    )
