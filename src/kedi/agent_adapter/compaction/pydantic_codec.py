from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from .checkpoint import render_checkpoint
from .codecs import (
    ESTIMATOR_VERSION,
    conservative_token_estimate,
    extract_artifact_refs,
    fingerprint_sequence,
    fingerprint_value,
    projected_json_bytes,
)
from .models import (
    RESPONSE_COMPLETE_METADATA_KEY,
    CompactionCheckpoint,
    HistoryEntryKind,
    HistoryOrigin,
    HistoryRange,
    HistorySnapshot,
    HistoryStorageFormat,
    NativeHistoryEntryRef,
)

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ThinkingPart

# OpenAIChatModel assigns these field names as IDs to ordinary, unsigned text.
# They are not provider-owned Responses reasoning item IDs.
# Providers whose signed reasoning may leave the history with the whole turn it belongs to.
_TURN_REASONING_PROVIDERS = frozenset({"anthropic", "openai"})
_CHAT_THINKING_FIELD_IDS = frozenset({"reasoning", "reasoning_content", "content"})


class PydanticHistoryCodec:
    """Lossless inspector and range splicer for Pydantic AI message history."""

    adapter_shortname = "pydantic"
    state_key = "pydantic_messages"

    def inspect(self, state: Mapping[str, object]) -> HistorySnapshot:
        from pydantic_ai.messages import ModelRequest, ModelResponse

        raw = state.get(self.state_key, ())
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
            raw = ()
        native_entries = tuple(raw)
        entries = tuple(self._inspect_entry(index, value) for index, value in enumerate(raw))
        return HistorySnapshot(
            adapter_shortname=self.adapter_shortname,
            state_key=self.state_key,
            source_version=1,
            source_digest=fingerprint_sequence(list(native_entries)),
            native_entries=native_entries,
            entries=entries,
            total_tokens=sum(entry.token_estimate for entry in entries),
            estimator_version=ESTIMATOR_VERSION,
            storage_format=_storage_format(
                native_entries,
                native_types=(ModelRequest, ModelResponse),
            ),
        )

    def replace_range(
        self,
        state: Mapping[str, object],
        *,
        snapshot: HistorySnapshot,
        window: HistoryRange,
        checkpoint: CompactionCheckpoint,
    ) -> dict[str, object]:
        if snapshot.storage_format == "mixed":
            raise TypeError("Pydantic history mixes native and serialized message values")
        replacement = self._checkpoint_message(
            checkpoint,
            serialized=snapshot.storage_format == "serialized",
        )
        current = state.get(self.state_key)
        if not isinstance(current, Sequence) or isinstance(current, (str, bytes, bytearray)):
            raise TypeError("Pydantic history state is not a message sequence")
        result = dict(state)
        result[self.state_key] = [
            *current[: window.start],
            replacement,
            *current[window.end :],
        ]
        return result

    def without_bound_reasoning(self, message: Any) -> Any | None:
        from pydantic_ai.messages import ModelResponse

        if not isinstance(message, ModelResponse):
            return message
        parts = [part for part in message.parts if not _is_bound_reasoning(part)]
        if len(parts) == len(message.parts):
            return message
        return replace(message, parts=parts) if parts else None

    @staticmethod
    def _inspect_entry(index: int, raw: object) -> NativeHistoryEntryRef:
        from pydantic_ai.messages import (
            BaseToolCallPart,
            BaseToolReturnPart,
            CompactionPart,
            FilePart,
            LoadCapabilityCallPart,
            LoadCapabilityReturnPart,
            ModelMessagesTypeAdapter,
            RetryFeedbackPart,
            SystemPromptPart,
            TextPart,
            ThinkingPart,
            UserPromptPart,
        )

        deltas = _history_state_deltas()

        try:
            message = ModelMessagesTypeAdapter.validate_python([raw])[0]
            canonical = ModelMessagesTypeAdapter.dump_python([message], mode="json")[0]
        except (TypeError, ValueError):
            encoded, media_tokens = projected_json_bytes(raw)
            fingerprint = fingerprint_value(raw)
            return NativeHistoryEntryRef(
                index=index,
                entry_id=f"pydantic_{index}_{fingerprint[:16]}",
                fingerprint=fingerprint,
                kind="unknown",
                token_estimate=conservative_token_estimate(encoded) + media_tokens,
                complete=False,
                unknown=True,
                searchable_text=encoded.decode("utf-8", errors="replace"),
            )

        part_kinds = tuple(
            getattr(part, "part_kind", type(part).__name__) for part in message.parts
        )
        open_ids = tuple(
            part.tool_call_id
            for part in message.parts
            if isinstance(part, BaseToolCallPart) and part.tool_call_id
        )
        close_ids = tuple(
            part.tool_call_id
            for part in message.parts
            if isinstance(part, BaseToolReturnPart) and part.tool_call_id
        )
        checkpoint = any(isinstance(part, CompactionPart) for part in message.parts) or bool(
            message.metadata and message.metadata.get("kedi_compaction_checkpoint")
        )
        unknown = any(
            not isinstance(
                part,
                (
                    CompactionPart,
                    FilePart,
                    RetryFeedbackPart,
                    SystemPromptPart,
                    TextPart,
                    ThinkingPart,
                    BaseToolCallPart,
                    BaseToolReturnPart,
                    UserPromptPart,
                    *deltas,
                ),
            )
            for part in message.parts
        )
        kind = _pydantic_entry_kind(message, checkpoint=checkpoint, unknown=unknown)
        unknown = unknown or kind == "unknown"
        has_mixed_system_prompt = any(
            isinstance(part, SystemPromptPart) for part in message.parts
        ) and any(not isinstance(part, SystemPromptPart) for part in message.parts)
        bound_reasoning = any(_is_bound_reasoning(part) for part in message.parts)
        encoded, media_tokens = projected_json_bytes(canonical)
        fingerprint = fingerprint_value(canonical)
        return NativeHistoryEntryRef(
            index=index,
            entry_id=f"pydantic_{index}_{fingerprint[:16]}",
            fingerprint=fingerprint,
            kind=kind,
            token_estimate=conservative_token_estimate(encoded) + media_tokens,
            part_kinds=part_kinds,
            lifecycle_ids=open_ids,
            closes_lifecycle_ids=close_ids,
            artifact_refs=extract_artifact_refs(canonical),
            complete=getattr(message, "state", "complete") == "complete",
            checkpoint=checkpoint,
            response_complete=any(_ends_response(part) for part in message.parts),
            unknown=unknown,
            provider_required=(
                has_mixed_system_prompt
                or any(isinstance(part, deltas) for part in message.parts)
                or any(
                    isinstance(part, (LoadCapabilityCallPart, LoadCapabilityReturnPart))
                    for part in message.parts
                )
                or any(
                    _is_signed_reasoning(part) and not _leaves_with_its_turn(part)
                    for part in message.parts
                )
                or _contains_provider_replay_data(_without_turn_reasoning(canonical))
            ),
            bound_reasoning=bound_reasoning,
            sealed_reasoning=any(
                _is_signed_reasoning(part) and part.provider_name == "openai"
                for part in message.parts
            ),
            searchable_text=encoded.decode("utf-8", errors="replace"),
            origins=tuple(
                HistoryOrigin(
                    kind="tool-call" if isinstance(part, BaseToolCallPart) else "tool-result",
                    tool_name=part.tool_name,
                    tool_call_id=part.tool_call_id or None,
                )
                for part in message.parts
                if isinstance(part, (BaseToolCallPart, BaseToolReturnPart))
            ),
        )

    @staticmethod
    def _checkpoint_message(
        checkpoint: CompactionCheckpoint,
        *,
        serialized: bool,
    ) -> object:
        from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, UserPromptPart

        message = ModelRequest(
            parts=[UserPromptPart(content=render_checkpoint(checkpoint))],
            timestamp=datetime.fromtimestamp(0, tz=timezone.utc),
            metadata={"kedi_compaction_checkpoint": checkpoint.checkpoint_id},
        )
        if serialized:
            return ModelMessagesTypeAdapter.dump_python([message], mode="json")[0]
        return message


def with_response_complete(request: ModelRequest) -> ModelRequest:
    """``request``, whose tool returns ended the response. A return says so, and not the request:
    Pydantic AI joins the request to the next turn's prompt, and only its parts stay as they are."""
    from pydantic_ai.messages import ToolReturnPart

    parts = [
        replace(part, metadata={**(part.metadata or {}), RESPONSE_COMPLETE_METADATA_KEY: True})
        if isinstance(part, ToolReturnPart) and isinstance(part.metadata or {}, dict)
        else part
        for part in request.parts
    ]
    return replace(request, parts=parts)


def _ends_response(part: object) -> bool:
    metadata = getattr(part, "metadata", None)
    return isinstance(metadata, dict) and metadata.get(RESPONSE_COMPLETE_METADATA_KEY) is True


def split_finished_turns(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """The messages with the end of a turn and the next turn's prompt as two requests. A history is
    shortened by whole turns, and the run's history has the two as one."""
    split: list[ModelMessage] = []
    for message in messages:
        ends = [index for index, part in enumerate(message.parts, 1) if _ends_response(part)]
        if ends and ends[-1] < len(message.parts):
            split.append(replace(message, parts=message.parts[: ends[-1]]))
            message = replace(message, parts=message.parts[ends[-1] :])
        split.append(message)
    return split


def _history_state_deltas() -> tuple[type[Any], ...]:
    """Parts that record a change to the conversation's state from that point on: the tools,
    instructions, model settings or loaded capabilities. They stay in place in the history."""
    from pydantic_ai.messages import (
        CapabilityLoadDeltaPart,
        InstructionDeltaPart,
        ModelSettingsDeltaPart,
        ToolAvailabilityDeltaPart,
    )

    return (
        CapabilityLoadDeltaPart,
        InstructionDeltaPart,
        ModelSettingsDeltaPart,
        ToolAvailabilityDeltaPart,
    )


def _pydantic_entry_kind(
    message: ModelRequest | ModelResponse,
    *,
    checkpoint: bool,
    unknown: bool,
) -> HistoryEntryKind:
    from pydantic_ai.messages import (
        BaseToolCallPart,
        BaseToolReturnPart,
        FilePart,
        ModelRequest,
        RetryFeedbackPart,
        SystemPromptPart,
        TextPart,
        ThinkingPart,
        ToolReturnPart,
        UserPromptPart,
    )

    if unknown:
        return "unknown"
    if checkpoint:
        return "checkpoint"
    parts = message.parts
    if isinstance(message, ModelRequest):
        if any(isinstance(part, UserPromptPart) for part in parts):
            return "user"
        # A retried tool call is answered by its own return part, marked `outcome="retried"`.
        retried = [isinstance(p, ToolReturnPart) and p.outcome == "retried" for p in parts]
        if any(isinstance(p, BaseToolReturnPart) and not r for p, r in zip(parts, retried)):
            return "tool-result"
        if any(retried) or any(isinstance(part, RetryFeedbackPart) for part in parts):
            return "retry"
        if any(isinstance(part, (SystemPromptPart, *_history_state_deltas())) for part in parts):
            return "system"
    if any(isinstance(part, BaseToolCallPart) for part in parts):
        return "tool-call"
    if any(isinstance(part, BaseToolReturnPart) for part in parts):
        return "tool-result"
    if any(isinstance(part, TextPart) for part in parts):
        return "assistant"
    if any(isinstance(part, FilePart) for part in parts):
        return "assistant"
    if any(isinstance(part, ThinkingPart) for part in parts):
        return "reasoning"
    return "unknown"


def _is_bound_reasoning(part: object) -> bool:
    """Anthropic thinking, on every platform of the Messages API (Bedrock Converse is `bedrock`)."""
    from pydantic_ai.messages import ThinkingPart

    return isinstance(part, ThinkingPart) and part.provider_name == "anthropic"


def _is_signed_reasoning(part: object) -> TypeGuard[ThinkingPart]:
    from pydantic_ai.messages import ThinkingPart

    return isinstance(part, ThinkingPart) and bool(
        part.signature
        or part.provider_details
        or (part.id and part.id not in _CHAT_THINKING_FIELD_IDS)
    )


def _leaves_with_its_turn(part: ThinkingPart) -> bool:
    return part.provider_name in _TURN_REASONING_PROVIDERS


def _without_turn_reasoning(canonical: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **canonical,
        "parts": [
            part
            for part in canonical.get("parts", ())
            if not (
                part.get("part_kind") == "thinking"
                and part.get("provider_name") in _TURN_REASONING_PROVIDERS
            )
        ],
    }


def _contains_provider_replay_data(value: object) -> bool:
    """Detect opaque provider payloads that must remain byte-for-byte replayable."""

    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, Mapping):
            mapping = cast("Mapping[object, object]", current)
            if any(
                mapping.get(key) not in (None, "", [], {})
                for key in (
                    "signature",
                    "reasoning_signature",
                    "thinking_signature",
                    "encrypted_content",
                )
            ):
                return True
            pending.extend(mapping.values())
        elif isinstance(current, Sequence) and not isinstance(
            current,
            (str, bytes, bytearray),
        ):
            pending.extend(current)
    return False


def _storage_format(
    values: tuple[object, ...],
    *,
    native_types: tuple[type[object], ...],
) -> HistoryStorageFormat:
    if not values or all(isinstance(value, Mapping) for value in values):
        return "serialized"
    if all(isinstance(value, native_types) for value in values):
        return "native"
    return "mixed"
