from __future__ import annotations

import json
import math
import secrets
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Any, Generator, Iterator, Literal

from kedi import _durability
from kedi.artifacts import telemetry
from kedi.artifacts.cleanup import cleanup_service
from kedi.artifacts.errors import (
    ArtifactExpiredError,
    ArtifactInputError,
    ArtifactQuotaExceededError,
    ArtifactReleasedError,
    ToolOutputTooLargeError,
)
from kedi.artifacts.history import ArtifactHistory
from kedi.artifacts.models import (
    ArtifactChunk,
    ArtifactHandle,
    ArtifactRecord,
    ArtifactRef,
    ArtifactReleaseResult,
    ArtifactSearchResult,
    ArtifactStatus,
)
from kedi.artifacts.policy import ArtifactPolicy
from kedi.artifacts.serialization import SerializedArtifact, serialize_artifact
from kedi.artifacts.store import ArtifactStore, FileArtifactStore, InMemoryArtifactStore, store_size
from kedi.artifacts.stream import ArtifactStream
from kedi.artifacts.stream_writer import _artifact_kind, _StreamingWrite
from kedi.artifacts.streaming import ArtifactStreamEncoder

from .policy import MAX_INLINE_TOOL_RESULT_BYTES


class ArtifactManager:
    """Session-scoped artifact creation, lookup, and lifecycle coordinator."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        history: ArtifactHistory | None = None,
        monotonic: Any = time.monotonic,
        wall_clock: Any = lambda: datetime.now(timezone.utc),
        durable_root: Path | None = None,
    ) -> None:
        self.session_id = session_id or f"session_{secrets.token_urlsafe(18)}"
        self.history = history or ArtifactHistory()
        self._durable_root = durable_root.expanduser().resolve() if durable_root else None
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._memory_store = InMemoryArtifactStore()
        self._file_stores: dict[Path, FileArtifactStore] = {}
        self._ref_stores: dict[str, ArtifactStore] = {}
        self._ref_policies: dict[str, ArtifactPolicy] = {}
        self._metered_active_refs: dict[str, int] = {}
        self._ref_counters: dict[str, int] = defaultdict(int)
        self._reserved_artifacts = 0
        self._reserved_bytes = 0
        self._lock = RLock()
        self._last_cleanup = 0.0
        self._cleanup_interval_seconds = 60.0
        self._closed = False
        self._placed = False
        self._lifetime: Literal["default", "keep"] | float | None = None
        if session_id is None:
            place = _durability._placed_artifacts(self)
            if place is not None:
                self._place(place)

    def _place(self, place: _durability._ArtifactPlace) -> None:
        """Keep this inventory where a durable run placed it (#119): on disk, under the session
        the run names, in the state the run recorded last."""

        self.session_id = place.session_id
        self._durable_root = place.root.expanduser().resolve()
        self._placed = True
        self._lifetime = place.lifetime
        if place.checkpoint is None:
            # Files of an attempt that died before a record named them.
            if (self._durable_root / self.session_id).is_dir():
                FileArtifactStore(self._durable_root).delete_session(self.session_id)
            return
        self.history = ArtifactHistory.from_checkpoint(place.checkpoint["history"])
        self._restore_records(place.checkpoint["records"])
        if place.lifetime != "default":
            try:
                self._relive(place.checkpoint["records"], place.lifetime)
            except BaseException:
                self.close()
                raise

    def _relive(self, values: list[Any], lifetime: Literal["keep"] | float) -> None:
        """Give the artifacts the run recorded active the lifetime it now sets, from when each
        was made (an artifact it recorded expired or released stays so)."""

        monotonic_now = self._monotonic()
        wall_now = self._wall_clock()
        active = {value["ref_id"] for value in values if value["status"] == "active"}
        for record in self._all_records():
            if record.ref_id not in active:
                continue
            record.idle_ttl_seconds = None
            if lifetime == "keep":
                remaining = math.inf
            else:
                remaining = lifetime - (wall_now - record.ref.created_at).total_seconds()
            record.expires_monotonic = monotonic_now + remaining
            revived = remaining > 0 and record.status is not ArtifactStatus.ACTIVE
            record.status = ArtifactStatus.ACTIVE if remaining > 0 else ArtifactStatus.EXPIRED
            if revived and _file_digest(record.payload) != record.digest:
                raise ValueError(f"artifact checkpoint reference {record.ref_id!r} is corrupt")
            if record.status is ArtifactStatus.ACTIVE:
                self._metered_active_refs[record.ref_id] = record.ref.size_bytes
            else:
                self._metered_active_refs.pop(record.ref_id, None)
        if self._metered_active_refs:
            cleanup_service.register(self)

    def _lifetimes(self, policy: ArtifactPolicy) -> tuple[float | None, float | None]:
        """How long an artifact made under ``policy`` lives from when it is made, and from its
        last read (None: no limit). In a durable run's inventory (#119) the run's setting decides;
        by default only a ``ttl`` or ``idle_ttl`` the program set applies."""

        effective = policy.resolved()
        if self._lifetime is None:
            return effective.ttl_seconds, effective.idle_ttl_seconds
        if self._lifetime == "keep":
            return None, None
        if self._lifetime != "default":
            return self._lifetime, None
        given = policy._specified_fields
        return (
            effective.ttl_seconds if "ttl_seconds" in given else None,
            effective.idle_ttl_seconds if "idle_ttl_seconds" in given else None,
        )

    def empty_copy(self) -> ArtifactManager:
        """A new, empty inventory with its own session, stored the way this one stores."""

        return ArtifactManager(
            monotonic=self._monotonic,
            wall_clock=self._wall_clock,
            durable_root=self._durable_root,
        )

    @property
    def cleanup_interval_seconds(self) -> float:
        with self._lock:
            return self._cleanup_interval_seconds

    def artifactize(
        self,
        value: Any,
        *,
        policy: ArtifactPolicy,
        source: str | None = None,
        sensitive: bool = False,
        provenance: dict[str, Any] | None = None,
    ) -> Any:
        effective = policy.resolved()
        if not effective.enabled:
            return value
        serialized = serialize_artifact(
            value,
            preview_chars=effective.preview_chars,
            require_persistable=effective.store == "file",
        )
        if serialized.size_bytes < effective.threshold_bytes:
            return value

        return self._store_serialized(
            value,
            serialized=serialized,
            policy=effective,
            lifetimes=self._lifetimes(policy),
            source=source,
            sensitive=sensitive,
            provenance=provenance,
        )

    def admit_tool_result(
        self,
        value: Any,
        *,
        policy: ArtifactPolicy,
        source: str | None = None,
        sensitive: bool = False,
        provenance: dict[str, Any] | None = None,
    ) -> Any:
        """Admit a materialized tool result without allowing oversized inline history."""

        effective = policy.resolved()
        serialized = serialize_artifact(
            value,
            preview_chars=effective.preview_chars,
            require_persistable=effective.enabled and effective.store == "file",
        )
        should_artifact = effective.enabled and (
            serialized.size_bytes >= effective.threshold_bytes
            or serialized.size_bytes > MAX_INLINE_TOOL_RESULT_BYTES
        )
        if not should_artifact and serialized.size_bytes <= MAX_INLINE_TOOL_RESULT_BYTES:
            telemetry.record_output_admission(
                decision="inline",
                size_bytes=serialized.size_bytes,
            )
            return value
        if not effective.enabled:
            telemetry.record_output_admission(
                decision="rejected",
                size_bytes=serialized.size_bytes,
            )
            raise ToolOutputTooLargeError(
                size_bytes=serialized.size_bytes,
                limit_bytes=MAX_INLINE_TOOL_RESULT_BYTES,
            )
        telemetry.record_output_admission(
            decision="artifact",
            size_bytes=serialized.size_bytes,
        )
        return self._store_serialized(
            value,
            serialized=serialized,
            policy=effective,
            lifetimes=self._lifetimes(policy),
            source=source,
            sensitive=sensitive,
            provenance=provenance,
        )

    def _store_serialized(
        self,
        value: Any,
        *,
        serialized: SerializedArtifact,
        policy: ArtifactPolicy,
        lifetimes: tuple[float | None, float | None],
        source: str | None,
        sensitive: bool,
        provenance: dict[str, Any] | None = None,
    ) -> Any:
        effective = policy
        ttl, idle_ttl = lifetimes

        with telemetry.artifact_span(
            "create",
            session_id=self.session_id,
            source=source or "",
            size_bytes=serialized.size_bytes,
            store=effective.store,
        ):
            with self._lock:
                self._ensure_open()
                self._cleanup_interval_seconds = min(
                    self._cleanup_interval_seconds,
                    effective.cleanup_interval_seconds,
                )
                self._maybe_cleanup_locked()
                store = self._store_for_policy(effective)
                reused = self._reusable_record(
                    store,
                    serialized=serialized,
                    policy=effective,
                    source=source,
                    sensitive=sensitive,
                    provenance=provenance,
                )
                if reused is not None:
                    reused.last_accessed_monotonic = self._monotonic()
                    return ArtifactHandle(ref=reused.ref, manager=self)
                try:
                    self._enforce_quota(effective, serialized.size_bytes)
                except ArtifactQuotaExceededError:
                    telemetry.record_quota_rejection()
                    raise

                now_monotonic = self._monotonic()
                now_wall = self._wall_clock()
                ref_id = self._new_ref_id(source)
                ref = ArtifactRef[Any](
                    ref_id=ref_id,
                    logical_type=serialized.logical_type,
                    media_type=serialized.media_type,
                    summary=serialized.summary,
                    preview=serialized.preview,
                    size_bytes=serialized.size_bytes,
                    char_count=serialized.char_count,
                    created_at=now_wall,
                    expires_at=None if ttl is None else now_wall + timedelta(seconds=ttl),
                    sensitive=sensitive,
                )
                record = ArtifactRecord(
                    ref=ref,
                    session_id=self.session_id,
                    codec=serialized.codec,
                    status=ArtifactStatus.ACTIVE,
                    created_monotonic=now_monotonic,
                    last_accessed_monotonic=now_monotonic,
                    expires_monotonic=now_monotonic + (math.inf if ttl is None else ttl),
                    idle_ttl_seconds=idle_ttl,
                    source=source,
                    digest=serialized.digest,
                    provenance=dict(provenance) if provenance is not None else None,
                )
                store.put(record, serialized)
                self._ref_stores[ref_id] = store
                self._ref_policies[ref_id] = effective
                self._metered_active_refs[ref_id] = ref.size_bytes
                self.history.append(
                    "artifact_created",
                    ref_id=ref_id,
                    data={
                        "logical_type": ref.logical_type,
                        "media_type": ref.media_type,
                        "size_bytes": ref.size_bytes,
                        "source": source,
                    },
                )
                telemetry.record_created(
                    size_bytes=ref.size_bytes,
                    context_bytes_avoided=ref.size_bytes - len(ref.preview.encode("utf-8")),
                )
                cleanup_service.register(self)
                _durability._noted_artifact(ref_id, placed=self._placed)
                return ArtifactHandle(ref=ref, manager=self)

    def artifactize_stream(
        self,
        stream: ArtifactStream[Any],
        *,
        policy: ArtifactPolicy,
        source: str | None = None,
        sensitive: bool = False,
    ) -> Any:
        """Consume a synchronous stream once and store it without full materialization."""

        return self._consume_stream(
            stream,
            stream.iter_chunks(),
            policy=policy,
            source=source,
            sensitive=sensitive,
        )

    async def artifactize_stream_async(
        self,
        stream: ArtifactStream[Any],
        *,
        policy: ArtifactPolicy,
        source: str | None = None,
        sensitive: bool = False,
    ) -> Any:
        """Consume a sync or async stream once and store it without full materialization."""

        effective = policy.resolved()
        encoder = ArtifactStreamEncoder(stream, preview_chars=effective.preview_chars)
        state = _StreamingWrite(
            self, effective, self._lifetimes(policy), source, sensitive, stream, encoder
        )
        try:
            state.accept(encoder.start())
            async for chunk in stream.aiter_chunks():
                state.accept_chunk(encoder.encode(chunk))
            tail, streamed = encoder.finish()
            state.accept(tail)
            return state.finish(streamed)
        except BaseException as exc:
            state.abort(exc)
            await stream.aclose()
            raise

    def get_value(self, ref_id: str) -> Any:
        with self._lease(ref_id) as (store, record):
            return store.get_value(self.session_id, record.ref_id)

    def handle(self, ref_id: str) -> ArtifactHandle[Any]:
        """A handle to the artifact ``ref_id`` of this inventory, active or not."""
        with self._lock:
            return ArtifactHandle(ref=self._record(ref_id, allow_inactive=True).ref, manager=self)

    def metadata(self, ref_id: str) -> dict[str, Any]:
        with self._lease(ref_id) as (_, record):
            return {
                **record.ref.model_dump(mode="json"),
                "status": record.status.value,
                "source": record.source,
                "provenance": dict(record.provenance) if record.provenance is not None else None,
            }

    def derivation_depth(self, source_refs: tuple[str, ...]) -> int:
        """Compute a child depth from retained metadata, including released parents."""
        with self._lock:
            self._ensure_open()
            depths = [0]
            for ref_id in source_refs:
                record = self._record(ref_id, allow_inactive=True)
                depth = (record.provenance or {}).get("derivation_depth", 0)
                if type(depth) is not int or depth < 0:
                    raise ArtifactInputError("artifact provenance derivation_depth is invalid")
                depths.append(depth)
            return max(depths) + 1

    def find(
        self,
        ref_id: str,
        pattern: str,
        *,
        max_matches: int = 20,
        context_chars: int = 120,
    ) -> list[dict[str, Any]]:
        """Find literal text with bounded store reads and cross-chunk matching."""

        if not pattern:
            raise ArtifactInputError("artifact search pattern cannot be empty")
        if max_matches <= 0:
            raise ArtifactInputError("artifact max_matches must be positive")
        max_matches = min(max_matches, 100)
        with self._lease(ref_id) as (store, record):
            policy = self._ref_policies[ref_id]
            chunk_chars = min(policy.read_max_chars, 65_536)
            offset = 0
            overlap = ""
            results: list[dict[str, Any]] = []
            seen_offsets: set[int] = set()
            while len(results) < max_matches:  # pragma: no branch - validated positive limit
                content, next_offset, complete = store.read_projection(
                    self.session_id,
                    record.ref_id,
                    offset=offset,
                    offset_from="start",
                    max_chars=chunk_chars,
                )
                window = overlap + content
                base = offset - len(overlap)
                cursor = 0
                while len(results) < max_matches:
                    index = window.find(pattern, cursor)
                    if index < 0:
                        break
                    absolute = base + index
                    if absolute not in seen_offsets:
                        seen_offsets.add(absolute)
                        left = max(0, index - context_chars)
                        right = min(len(window), index + len(pattern) + context_chars)
                        results.append(
                            {
                                "offset": absolute,
                                "match": pattern,
                                "context": window[left:right],
                            }
                        )
                    cursor = index + max(1, len(pattern))
                if complete or next_offset is None:
                    break
                overlap = window[-(len(pattern) - 1) :] if len(pattern) > 1 else ""
                offset = next_offset
            return results

    def read(
        self,
        ref_id: str,
        *,
        offset: int = 0,
        offset_from: Literal["start", "end"] = "start",
        max_chars: int = -1,
        path: str | None = None,
    ) -> ArtifactChunk:
        with telemetry.artifact_span(
            "read",
            session_id=self.session_id,
            ref_id=ref_id,
            offset=offset,
            offset_from=offset_from,
            requested_max_chars=max_chars,
            json_path=path is not None,
        ):
            if offset < 0:
                raise ArtifactInputError("artifact read offset must not be negative")
            if offset_from not in {"start", "end"}:
                raise ArtifactInputError("artifact offset_from must be 'start' or 'end'")
            with self._lease(ref_id) as (store, record):
                policy = self._ref_policies[ref_id]
                limit = (
                    policy.read_max_chars
                    if max_chars == -1
                    else min(max_chars, policy.read_max_chars)
                )
                if limit <= 0:
                    raise ArtifactInputError("artifact max_chars must be -1 or positive")
                if path is None:
                    content, next_offset, complete = store.read_projection(
                        self.session_id,
                        ref_id,
                        offset=offset,
                        offset_from=offset_from,
                        max_chars=limit,
                    )
                else:
                    content, next_offset, complete = store.read_json_pointer_projection(
                        self.session_id,
                        ref_id,
                        pointer=path,
                        offset=offset,
                        offset_from=offset_from,
                        max_chars=limit,
                    )
                continuation = None
                if not complete and next_offset is not None:
                    continuation_arguments: dict[str, Any] = {
                        "ref_id": ref_id,
                        "offset": next_offset,
                        "offset_from": offset_from,
                        "max_chars": limit,
                    }
                    if path is not None:
                        continuation_arguments["path"] = path
                    continuation = {
                        "tool": "read_artifact",
                        "arguments": continuation_arguments,
                    }
                chunk = ArtifactChunk(
                    ref_id=ref_id,
                    content=content,
                    offset=offset,
                    next_offset=None if complete else next_offset,
                    complete=complete,
                    media_type=record.ref.media_type,
                    path=path,
                    offset_from=offset_from,
                    requested_max_chars=max_chars,
                    applied_max_chars=limit,
                    returned_chars=len(content),
                    continuation=continuation,
                )
                self.history.append(
                    "artifact_read",
                    ref_id=ref_id,
                    data={
                        "offset": offset,
                        "requested_max_chars": max_chars,
                        "applied_max_chars": limit,
                        "chars": len(content),
                        "returned_chars": len(content),
                        "next_offset": None if complete else next_offset,
                        "complete": complete,
                        "path": path,
                        "offset_from": offset_from,
                    },
                )
                telemetry.record_read(bytes_returned=len(content.encode("utf-8")))
                return chunk

    def query(
        self,
        ref_id: str,
        query: str,
        *,
        max_chars: int = -1,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Return ranked lexical passages within one artifact's read budget."""
        from kedi.artifacts.query import query_passages

        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
            raise ArtifactInputError("artifact top_k must be an integer from 1 to 10")
        if (
            isinstance(max_chars, bool)
            or not isinstance(max_chars, int)
            or (max_chars != -1 and max_chars <= 0)
        ):
            raise ArtifactInputError("artifact max_chars must be -1 or a positive integer")
        with telemetry.artifact_span("query", session_id=self.session_id, ref_id=ref_id):
            with self._lease(ref_id) as (store, record):
                policy = self._ref_policies[ref_id]
                limit = (
                    policy.read_max_chars
                    if max_chars == -1
                    else min(max_chars, policy.read_max_chars)
                )

                def blocks() -> Iterator[str]:
                    offset = 0
                    while True:
                        content, next_offset, complete = store.read_projection(
                            self.session_id,
                            record.ref_id,
                            offset=offset,
                            offset_from="start",
                            max_chars=65_536,
                        )
                        yield content
                        if complete or next_offset is None:
                            break
                        offset = next_offset

                result = query_passages(blocks(), query=query, max_chars=limit, top_k=top_k)
                result.update(
                    ref_id=ref_id,
                    media_type=record.ref.media_type,
                    retrieval="lexical_bm25",
                    requested_max_chars=max_chars,
                    applied_max_chars=limit,
                    exhaustive=False,
                )
                self.history.append(
                    "artifact_query",
                    ref_id=ref_id,
                    data={
                        "returned_chars": result["returned_chars"],
                        "matches": len(result["matches"]),
                        "applied_max_chars": limit,
                    },
                )
                telemetry.record_read(
                    bytes_returned=sum(
                        len(item["content"].encode("utf-8")) for item in result["matches"]
                    )
                )
                return result

    def search(
        self,
        query: str | None = None,
        *,
        limit: int = 20,
    ) -> list[ArtifactSearchResult]:
        with telemetry.artifact_span(
            "search",
            session_id=self.session_id,
            limit=limit,
            has_query=query is not None,
        ) as span:
            if limit <= 0:
                raise ArtifactInputError("artifact search limit must be positive")
            self.cleanup_expired()
            needle = query.casefold() if query else None
            records = sorted(
                self._all_records(),
                key=lambda record: record.ref.created_at,
                reverse=True,
            )
            results: list[ArtifactSearchResult] = []
            for record in records:
                if record.status is not ArtifactStatus.ACTIVE:
                    continue
                haystack = " ".join(
                    (
                        record.ref.ref_id,
                        record.ref.logical_type,
                        record.ref.media_type,
                        record.ref.summary,
                        record.source or "",
                    )
                ).casefold()
                if needle is not None and needle not in haystack:
                    continue
                results.append(
                    ArtifactSearchResult(
                        ref_id=record.ref_id,
                        logical_type=record.ref.logical_type,
                        media_type=record.ref.media_type,
                        summary=record.ref.summary,
                        size_bytes=record.ref.size_bytes,
                        source=record.source,
                        status=record.status,
                        created_at=record.ref.created_at,
                        expires_at=record.ref.expires_at,
                    )
                )
                if len(results) >= min(limit, 100):
                    break
            span.set_attribute("kedi.artifact.search_results", len(results))
            return results

    def has_active_artifacts(self) -> bool:
        """Return whether this session owns content that an agent may need to read."""

        self.cleanup_expired()
        with self._lock:
            return any(record.status is ArtifactStatus.ACTIVE for record in self._all_records())

    def release(self, ref_id: str) -> ArtifactReleaseResult:
        with telemetry.artifact_span(
            "release",
            session_id=self.session_id,
            ref_id=ref_id,
        ):
            with self._lock:
                record = self._record(ref_id, allow_inactive=True)
                if record.status is ArtifactStatus.RELEASED:
                    return ArtifactReleaseResult(
                        ref_id=ref_id,
                        status=record.status,
                        already_released=True,
                    )
                if record.status is ArtifactStatus.EXPIRED:
                    raise ArtifactExpiredError(f"artifact {ref_id!r} has expired")
                record.status = (
                    ArtifactStatus.PENDING_RELEASE
                    if record.active_readers
                    else ArtifactStatus.RELEASED
                )
                if record.status is ArtifactStatus.RELEASED:
                    self._delete_payload(record)
                self.history.append("artifact_released", ref_id=ref_id)
                telemetry.record_released()
                return ArtifactReleaseResult(
                    ref_id=ref_id,
                    status=record.status,
                )

    def cleanup_expired(self) -> int:
        started = time.perf_counter()
        try:
            with self._lock:
                if self._closed:
                    return 0
                now = self._monotonic()
                candidates = tuple(
                    record for record in self._all_records() if _is_expired(record, now=now)
                )
                self._last_cleanup = now
                if not candidates:
                    return 0

                for record in candidates:
                    with telemetry.artifact_span(
                        "expire",
                        session_id=self.session_id,
                        ref_id=record.ref_id,
                    ):
                        record.status = ArtifactStatus.EXPIRED
                        if not record.active_readers:
                            self._delete_payload(record)
                        self.history.append("artifact_expired", ref_id=record.ref_id)
                        telemetry.record_expired()
                return len(candidates)
        except BaseException as exc:
            with telemetry.artifact_span(
                "cleanup",
                session_id=self.session_id,
                outcome="error",
            ) as span:
                span.record_exception(exc)
            raise
        finally:
            telemetry.record_cleanup(duration_seconds=time.perf_counter() - started)

    def stats(self) -> dict[str, int]:
        records = self._all_records()
        active_count, active_bytes = store_size(records)
        return {
            "active_artifacts": active_count,
            "active_bytes": active_bytes,
            "released_artifacts": sum(
                record.status is ArtifactStatus.RELEASED for record in records
            ),
            "expired_artifacts": sum(record.status is ArtifactStatus.EXPIRED for record in records),
        }

    def lifecycle_snapshot(self) -> tuple[frozenset[str], frozenset[str]]:
        """Return live and known refs without depending on recent diagnostic events."""
        with self._lock:
            self._ensure_open()
            records = self._all_records()
            now = self._monotonic()
            return (
                frozenset(
                    record.ref_id
                    for record in records
                    if record.status is ArtifactStatus.ACTIVE and not _is_expired(record, now=now)
                ),
                frozenset(record.ref_id for record in records),
            )

    def export_checkpoint(self, *, history_since: int = 1) -> dict[str, Any]:
        """The inventory's state: every record, and the history from sequence ``history_since``
        on."""
        if self._durable_root is None:
            raise RuntimeError("artifact checkpoint requires a durable store")
        with self._lock:
            self._ensure_open()
            records = []
            monotonic_now = self._monotonic()
            wall_now = self._wall_clock()
            for record in self._all_records():
                policy = self._ref_policies[record.ref_id]
                records.append(
                    {
                        "ref_id": record.ref_id,
                        "status": record.status.value,
                        "digest": record.digest,
                        "idle_expires_at": (
                            (
                                wall_now
                                + timedelta(
                                    seconds=record.last_accessed_monotonic
                                    + record.idle_ttl_seconds
                                    - monotonic_now
                                )
                            ).isoformat()
                            if record.idle_ttl_seconds is not None
                            else None
                        ),
                        "policy": {
                            item.name: (str(value) if isinstance(value, Path) else value)
                            for item in fields(policy)
                            if not item.name.startswith("_")
                            for value in (getattr(policy, item.name),)
                        },
                    }
                )
            checkpoint = {
                "session_id": self.session_id,
                "records": records,
                "history": self.history.export_checkpoint(since=history_since),
            }
            json.dumps(checkpoint, allow_nan=False)
            return checkpoint

    def prune_inactive_payloads(self, checkpoint: dict[str, Any]) -> int:
        if self._durable_root is None:
            return 0
        if checkpoint.get("session_id") != self.session_id:
            raise ValueError("artifact checkpoint belongs to another session")
        committed_inactive = {
            value["ref_id"]
            for value in checkpoint["records"]
            if value["status"]
            in {
                ArtifactStatus.RELEASED.value,
                ArtifactStatus.EXPIRED.value,
                ArtifactStatus.PENDING_RELEASE.value,
            }
        }
        with self._lock:
            self._ensure_open()
            pruned = 0
            for record in self._all_records():
                if record.ref_id not in committed_inactive or record.active_readers:
                    continue
                if record.status not in {ArtifactStatus.RELEASED, ArtifactStatus.EXPIRED}:
                    continue
                store = self._ref_stores[record.ref_id]
                if not isinstance(store, FileArtifactStore):
                    raise RuntimeError("durable artifact is not file-backed")
                store.prune_inactive_payload(self.session_id, record.ref_id)
                pruned += 1
            return pruned

    @classmethod
    def from_checkpoint(cls, data: dict[str, Any], *, durable_root: Path) -> ArtifactManager:
        if not isinstance(data, dict):
            raise ValueError("artifact checkpoint must be an object")
        session_id = data.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("artifact checkpoint session ID is invalid")
        history = ArtifactHistory.from_checkpoint(data.get("history"))
        values = data.get("records")
        if not isinstance(values, list):
            raise ValueError("artifact checkpoint records must be a list")
        manager = cls(
            session_id=session_id,
            history=history,
            durable_root=durable_root,
        )
        manager._restore_records(values)
        return manager

    def _restore_records(self, values: list[Any]) -> None:
        """Restore the records of a checkpoint from this inventory's files, and delete the files
        of the session that no record names."""

        root = self._durable_root
        assert root is not None
        session_id = self.session_id
        manager = self
        expected: set[str] = set()
        try:
            store = FileArtifactStore(root)
            manager._file_stores[root] = store
            monotonic_now = manager._monotonic()
            wall_now = manager._wall_clock()
            restored = {
                record.ref_id: record
                for record in store.restore_session(
                    session_id,
                    monotonic_now=monotonic_now,
                    wall_now=wall_now,
                )
            }
            for value in values:
                if not isinstance(value, dict) or not isinstance(value.get("ref_id"), str):
                    raise ValueError("artifact checkpoint reference is invalid")
                ref_id = value["ref_id"]
                if ref_id in expected or ref_id not in restored:
                    raise ValueError(
                        f"artifact checkpoint reference {ref_id!r} is missing or repeated"
                    )
                expected.add(ref_id)
                record = restored[ref_id]
                if value.get("digest") != record.digest or record.payload is None:
                    raise ValueError(
                        f"artifact checkpoint reference {ref_id!r} has invalid metadata"
                    )
                policy = ArtifactPolicy.patch(value["policy"]).resolved()
                saved_status = ArtifactStatus(value["status"])
                if saved_status is ArtifactStatus.PENDING_RELEASE:
                    saved_status = ArtifactStatus.RELEASED
                if policy.idle_ttl_seconds is not None:
                    idle_deadline = value.get("idle_expires_at")
                    if not isinstance(idle_deadline, str):
                        raise ValueError("artifact checkpoint idle deadline is invalid")
                    deadline = datetime.fromisoformat(idle_deadline)
                    if deadline.tzinfo is None:
                        raise ValueError("artifact checkpoint idle deadline needs a timezone")
                    remaining = (deadline - wall_now).total_seconds()
                    record.idle_ttl_seconds = policy.idle_ttl_seconds
                    record.last_accessed_monotonic = (
                        monotonic_now + remaining - policy.idle_ttl_seconds
                    )
                    if remaining <= 0 and saved_status is ArtifactStatus.ACTIVE:
                        saved_status = ArtifactStatus.EXPIRED
                if (
                    record.status is ArtifactStatus.EXPIRED
                    and saved_status is ArtifactStatus.ACTIVE
                ):
                    saved_status = ArtifactStatus.EXPIRED
                if saved_status is ArtifactStatus.ACTIVE:
                    if _file_digest(record.payload) != record.digest:
                        raise ValueError(f"artifact checkpoint reference {ref_id!r} is corrupt")
                record.status = saved_status
                manager._ref_stores[ref_id] = store
                manager._ref_policies[ref_id] = policy
                if saved_status is ArtifactStatus.ACTIVE:
                    manager._metered_active_refs[ref_id] = record.ref.size_bytes
                    telemetry.record_active(size_bytes=record.ref.size_bytes)
                kind, separator, counter = ref_id.rpartition("_")
                if separator and counter.isdecimal():
                    manager._ref_counters[kind] = max(manager._ref_counters[kind], int(counter))
            for ref_id in restored.keys() - expected:
                store.discard(session_id, ref_id)
            if manager._metered_active_refs:
                cleanup_service.register(manager)
        except BaseException:
            manager.close()
            raise

    def discard(self) -> None:
        """Close this inventory and delete what it stored on disk.

        For an inventory nobody opens again, such as an evaluation row's (#409): its session id
        is never handed out, so its files could only accumulate.
        """

        with self._lock:
            stores = tuple(self._file_stores.values())
            self.close()
            if self._placed:
                return  # a durable run's: a resume restores it from its files (#119)
            for store in stores:
                store.delete_session(self.session_id)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            cleanup_service.unregister(self)
            for size_bytes in self._metered_active_refs.values():
                telemetry.record_payload_removed(size_bytes=size_bytes)
            self._metered_active_refs.clear()
            self._memory_store.close()
            for store in self._file_stores.values():
                store.close()
            self._file_stores.clear()
            self._ref_stores.clear()
            self._ref_policies.clear()
            self._ref_counters.clear()
            self._reserved_artifacts = 0
            self._reserved_bytes = 0

    @contextmanager
    def _lease(
        self,
        ref_id: str,
    ) -> Generator[tuple[ArtifactStore, ArtifactRecord], None, None]:
        with self._lock:
            self._maybe_cleanup_locked()
            record = self._record(ref_id, allow_inactive=False)
            record.active_readers += 1
            record.last_accessed_monotonic = self._monotonic()
            store = self._ref_stores[ref_id]
        try:
            yield store, record
        finally:
            with self._lock:
                record.active_readers -= 1
                if record.active_readers == 0 and record.status in {
                    ArtifactStatus.PENDING_RELEASE,
                    ArtifactStatus.EXPIRED,
                }:
                    if record.status is ArtifactStatus.PENDING_RELEASE:
                        record.status = ArtifactStatus.RELEASED
                    self._delete_payload(record)

    def _record(self, ref_id: str, *, allow_inactive: bool) -> ArtifactRecord:
        try:
            store = self._ref_stores[ref_id]
        except KeyError:
            return self._memory_store.get_record(self.session_id, ref_id)
        record = store.get_record(self.session_id, ref_id)
        if allow_inactive:
            return record
        if record.status is ArtifactStatus.EXPIRED:
            raise ArtifactExpiredError(f"artifact {ref_id!r} has expired")
        if record.status in {
            ArtifactStatus.RELEASED,
            ArtifactStatus.PENDING_RELEASE,
        }:
            raise ArtifactReleasedError(f"artifact {ref_id!r} was released")
        return record

    def _store_for_policy(self, policy: ArtifactPolicy) -> ArtifactStore:
        if policy.store == "memory" and self._durable_root is None:
            return self._memory_store
        path = self._durable_root or policy.path.expanduser().resolve()
        store = self._file_stores.get(path)
        if store is None:
            store = FileArtifactStore(path)
            self._file_stores[path] = store
            for record in store.restore_session(
                self.session_id,
                monotonic_now=self._monotonic(),
                wall_now=self._wall_clock(),
            ):
                self._ref_stores[record.ref_id] = store
                self._ref_policies[record.ref_id] = policy
                if record.status in {
                    ArtifactStatus.ACTIVE,
                    ArtifactStatus.PENDING_RELEASE,
                }:
                    self._metered_active_refs[record.ref_id] = record.ref.size_bytes
                    telemetry.record_active(size_bytes=record.ref.size_bytes)
                elif self._durable_root is None:
                    self._delete_payload(record)
        return store

    def _enforce_quota(
        self,
        policy: ArtifactPolicy,
        new_size: int,
    ) -> None:
        count, size = store_size(self._all_records())
        if count + self._reserved_artifacts + 1 > policy.max_artifacts:
            raise ArtifactQuotaExceededError(
                f"artifact count would exceed limit {policy.max_artifacts}"
            )
        if size + self._reserved_bytes + new_size > policy.session_quota_bytes:
            raise ArtifactQuotaExceededError(
                "artifact payload would exceed session quota "
                f"{policy.session_quota_bytes} bytes "
                f"(active={size}, requested={new_size})"
            )

    def _reserve_stream(self, policy: ArtifactPolicy, initial_size: int) -> None:
        with self._lock:
            self._enforce_quota(policy, initial_size)
            self._reserved_artifacts += 1
            self._reserved_bytes += initial_size

    def _grow_stream_reservation(self, policy: ArtifactPolicy, size: int) -> None:
        if size == 0:
            return
        with self._lock:
            _, active_size = store_size(self._all_records())
            if active_size + self._reserved_bytes + size > policy.session_quota_bytes:
                telemetry.record_quota_rejection()
                raise ArtifactQuotaExceededError(
                    "artifact payload would exceed session quota "
                    f"{policy.session_quota_bytes} bytes "
                    f"(active={active_size}, reserved={self._reserved_bytes}, requested={size})"
                )
            self._reserved_bytes += size

    def _release_stream_reservation(self, size: int) -> None:
        with self._lock:
            self._reserved_artifacts -= 1
            self._reserved_bytes -= size

    def _consume_stream(
        self,
        stream: ArtifactStream[Any],
        chunks: Iterator[Any],
        *,
        policy: ArtifactPolicy,
        source: str | None,
        sensitive: bool,
    ) -> Any:
        from kedi.agent_adapter.cancellation import check_run_cancelled

        effective = policy.resolved()
        encoder = ArtifactStreamEncoder(stream, preview_chars=effective.preview_chars)
        state = _StreamingWrite(
            self, effective, self._lifetimes(policy), source, sensitive, stream, encoder
        )
        try:
            state.accept(encoder.start())
            for chunk in chunks:
                check_run_cancelled()
                state.accept_chunk(encoder.encode(chunk))
            check_run_cancelled()
            tail, streamed = encoder.finish()
            state.accept(tail)
            return state.finish(streamed)
        except BaseException as exc:
            state.abort(exc)
            stream.close()
            raise

    def _reusable_record(
        self,
        store: ArtifactStore,
        *,
        serialized: SerializedArtifact,
        policy: ArtifactPolicy,
        source: str | None,
        sensitive: bool,
        provenance: dict[str, Any] | None,
    ) -> ArtifactRecord | None:
        """An active artifact holding the same content from the same source, so admitting one
        value again (a later turn, a repeated tool result) keeps its reference ID."""

        if serialized.digest is None or provenance is not None:
            return None
        now = self._monotonic()
        return next(
            (
                record
                for record in store.records(self.session_id)
                if record.status is ArtifactStatus.ACTIVE
                and record.digest == serialized.digest
                and record.source == source
                and record.provenance is None
                and record.ref.sensitive == sensitive
                and self._ref_policies.get(record.ref_id) == policy
                and not _is_expired(record, now=now)
            ),
            None,
        )

    def _new_ref_id(self, source: str | None) -> str:
        kind = _artifact_kind(source)
        while True:
            self._ref_counters[kind] += 1
            ref_id = f"{kind}_{self._ref_counters[kind]}"
            if ref_id not in self._ref_stores:
                return ref_id

    def _register_streamed(
        self,
        *,
        record: ArtifactRecord,
        store: ArtifactStore,
        policy: ArtifactPolicy,
    ) -> ArtifactHandle[Any]:
        ref_id = record.ref_id
        self._ref_stores[ref_id] = store
        self._ref_policies[ref_id] = policy
        self._metered_active_refs[ref_id] = record.ref.size_bytes
        cleanup_service.register(self)
        _durability._noted_artifact(ref_id, placed=self._placed)
        telemetry.record_created(
            size_bytes=record.ref.size_bytes,
            context_bytes_avoided=(record.ref.size_bytes - len(record.ref.preview.encode("utf-8"))),
        )
        self.history.append(
            "artifact_created",
            ref_id=ref_id,
            data={
                "logical_type": record.ref.logical_type,
                "media_type": record.ref.media_type,
                "size_bytes": record.ref.size_bytes,
                "source": record.source,
                "streamed": True,
            },
        )
        return ArtifactHandle(ref=record.ref, manager=self)

    def _discard_streamed(
        self,
        *,
        record: ArtifactRecord,
        store: ArtifactStore,
    ) -> None:
        ref_id = record.ref_id
        store.discard(self.session_id, ref_id)
        self._ref_stores.pop(ref_id, None)
        self._ref_policies.pop(ref_id, None)
        size_bytes = self._metered_active_refs.pop(ref_id, None)
        if size_bytes is not None:
            telemetry.record_payload_removed(size_bytes=size_bytes)

    def _all_records(self) -> tuple[ArtifactRecord, ...]:
        stores: tuple[ArtifactStore, ...] = (
            self._memory_store,
            *self._file_stores.values(),
        )
        return tuple(record for store in stores for record in store.records(self.session_id))

    def _delete_payload(self, record: ArtifactRecord) -> None:
        store = self._ref_stores[record.ref_id]
        if self._durable_root is None:
            store.delete_payload(self.session_id, record.ref_id)
        size_bytes = self._metered_active_refs.pop(record.ref_id, None)
        if size_bytes is not None:
            telemetry.record_payload_removed(size_bytes=size_bytes)

    def _maybe_cleanup_locked(self) -> None:
        if self._monotonic() - self._last_cleanup >= self._cleanup_interval_seconds:
            self.cleanup_expired()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("artifact manager is closed")


def _file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as payload:
        for chunk in iter(lambda: payload.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_expired(record: ArtifactRecord, *, now: float) -> bool:
    if record.status not in {
        ArtifactStatus.ACTIVE,
        ArtifactStatus.PENDING_RELEASE,
    }:
        return False
    idle_deadline = (
        record.last_accessed_monotonic + record.idle_ttl_seconds
        if record.idle_ttl_seconds is not None
        else float("inf")
    )
    return now >= min(record.expires_monotonic, idle_deadline)
