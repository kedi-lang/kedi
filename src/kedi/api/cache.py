from __future__ import annotations

import asyncio
import builtins
import copy
import hashlib
import re
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from itertools import count
from pathlib import Path
from threading import Lock, RLock, get_ident
from types import BuiltinMethodType, MemberDescriptorType, MethodType, ModuleType
from typing import (
    Any,
    Callable,
)
from uuid import UUID

from kedi.agent_adapter import AgentAdapterKind
from kedi.agent_adapter.adapters.lazy import LazyAdapter
from kedi.agent_adapter.approvals.policy import ApprovalPolicy
from kedi.agent_adapter.hooks.models import HOOK_EVENT_NAMES
from kedi.agent_profile import AgentProfile, HookSettings
from kedi.agent_profile.guards import GUARD_BOUNDARIES, GuardSettings
from kedi.api.registration import _callable_name
from kedi.api.state import AdapterLike
from kedi.lang import parse_program

_MEMORY_ADDRESS_RE = re.compile(r" at 0x[0-9a-fA-F]+")
_MAX_STATE_REPR_CHARS = 512


_PARSE_CACHE: dict[tuple[str, str | None, str], Any] = {}
_PARSE_CACHE_LOCK = RLock()

_MAX_PARSE_CACHE_ENTRIES = 1024
_MAX_RESPONSE_CACHE_ENTRIES = 1024


_RESPONSE_CACHE: dict[str, Any] = {}


_RESPONSE_CACHE_LOCK = Lock()


_RESPONSE_CACHE_GENERATION = 0


_RESPONSE_IN_FLIGHT: dict[str, _ResponseFlight] = {}


_CACHE_MISS = object()
_IDENTITY_LOCK = RLock()
_IDENTITY_SERIAL = count()
_IDENTITIES: dict[int, tuple[weakref.ReferenceType[object], int]] = {}
_RETAINED_IDENTITIES: dict[int, tuple[object, int]] = {}


def _object_identity(value: object) -> int:
    """Assign process-local tokens without confusing a recycled Python object address.

    Weakly referenced objects (classes, functions, most instances) keep their token while they
    live, however many there are. Only objects that cannot be weakly referenced are retained,
    and that table is bounded.
    """
    address = id(value)
    evicted = None
    with _IDENTITY_LOCK:
        previous = _IDENTITIES.get(address)
        if previous is not None and previous[0]() is value:
            return previous[1]
        retained = _RETAINED_IDENTITIES.get(address)
        if retained is not None and retained[0] is value:
            return retained[1]
        serial = next(_IDENTITY_SERIAL)

        def forget(reference: weakref.ReferenceType[object]) -> None:
            with _IDENTITY_LOCK:
                current = _IDENTITIES.get(address)
                if current is not None and current[0] is reference:
                    _IDENTITIES.pop(address)

        try:
            reference = weakref.ref(value, forget)
        except TypeError:
            _RETAINED_IDENTITIES[address] = (value, serial)
            if len(_RETAINED_IDENTITIES) > _MAX_RESPONSE_CACHE_ENTRIES:
                evicted = _RETAINED_IDENTITIES.pop(next(iter(_RETAINED_IDENTITIES)))
        else:
            _IDENTITIES[address] = (reference, serial)
    # Releasing a retained object may run its destructor; do that outside the lock.
    del evicted
    return serial


@dataclass(frozen=True)
class _ResponseFlight:
    future: Future[Any]
    owner_thread_id: int
    generation: int


@dataclass(frozen=True)
class CacheInfo:
    parse_entries: int
    response_entries: int


def _source_hash(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _parse_cached(
    *,
    kind: str,
    source: str,
    source_path: str | None = None,
) -> tuple[Any, str]:
    digest = _source_hash(source)
    key = (kind, source_path, digest)
    with _PARSE_CACHE_LOCK:
        program = _PARSE_CACHE.get(key)
        if program is None:
            program = parse_program(source, source_path=source_path)
            _PARSE_CACHE[key] = program
            while len(_PARSE_CACHE) > _MAX_PARSE_CACHE_ENTRIES:
                _PARSE_CACHE.pop(next(iter(_PARSE_CACHE)))
    return program, digest


def cache_info() -> CacheInfo:
    with _PARSE_CACHE_LOCK:
        parse_entries = len(_PARSE_CACHE)
    with _RESPONSE_CACHE_LOCK:
        response_entries = len(_RESPONSE_CACHE)
    return CacheInfo(parse_entries=parse_entries, response_entries=response_entries)


def clear_cache() -> None:
    global _RESPONSE_CACHE_GENERATION
    with _PARSE_CACHE_LOCK:
        _PARSE_CACHE.clear()
    with _RESPONSE_CACHE_LOCK:
        discarded_results = list(_RESPONSE_CACHE.values())
        _RESPONSE_CACHE.clear()
        _RESPONSE_CACHE_GENERATION += 1
    with _IDENTITY_LOCK:
        discarded_identities = list(_RETAINED_IDENTITIES.values())
        _RETAINED_IDENTITIES.clear()
        _IDENTITIES.clear()
    del discarded_results, discarded_identities


_Memo = dict[int, tuple[int, object]]
_SCALARS = (type(None), bool, int, float, complex, str, bytes, range, slice)
_VALUE_TYPES = (datetime, date, time, Decimal, UUID, Path)
_BUILTIN_CONTAINERS = (dict, list, tuple, set, frozenset)


_SCALAR_IDS = frozenset(map(id, _SCALARS))
_BUILTIN_CONTAINER_IDS = frozenset(map(id, _BUILTIN_CONTAINERS))


def _exact(value_type: type, type_ids: frozenset[int]) -> bool:
    # Identity, not equality: a metaclass with a lying __eq__ cannot pass as a builtin.
    return id(value_type) in type_ids


def _stable_repr(value: Any, *, _memo: _Memo | None = None) -> str:
    """A cache-key fragment for one value, rendered in one traversal.

    Scalars, enums, dates, decimals, UUIDs and paths key by value. Every other value is
    numbered the first time one key visits it, and a later visit renders ``ref:N``: sharing
    between arguments (``a is b``, ``a is b[0]``) and reference cycles are part of the key.
    Containers keep the order a program iterates them in (a set's too). Other objects key by
    their repr with addresses scrubbed plus their instance ``__dict__`` and slots; an object
    without readable state, and any callable, keys by a process-local identity token. The memo
    holds each object, so an address cannot be reused while one key is built.
    """
    value_type = type(value)
    if _exact(value_type, _SCALAR_IDS):
        return repr(value)
    memo: _Memo = {} if _memo is None else _memo
    if value_type is MethodType or value_type is BuiltinMethodType:
        receiver = value.__self__
        if not isinstance(receiver, (ModuleType, type(None))):
            # A bound method is its function and its receiver, which the key must see.
            function = (
                _object_identity(value.__func__)
                if value_type is MethodType
                else f"{type(receiver).__qualname__}.{value.__name__}"
            )
            return f"method:{function}:self={_stable_repr(receiver, _memo=memo)}"
    if callable(value):
        return f"callable:{_object_identity(value)}"
    if isinstance(value, Enum):
        return (
            f"{value_type.__module__}.{value_type.__qualname__}"
            f".{value.name}={_stable_repr(value.value, _memo=memo)}"
        )
    if isinstance(value, _VALUE_TYPES):
        return repr(value)
    seen = memo.get(id(value))
    if seen is not None:
        return f"ref:{seen[0]}"
    memo[id(value)] = (len(memo), value)
    if value_type is bytearray:
        return repr(value)
    if isinstance(value, dict):
        # dict.items, not an override: a subclass cannot hide stored entries.
        pairs = [
            (_stable_repr(key, _memo=memo), _stable_repr(item, _memo=memo))
            for key, item in _stored_items(value)
        ]
        rendered = f"{_type_name(value)}({pairs!r})"
    elif isinstance(value, (list, tuple, set, frozenset)):
        # A list of fragments, repr'd, keeps each element's boundaries.
        fragments = [_stable_repr(item, _memo=memo) for item in value]
        rendered = f"{_type_name(value)}({fragments!r})"
    else:
        rendered = None
    if rendered is not None:
        if _exact(value_type, _BUILTIN_CONTAINER_IDS):
            return rendered
        return f"{rendered}:state={_object_state_repr(value, memo)}"
    state = _object_state_repr(value, memo)
    if state is not None:
        try:
            scrubbed = _MEMORY_ADDRESS_RE.sub(" at 0x<addr>", repr(value))
        except Exception:  # noqa: BLE001 - a broken __repr__ must not break caching
            scrubbed = "<unrepresentable>"
        return f"{value_type.__module__}.{value_type.__qualname__}:{scrubbed}:{state}"
    return f"object:{value_type.__module__}.{value_type.__qualname__}:{_object_identity(value)}"


def _stored_items(value: dict[Any, Any]) -> Any:
    """Every stored entry, in the order the program iterates them.

    Read through the base type's own ``items`` so a subclass override cannot hide an entry;
    an ``OrderedDict`` keeps its own order (``move_to_end``), which plain storage does not.
    """
    if isinstance(value, OrderedDict):
        return OrderedDict.items(value)
    return dict.items(value)


def _object_state_repr(value: Any, memo: _Memo) -> str | None:
    """Fingerprint an object's instance state, or None if it has none.

    The instance ``__dict__`` renders as the dict it is (numbered, in insertion order) and the
    slots as separate name/value pairs, so the two can never be confused with each other.
    """
    parts: list[str] = []
    try:
        state = vars(value)
    except TypeError:
        state = None
    if isinstance(state, dict):
        if state:
            parts.append(f"dict={_stable_repr(state, _memo=memo)}")
        else:
            # Nothing to fingerprint, but `vars(x) is y` must still see it.
            memo.setdefault(id(state), (len(memo), state))
    # Read actual slot descriptors, including inherited/private/shadowed slots,
    # instead of inferring storage from mutable __slots__ metadata.
    slots: list[tuple[str, str]] = []
    for owner in type(value).__mro__:
        for name, descriptor in vars(owner).items():
            if not isinstance(descriptor, MemberDescriptorType):
                continue
            try:
                item = descriptor.__get__(value)
            except AttributeError:
                continue
            slots.append((f"{owner.__qualname__}.{name}", _stable_repr(item, _memo=memo)))
    if slots:
        parts.append(f"slots={slots!r}")
    if not parts:
        return None
    rendered = "; ".join(parts)
    if len(rendered) > _MAX_STATE_REPR_CHARS:
        return "sha256:" + hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    return rendered


def _type_name(value: Any) -> str:
    """Exact builtin name, or the qualified name for a container subclass."""
    value_type = type(value)
    if _exact(value_type, _BUILTIN_CONTAINER_IDS):
        return value_type.__name__
    return f"{value_type.__module__}.{value_type.__qualname__}"


def _isolate_cached(value: Any) -> Any:
    """Deep-copy a cached value so callers can't mutate the shared entry.

    Falls back to the value itself when it isn't deep-copyable (e.g. it wraps a file handle, lock,
    or DB connection) — that restores stable's by-reference behavior for those exotic results
    instead of turning a previously-working ``cache=True`` call into a crash. JSON / pydantic /
    dict / list results copy cleanly and stay fully isolated.
    """
    try:
        return copy.deepcopy(value)
    except Exception:  # noqa: BLE001 - non-copyable result: degrade to by-reference, don't crash
        return value


def _profile_identity(profile: AgentProfile) -> tuple[Any, ...]:
    """Everything about a resolved profile that changes the model's answer."""
    return (
        profile.model,
        profile.fallback_models,
        profile.adapter_kind,
        profile.adapter_shortname,
        profile.mode,
        profile.retries,
        _stable_repr(profile.agent_command),
        profile.a2a_connection.identity() if profile.a2a_connection is not None else None,
        profile.effort,
        profile.system,
        profile.capability_instructions,
        tuple(
            (
                cap.identity,
                cap.deferred,
                cap.instructions_enabled,
                cap.instructions_restored,
                _profile_identity(cap.profile),
            )
            for cap in profile.capabilities
        ),
        tuple((key, _stable_repr(value)) for key, value in sorted(profile.settings.items())),
        tuple(profile.tools),
        tuple(
            (name, _object_identity(spec)) for name, spec in sorted(profile.tool_bindings.items())
        ),
        tuple(_stable_repr(server) for server in profile.mcp_servers),
        tuple(
            _object_identity(value)
            for native in profile.native_capabilities
            for value in native.objects.values()
        ),
        _approval_identity(profile.approval),
        _hooks_identity(profile.hooks),
        _hooks_identity(profile._hook_enforcement),
        _guards_identity(profile.guards),
        _guards_identity(profile._guard_enforcement),
        profile.skills,
        profile.codemode,
        profile.subagents,
        tuple(
            (name, _object_identity(binding))
            for name, binding in sorted(profile.subagent_bindings.items())
        ),
        profile.max_agents,
        profile.workflow_mode,
        profile.workflow_tools,
        profile.history,
        (
            _object_identity(profile.history_processing.processor),
            _object_identity(profile.history_processing.condition),
            profile.history_processing.inherit_processor,
        )
        if profile.history_processing is not None
        else None,
        _stable_repr(profile.compaction),
        profile.requirements,
        _stable_repr(profile.output_type),
        profile.run_budget,
        profile.artifacts.as_cache_key() if profile.artifacts is not None else None,
    )


def _hooks_identity(settings: HookSettings | None) -> tuple[Any, ...] | None:
    if settings is None:
        return None
    return (
        settings.enabled,
        tuple(
            (
                event,
                tuple(
                    (
                        getattr(handler, "__module__", None),
                        getattr(handler, "__qualname__", None),
                        _object_identity(handler),
                    )
                    for handler in (getattr(settings, event) or ())
                ),
            )
            for event in HOOK_EVENT_NAMES
        ),
    )


def _guards_identity(settings: GuardSettings | None) -> tuple[Any, ...] | None:
    if settings is None:
        return None
    return tuple(
        (boundary, tuple(_stable_repr(judge) for judge in settings.judges_for(boundary)))
        for boundary in GUARD_BOUNDARIES
    )


def _approval_identity(approval_policy: ApprovalPolicy | None) -> tuple[Any, ...] | None:
    if approval_policy is None:
        return None
    handler = approval_policy.handler
    if handler is None:
        return approval_policy.mode, None
    return (
        approval_policy.mode,
        getattr(handler, "__module__", None),
        getattr(handler, "__qualname__", None),
        _object_identity(handler),
    )


def _response_cache_key(
    *,
    kind: str,
    inner: Callable[..., Any],
    source_id: str,
    source_hash: str,
    runtime_globals: Mapping[str, Any],
    adapter_identity: tuple[Any, ...],
    adapter_kwargs: Mapping[str, Any],
    profile: AgentProfile,
) -> str:
    """Two calls share an entry only if the program cannot tell them apart.

    ``runtime_globals`` is exactly what the program sees, in its order: tools, the bound
    arguments with their defaults applied, registered types and the environment. One memo
    covers all of them, so sharing between arguments is part of the key.
    """
    memo: _Memo = {}
    payload = (
        kind,
        getattr(inner, "__module__", ""),
        _callable_name(inner),
        source_id,
        source_hash,
        tuple((name, _stable_repr(value, _memo=memo)) for name, value in runtime_globals.items()),
        # The resolved backend + profile decide the answer; omitting them returns a stale
        # cached response across kedi.context(model=...)/configure(...)/different system or tools.
        adapter_identity,
        tuple((key, _stable_repr(value)) for key, value in sorted(adapter_kwargs.items())),
        _profile_identity(profile),
    )
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def _adapter_identity(
    adapter: AdapterLike,
    *,
    kind: AgentAdapterKind,
    shortname: str,
) -> tuple[Any, ...]:
    if isinstance(adapter, LazyAdapter):
        return kind, shortname, "registry"
    adapter_type = builtins.type(adapter)
    return (
        kind,
        shortname,
        adapter_type.__module__,
        adapter_type.__qualname__,
        _object_identity(adapter),
    )


def _claim_response_cache_key(
    cache_key: str,
) -> tuple[Any, _ResponseFlight | None, bool]:
    """Return a cache hit or atomically claim the one producer slot for ``cache_key``."""

    with _RESPONSE_CACHE_LOCK:
        cached = _RESPONSE_CACHE.get(cache_key, _CACHE_MISS)
        if cached is not _CACHE_MISS:
            return cached, None, False
        generation = _RESPONSE_CACHE_GENERATION
        flight = _RESPONSE_IN_FLIGHT.get(cache_key)
        if flight is not None and flight.generation == generation:
            if flight.owner_thread_id == get_ident():
                raise RuntimeError(f"Recursive Kedi response cache request for key {cache_key!r}")
            return _CACHE_MISS, flight, False
        flight = _ResponseFlight(
            future=Future(),
            owner_thread_id=get_ident(),
            generation=generation,
        )
        _RESPONSE_IN_FLIGHT[cache_key] = flight
        return _CACHE_MISS, flight, True


def _finish_response_flight(
    cache_key: str,
    flight: _ResponseFlight,
    *,
    result: Any = _CACHE_MISS,
    error: BaseException | None = None,
) -> None:
    if error is None:
        stored_result = _isolate_cached(result)
    else:
        stored_result = _CACHE_MISS
    evicted: list[Any] = []
    with _RESPONSE_CACHE_LOCK:
        if error is None and flight.generation == _RESPONSE_CACHE_GENERATION:
            _RESPONSE_CACHE[cache_key] = stored_result
            while len(_RESPONSE_CACHE) > _MAX_RESPONSE_CACHE_ENTRIES:
                evicted.append(_RESPONSE_CACHE.pop(next(iter(_RESPONSE_CACHE))))
        if _RESPONSE_IN_FLIGHT.get(cache_key) is flight:
            _RESPONSE_IN_FLIGHT.pop(cache_key)
    del evicted
    if error is None:
        flight.future.set_result(stored_result)
    else:
        flight.future.set_exception(error)


def _wait_response_flight(flight: _ResponseFlight) -> Any:
    from kedi.agent_adapter.execution import run_sync

    async def wait() -> Any:
        # A cancelled consumer must not cancel the shared producer's result.
        return await asyncio.shield(asyncio.wrap_future(flight.future))

    return run_sync(wait())
