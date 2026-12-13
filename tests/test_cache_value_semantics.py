"""Response cache keys preserve argument types and inherited instance state."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

import pytest

from kedi import query
from kedi.api import cache


def test_bytes_and_bytearray_do_not_share_response_cache_keys():
    assert cache._stable_repr(b"payload") != cache._stable_repr(bytearray(b"payload"))


def test_scalar_subclass_state_contributes_to_response_cache_keys():
    class TaggedNumber(int):
        pass

    first, second = TaggedNumber(3), TaggedNumber(3)
    first.label, second.label = "first", "second"
    assert cache._stable_repr(first) != cache._stable_repr(second)
    assert cache._stable_repr(first) != cache._stable_repr(3)


@pytest.mark.parametrize("container_type", [list, tuple, dict, set, frozenset])
def test_container_subclass_attributes_contribute_to_response_cache_keys(container_type):
    tagged = type("Tagged", (container_type,), {})
    first, second = tagged([("item", 1)]), tagged([("item", 1)])
    first.label, second.label = "first", "second"
    assert cache._stable_repr(first) != cache._stable_repr(second)
    second.label = first.label
    assert cache._stable_repr(first) == cache._stable_repr(second)


@pytest.mark.parametrize("container_type", [list, dict, set, frozenset])
def test_container_subclass_slots_contribute_to_response_cache_keys(container_type):
    tagged = type("Tagged", (container_type,), {"__slots__": ("label",)})
    first, second = tagged([("item", 1)]), tagged([("item", 1)])
    first.label, second.label = "first", "second"
    assert cache._stable_repr(first) != cache._stable_repr(second)
    second.label = first.label
    assert cache._stable_repr(first) == cache._stable_repr(second)


@pytest.mark.parametrize("container_type", [list, tuple, dict, set, frozenset])
def test_container_subclass_payload_is_preserved_with_a_constant_repr(container_type):
    tagged = type("Tagged", (container_type,), {"__repr__": lambda self: "Tagged()"})
    first, second = tagged([("item", 1)]), tagged([("item", 2)])
    first.label = second.label = "same"
    assert repr(first) == repr(second)
    assert cache._stable_repr(first) != cache._stable_repr(second)


def test_container_subclass_recursive_state_has_a_stable_cache_key():
    class RecursiveList(list):
        pass

    first, second, other = RecursiveList(), RecursiveList(), RecursiveList()
    first.owner, second.owner, other.owner = first, second, []
    # The same shape cannot be told apart by the program that receives one: one key.
    assert cache._stable_repr(first) == cache._stable_repr(second)
    assert cache._stable_repr(first) != cache._stable_repr(other)


@pytest.mark.parametrize("container_type", [list, tuple, dict, set, frozenset])
def test_cached_query_reads_current_container_subclass_attributes(container_type):
    tagged = type("Tagged", (container_type,), {})
    first, second = tagged([("item", 1)]), tagged([("item", 1)])
    first.label, second.label = "first", "second"

    @query(cache=True)
    def label(value: Any) -> str:
        """kedi
        = `value.label`
        """

    cache.clear_cache()
    try:
        assert label(first) == "first"
        assert label(second) == "second"
        first.label = "updated"
        assert label(first) == "updated"
        assert label(second) == "second"
    finally:
        cache.clear_cache()


def test_inherited_and_private_slots_contribute_to_response_cache_keys():
    class Parent:
        __slots__ = ("__payload",)

        def __init__(self, payload):
            self.__payload = payload

    class Child(Parent):
        __slots__ = ("label",)

        def __init__(self, payload):
            super().__init__(payload)
            self.label = "same"

        def __repr__(self):
            return "Child()"

    first, second = Child("first"), Child("second")
    assert cache._stable_repr(first) != cache._stable_repr(second)


def test_shadowed_parent_slots_contribute_to_response_cache_keys():
    class Parent:
        __slots__ = ("payload",)

    class Child(Parent):
        __slots__ = ("payload",)

        def __repr__(self):
            return "Child()"

    first, second = Child(), Child()
    first.payload = second.payload = "same"
    Parent.payload.__set__(first, "first")
    Parent.payload.__set__(second, "second")
    assert cache._stable_repr(first) != cache._stable_repr(second)


def test_parse_cache_bounds_and_clear_are_safe_under_concurrent_access(monkeypatch):
    monkeypatch.setattr(cache, "_MAX_PARSE_CACHE_ENTRIES", 2)
    barrier = Barrier(8)

    def work(index):
        barrier.wait(timeout=5)
        for iteration in range(40):
            if index == 0:
                cache.clear_cache()
            else:
                cache._parse_cached(
                    kind="query", source=f"# {index} {iteration}\n", source_path=None
                )
            assert cache.cache_info().parse_entries <= 2

    cache.clear_cache()
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(work, range(8)))
    finally:
        cache.clear_cache()


def test_non_weak_referenceable_cache_identities_are_bounded_and_never_recycled():
    cache.clear_cache()
    first = object()
    token = cache._object_identity(first)
    try:
        for _ in range(cache._MAX_RESPONSE_CACHE_ENTRIES + 100):
            cache._object_identity(object())
        assert len(cache._RETAINED_IDENTITIES) == cache._MAX_RESPONSE_CACHE_ENTRIES
        assert cache._object_identity(first) != token
        assert cache._object_identity(first) == cache._object_identity(first)
    finally:
        cache.clear_cache()


def test_eviction_releases_cached_results_outside_the_response_lock(monkeypatch):
    monkeypatch.setattr(cache, "_MAX_RESPONSE_CACHE_ENTRIES", 1)
    observed = []

    class Result:
        def __del__(self):
            observed.append(cache._RESPONSE_CACHE_LOCK.locked())

    cache.clear_cache()
    try:
        _, flight, _ = cache._claim_response_cache_key("first")
        cache._finish_response_flight("first", flight, result=Result())
        del flight
        _, second, _ = cache._claim_response_cache_key("second")
        cache._finish_response_flight("second", second, result="second")
        assert observed and not any(observed)
    finally:
        cache.clear_cache()


def test_clear_releases_cached_results_and_identities_outside_registry_locks():
    observed = []

    class Result:
        def __del__(self):
            observed.append(cache._RESPONSE_CACHE_LOCK.locked())

    class Identity:
        __slots__ = ()

        def __del__(self):
            observed.append(cache._IDENTITY_LOCK._is_owned())

    cache.clear_cache()
    try:
        _, flight, _ = cache._claim_response_cache_key("result")
        cache._finish_response_flight("result", flight, result=Result())
        del flight
        cache._object_identity(Identity())
        cache.clear_cache()
        assert observed and not any(observed)
    finally:
        cache.clear_cache()
