"""The response cache contract: two calls share an entry only if the program cannot tell them
apart (K05, K06, K08, K09)."""

from __future__ import annotations

from typing import Any

import pytest

import kedi
from kedi.agent_profile import AgentProfile
from kedi.agent_profile.guards import GuardSettings
from kedi.api import cache


@pytest.fixture(autouse=True)
def _fresh_cache() -> Any:
    kedi.clear_cache()
    yield
    kedi.clear_cache()


def _ticker() -> tuple[list[int], Any]:
    """A counter the body calls: a cached call does not tick."""
    ticks: list[int] = []

    def tick() -> int:
        ticks.append(len(ticks))
        return len(ticks)

    return ticks, tick


# --- Must miss: the program can tell these calls apart --------------------------------------


def test_factories_with_different_defaults_do_not_share_an_entry() -> None:  # K05
    def make(value: str) -> Any:
        @kedi.query(cache=True)
        def get(x: str = value) -> str:
            """kedi
            = `x`
            """

        return get

    first, second = make("Ada"), make("Ece")
    assert (first(), second()) == ("Ada", "Ece")


def test_dict_and_keyword_order_reach_the_key() -> None:  # K06
    @kedi.query(cache=True)
    def keys(d: dict[str, int]) -> list[str]:
        """kedi
        = `list(d)`
        """

    @kedi.query(cache=True)
    def kwarg_keys(**kw: int) -> list[str]:
        """kedi
        = `list(kw)`
        """

    assert keys({"a": 1, "b": 2}) == ["a", "b"]
    assert keys({"b": 2, "a": 1}) == ["b", "a"]
    assert kwarg_keys(a=1, b=2) == ["a", "b"]
    assert kwarg_keys(b=2, a=1) == ["b", "a"]


def test_environment_order_reaches_the_key() -> None:  # K06
    @kedi.query(cache=True)
    def names() -> list[str]:
        """kedi
        = `[key for key in globals() if key in ('north', 'south')]`
        """

    with kedi.context(env={"north": 1, "south": 2}):
        assert names() == ["north", "south"]
    with kedi.context(env={"south": 2, "north": 1}):
        assert names() == ["south", "north"]


def test_sharing_between_arguments_reaches_the_key() -> None:
    @kedi.query(cache=True)
    def same(a: list[Any], b: list[Any]) -> bool:
        """kedi
        = `a is b`
        """

    @kedi.query(cache=True)
    def nested(a: list[Any], b: list[Any]) -> bool:
        """kedi
        = `a is b[0]`
        """

    shared: list[Any] = []
    assert same(shared, shared) is True
    assert same([], []) is False
    assert nested(shared, [shared]) is True
    assert nested([], [[]]) is False


def test_a_shared_default_and_separate_explicit_lists_do_not_share_an_entry() -> None:  # K05
    shared: list[Any] = []

    @kedi.query(cache=True)
    def same(a: list[Any] = shared, b: list[Any] = shared) -> bool:
        """kedi
        = `a is b`
        """

    assert same() is True
    assert same([], []) is False


def test_a_redefined_type_changes_the_key() -> None:  # K08
    def register() -> type:
        @kedi.type
        class Shape:
            size: int

        return Shape

    @kedi.query(cache=True)
    def draw() -> Any:
        """kedi
        = `Shape(1)`
        """

    first = register()
    assert isinstance(draw(), first)
    second = register()
    assert isinstance(draw(), second)


def test_fallback_models_and_guards_reach_the_key() -> None:  # K09
    def judge_a(subject: Any) -> bool:
        return True

    def judge_b(subject: Any) -> bool:
        return True

    identity = cache._profile_identity
    assert identity(AgentProfile(fallback_models=("a",))) != identity(
        AgentProfile(fallback_models=("b",))
    )
    assert identity(AgentProfile(guards=GuardSettings(output=(judge_a,)))) != identity(
        AgentProfile(guards=GuardSettings(output=(judge_b,)))
    )


# --- Must hit: the program cannot tell these calls apart ------------------------------------


def test_a_default_and_the_same_value_passed_share_an_entry() -> None:
    ticks, tick = _ticker()

    @kedi.query(cache=True, env={"tick": tick})
    def get(x: str = "Ada") -> tuple[int, str]:
        """kedi
        = `(tick(), x)`
        """

    assert get() == get(x="Ada") == get("Ada") == (1, "Ada")
    assert len(ticks) == 1


def test_the_same_sharing_with_other_objects_shares_an_entry() -> None:
    ticks, tick = _ticker()

    @kedi.query(cache=True, env={"tick": tick})
    def same(a: list[Any], b: list[Any]) -> tuple[int, bool]:
        """kedi
        = `(tick(), a is b)`
        """

    first: list[Any] = []
    second: list[Any] = []
    assert same(first, first) == same(second, second) == (1, True)
    assert len(ticks) == 1


def test_cyclic_arguments_of_one_shape_share_an_entry() -> None:
    ticks, tick = _ticker()

    @kedi.query(cache=True, env={"tick": tick})
    def loop(a: list[Any]) -> int:
        """kedi
        = `tick()`
        """

    first: list[Any] = []
    first.append(first)
    second: list[Any] = []
    second.append(second)
    assert loop(first) == loop(second) == 1


def test_many_registered_types_keep_one_key(monkeypatch: pytest.MonkeyPatch) -> None:  # K08
    from kedi.api import registration

    monkeypatch.setattr(registration, "_TYPE_REGISTRY", {})
    for index in range(cache._MAX_RESPONSE_CACHE_ENTRIES + 1):
        kedi.type(type(f"Shape{index}", (), {"__module__": __name__}))

    @kedi.query(cache=True)
    def query() -> str:
        """kedi
        = `Shape0.__name__`
        """

    assert query() == query() == "Shape0"
    assert kedi.cache_info().response_entries == 1


def test_execution_limits_stay_out_of_the_key() -> None:  # K09
    ticks, tick = _ticker()

    @kedi.query(cache=True, env={"tick": tick})
    def count() -> int:
        """kedi
        = `tick()`
        """

    with kedi.context(loop_iteration_limit=10):
        assert count() == 1
    with kedi.context(loop_iteration_limit=1):
        assert count() == 1
    assert len(ticks) == 1


# --- Review findings on the key's traversal -------------------------------------------------


def test_a_tuple_cycle_closes_at_the_right_object() -> None:
    @kedi.query(cache=True)
    def closes(a: Any) -> bool:
        """kedi
        = `a[0][0] is a`
        """

    first: tuple[list[Any]] = ([],)
    first[0].append(first)
    second: tuple[list[Any]] = ([],)
    second[0].append((second[0],))
    assert closes(first) is True
    assert closes(second) is False


def test_set_members_keep_their_identity_and_order() -> None:
    @kedi.query(cache=True)
    def member(a: set[Any], b: Any) -> bool:
        """kedi
        = `b in a`
        """

    @kedi.query(cache=True)
    def order(a: set[int]) -> list[int]:
        """kedi
        = `list(a)`
        """

    class Node:
        def __init__(self) -> None:
            self.value = self

        def __hash__(self) -> int:
            return 1

    x, y = Node(), Node()
    assert member({x}, x) is True
    assert member({x}, y) is False
    first, second = set([1, 9]), set([9, 1])
    assert order(first) == list(first)
    assert order(second) == list(second)


def test_a_shared_buffer_default_and_separate_buffers_differ() -> None:
    buffer = bytearray()

    @kedi.query(cache=True)
    def same(a: bytearray = buffer, b: bytearray = buffer) -> bool:
        """kedi
        = `a is b`
        """

    assert same() is True
    assert same(bytearray(), bytearray()) is False


def test_an_instance_dict_keeps_its_order_and_identity() -> None:
    @kedi.query(cache=True)
    def names(a: Any) -> list[str]:
        """kedi
        = `list(vars(a))`
        """

    class Record:
        pass

    first, second = Record(), Record()
    first.a, first.b = 1, 2
    second.b, second.a = 2, 1
    assert names(first) == ["a", "b"]
    assert names(second) == ["b", "a"]


def test_a_type_with_a_lying_equality_is_still_traversed() -> None:
    class Meta(type):
        def __eq__(cls, other: object) -> bool:
            return other is tuple or super().__eq__(other)

        __hash__ = type.__hash__

    class Cell(metaclass=Meta):
        pass

    cell = Cell()
    cell.owner = cell  # type: ignore[attr-defined]
    assert cache._stable_repr(cell).endswith("dict=dict([(\"'owner'\", 'ref:0')])")


def test_rendering_many_sets_is_linear() -> None:
    import gc
    import time

    def render(n: int) -> float:
        # The best of five with the collector off: on CI a single run in the large coverage
        # process stalled for about a second (twice), while a quadratic rendering is slow in
        # every run.
        value = [{index} for index in range(n)]
        best = float("inf")
        gc.disable()
        try:
            for _ in range(5):
                start = time.perf_counter()
                cache._stable_repr(value)
                best = min(best, time.perf_counter() - start)
        finally:
            gc.enable()
        return best

    # Four times the sets take about four times as long; quadratic rendering takes sixteen.
    assert render(8000) < 8 * render(2000)


def test_a_bound_method_keys_with_its_receiver() -> None:
    @kedi.query(cache=True)
    def owner(a: list[Any], method: Any) -> bool:
        """kedi
        = `method.__self__ is a`
        """

    x: list[Any] = []
    x.append(x)
    y: list[Any] = []
    y.append(y)
    method = x.append
    assert owner(x, method) is True
    assert owner(y, method) is False


def test_an_empty_instance_dict_takes_part_in_sharing() -> None:
    class Record:
        __slots__ = ("label", "__dict__")

    record = Record()
    record.label = "kept"

    @kedi.query(cache=True)
    def same_dict(a: Any, fields: dict[str, Any] = vars(record)) -> bool:
        """kedi
        = `vars(a) is fields`
        """

    assert same_dict(record) is True
    assert same_dict(record, {}) is False


def test_a_dict_subclass_cannot_hide_stored_fields() -> None:
    class PublicFields(dict):
        def items(self) -> Any:
            return [(key, value) for key, value in super().items() if not key.startswith("_")]

    class Record:
        pass

    @kedi.query(cache=True)
    def number(a: Any) -> int:
        """kedi
        = `a._number`
        """

    first, second = Record(), Record()
    first.__dict__ = PublicFields(public=True, _number=1)
    second.__dict__ = PublicFields(public=True, _number=2)
    assert number(first) == 1
    assert number(second) == 2


def test_variadic_arguments_keep_their_count() -> None:
    from datetime import date

    class DisplayDate(date):
        def __repr__(self) -> str:
            return self.strftime("%Y, %m, %d")

    @kedi.query(cache=True)
    def arity(*values: Any) -> int:
        """kedi
        = `len(values)`
        """

    assert arity(DisplayDate(2026, 12, 13)) == 1
    assert arity(2026, 12, 13) == 3


def test_an_ordered_dict_keeps_its_own_order() -> None:
    from collections import OrderedDict

    @kedi.query(cache=True)
    def keys(d: dict[str, int]) -> list[str]:
        """kedi
        = `list(d)`
        """

    moved = OrderedDict(a=1, b=2)
    moved.move_to_end("a")
    assert keys(OrderedDict(a=1, b=2)) == ["a", "b"]
    assert keys(moved) == ["b", "a"]


def test_building_a_key_does_not_read_attributes_through_getattr() -> None:
    class Connecting:
        def __getattr__(self, name: str) -> Any:
            raise RuntimeError(f"connecting for {name}")

    @kedi.query(cache=True)
    def take(x: Any) -> int:
        """kedi
        = `1`
        """

    assert take(Connecting()) == 1


def test_a_module_function_keys_as_a_callable_not_a_method() -> None:
    assert cache._stable_repr(len).startswith("callable:")
    assert cache._stable_repr([].append).startswith("method:list.append:self=")
