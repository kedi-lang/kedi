"""Adapter selection and capability checks: an instance must serve a request (K14), a declared
capability needs its protocol on the concrete adapter (K16, K17), and a
JSON-RPC bridge without a command says so (K18)."""

from __future__ import annotations

from typing import Any

import pytest

import kedi
from kedi.agent_adapter import AgentAdapter
from kedi.agent_adapter.adapters.lazy import LazyAdapter, concrete_adapter
from kedi.agent_adapter.meta import AdapterCapabilities, implements_method
from kedi.agent_adapter.registry import build_adapter
from kedi.agent_adapter.requirements import (
    MissingAdapterCapabilityError,
    validate_adapter_requirements,
)
from tests.test_python_api import ApiAdapter


class _Named:
    kind = "agent-framework"
    shortname = "named"


# --- K14: an instance must serve at least one kind of request -------------------------------


def test_an_instance_with_only_metadata_is_refused_at_selection() -> None:
    with pytest.raises(TypeError, match="must implement one of invoke_sync"):
        kedi.configure(agent=_Named())


def test_an_instance_whose_request_members_are_not_callable_is_refused() -> None:
    class Broken(_Named):
        invoke_sync = 42
        produce_sync = "no"

    with pytest.raises(TypeError, match="must implement one of"):
        kedi.configure(agent=Broken())


def test_a_placeholder_for_an_unused_request_is_allowed() -> None:
    class RawOnly(_Named):
        produce_sync = NotImplemented

        def invoke_sync(self, **kwargs: Any) -> str:
            return "ok"

    kedi.configure(agent=RawOnly())


def test_a_direct_only_framework_can_be_selected_for_direct_mode() -> None:
    class DirectOnly(_Named):
        capabilities = AdapterCapabilities()

        def direct_sync(self, **kwargs: Any) -> Any:
            return "ok"

    kedi.configure(adapter=DirectOnly())
    with pytest.raises(TypeError, match="must implement one of"):
        kedi.configure(agent=DirectOnly())


def test_descriptors_are_judged_when_a_request_uses_them() -> None:
    import functools
    from dataclasses import dataclass, field

    @dataclass(slots=True)
    class Slotted:
        invoke_sync: Any = field(default=functools.partial(lambda **kwargs: "ok"))
        kind: str = "agent-framework"
        shortname: str = "slotted"

    class Partial(_Named):
        invoke_sync = functools.partialmethod(lambda self, **kwargs: "ok")

    class Cached(_Named):
        @functools.cached_property
        def invoke_sync(self) -> Any:
            return lambda **kwargs: "ok"

    for adapter in (Slotted(), Partial(), Cached()):
        kedi.configure(agent=adapter)


def test_a_user_protocol_default_counts_as_an_implementation() -> None:
    from typing import Protocol

    class Answers(Protocol):
        def invoke_sync(self, **kwargs: Any) -> str:
            return "ok"

    class Adapter(_Named, Answers):
        pass

    assert implements_method(Adapter(), "invoke_sync")
    kedi.configure(agent=Adapter())


def test_inherited_protocol_stubs_do_not_count() -> None:
    class Stubs(_Named, AgentAdapter[Any]):  # inherits the protocol's methods, implements none
        pass

    assert not implements_method(Stubs(), "invoke_sync")
    with pytest.raises(TypeError, match="must implement one of"):
        kedi.configure(agent=Stubs())


@pytest.mark.parametrize("method", ["invoke_sync", "produce_sync"])
def test_one_kind_of_request_is_enough(method: str) -> None:
    adapter = type("One", (_Named,), {method: lambda self, **kwargs: "ok"})()
    kedi.configure(agent=adapter)


def test_a_raising_property_for_an_unused_request_does_not_refuse_a_working_adapter() -> None:
    class RawOnly(_Named):
        def invoke_sync(self, **kwargs: Any) -> str:
            return "ok"

        @property
        def produce_sync(self) -> Any:
            raise NotImplementedError("templates are not supported")

    kedi.configure(agent=RawOnly())


def test_a_forwarding_proxy_is_accepted() -> None:
    class Proxy:
        kind = "agent-framework"
        shortname = "proxy"

        def __init__(self, target: Any) -> None:
            self._target = target

        def __getattr__(self, name: str) -> Any:
            forwarded.append(name)
            return getattr(self._target, name)

    forwarded: list[str] = []
    kedi.configure(agent=Proxy(ApiAdapter()))
    assert forwarded == []  # selection does not probe the target


# --- K16, K17: a declared capability needs its protocol on the concrete adapter -------------


class _DeclaresSubagents(_Named):
    capabilities = AdapterCapabilities(supports_subagents=True)

    def invoke_sync(self, **kwargs: Any) -> str:
        return "ok"


def test_a_declared_capability_without_its_methods_is_missing() -> None:
    with pytest.raises(MissingAdapterCapabilityError, match="subagents"):
        validate_adapter_requirements(adapter=_DeclaresSubagents(), requirements=("subagents",))


def test_a_lazy_wrapper_is_checked_on_the_adapter_it_resolves_to_not_built_for_it() -> None:
    built: list[object] = []

    def build() -> _DeclaresSubagents:
        built.append(object())
        return _DeclaresSubagents()

    lazy = LazyAdapter(
        build, shortname="named", capabilities=AdapterCapabilities(supports_subagents=True)
    )
    validate_adapter_requirements(adapter=lazy, requirements=("subagents",))
    assert built == []  # standalone validation does not build (or launch) the adapter
    with pytest.raises(MissingAdapterCapabilityError, match="subagents"):
        validate_adapter_requirements(adapter=concrete_adapter(lazy), requirements=("subagents",))


def test_a_real_adapter_satisfies_its_declared_protocols() -> None:
    validate_adapter_requirements(
        adapter=ApiAdapter(), requirements=("profile_override", "tool_registration")
    )


def test_nested_lazy_wrappers_resolve_and_a_cycle_is_refused() -> None:
    real = ApiAdapter()
    assert concrete_adapter(LazyAdapter(lambda: LazyAdapter(lambda: real))) is real

    holder: list[LazyAdapter] = []
    looping = LazyAdapter(lambda: holder[0], shortname="loop")
    holder.append(looping)
    with pytest.raises(RuntimeError, match="resolves to itself"):
        concrete_adapter(looping)


# --- K18: a JSON-RPC bridge without a command says what is missing --------------------------


def test_an_rpc_bridge_without_a_command_says_what_is_missing() -> None:
    with pytest.raises(ValueError, match="needs a command"):
        build_adapter("rpc", None)


def test_python_refuses_rpc_selection_with_the_kedi_source_alternative() -> None:
    for select in (
        lambda: kedi.configure(agent="rpc"),
        lambda: kedi.configure(adapter="rpc"),
        lambda: kedi.context(agent="rpc").__enter__(),
    ):
        with pytest.raises(ValueError, match="> agent: rpc:"):
            select()
    with pytest.raises(ValueError, match=r"JsonRpcAdapter\(command\) instance"):

        @kedi.query(agent="rpc")
        def ask() -> str:
            """kedi
            [x] << Hi
            = <x>
            """


def test_unknown_names_do_not_suggest_rpc() -> None:
    with pytest.raises(ValueError, match="expected one of") as raised:
        kedi.configure(agent="nope")
    assert "rpc" not in str(raised.value)


def test_an_instance_attribute_counts_as_a_request_method() -> None:
    class Assigned(_Named):
        def __init__(self) -> None:
            self.invoke_sync = lambda **kwargs: "ok"

    assert implements_method(Assigned(), "invoke_sync")
    kedi.configure(agent=Assigned())


def test_a_getattribute_proxy_is_accepted_without_probing() -> None:
    forwarded: list[str] = []

    class Proxy:
        def __init__(self, target: Any) -> None:
            object.__setattr__(self, "_target", target)

        def __getattribute__(self, name: str) -> Any:
            if name in ("kind", "shortname", "__class__", "__dict__", "_target"):
                return {"kind": "agent-framework", "shortname": "proxy"}.get(
                    name
                ) or object.__getattribute__(self, name)
            forwarded.append(name)
            return getattr(object.__getattribute__(self, "_target"), name)

    kedi.configure(agent=Proxy(ApiAdapter()))
    assert forwarded == []


def test_a_none_request_member_is_not_a_method() -> None:
    class Disabled(_Named):
        invoke_sync = None

    with pytest.raises(TypeError, match="must implement one of"):
        kedi.configure(agent=Disabled())


def test_subclassing_a_protocol_provides_its_defaults_for_requirements() -> None:
    from kedi.agent_adapter.meta import SupportsProfileOverride

    class Inherits(_Named, SupportsProfileOverride):
        capabilities = AdapterCapabilities(supports_profile_override=True)

        def invoke_sync(self, **kwargs: Any) -> str:
            return "ok"

        def profile_override(self, profile: Any) -> Any:
            raise NotImplementedError

    # default_model comes from the protocol (None: no default model), a valid answer.
    validate_adapter_requirements(adapter=Inherits(), requirements=("profile_override",))


def test_a_getattribute_proxy_with_placeholders_is_not_judged_by_them() -> None:
    class Overridable:
        kind = "agent-framework"
        shortname = "overridable"
        invoke_sync: Any = None  # None: use the wrapped client's method

        def __init__(self, target: Any) -> None:
            object.__setattr__(self, "_target", target)

        def __getattribute__(self, name: str) -> Any:
            value = object.__getattribute__(self, name)
            if value is None:
                return getattr(object.__getattribute__(self, "_target"), name)
            return value

    kedi.configure(agent=Overridable(ApiAdapter()))


# --- A bridge instance passed from Python serves a program that gives no command --------------


def test_a_bridge_instance_serves_queries_and_a_program_command_still_launches_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from kedi.agent_adapter import JsonRpcAdapter
    from kedi.core.runtime import KediRuntime

    launched: list[object] = []
    original = KediRuntime._connection_adapter

    def recording(self: KediRuntime, shortname: str, profile: Any) -> Any:
        launched.append(getattr(profile, "agent_command", None))
        return original(self, shortname, profile)

    monkeypatch.setattr(KediRuntime, "_connection_adapter", recording)
    command = [sys.executable, "tests/fixtures/jsonrpc_peer.py", "default"]
    with JsonRpcAdapter(command) as bridge:

        @kedi.query(agent=bridge)
        def ask() -> str:
            """kedi
            [reply] << Hi
            = <reply>
            """

        assert ask() == "echo: Hi"
        assert launched == []  # the instance served it

        @kedi.query(agent=bridge)
        def own(command: list[str]) -> str:
            """kedi
            > agent: rpc:
              command: `command`
            [reply] << Hi
            = <reply>
            """

        assert own(command) == "echo: Hi"
        assert len(launched) == 1  # the program's own command launched its bridge
