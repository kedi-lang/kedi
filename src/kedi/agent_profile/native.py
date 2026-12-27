"""Ready-made framework objects that ``Capability.wrap`` carries (#501)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from kedi.errors import KediExecutionError

if TYPE_CHECKING:
    from .capabilities import CapabilityToolPolicy
    from .profile import AgentProfile

NativeFramework = Literal["pydantic", "langchain"]
NATIVE_CAPABILITY_KEY = "kedi_native_capability"
# Kedi alone decides about approval, so an object that only asks for it has no work left.
_APPROVAL_ONLY = {"HumanInTheLoopMiddleware", "ApprovalReviewer"}


@dataclass(frozen=True, slots=True, eq=False)
class NativeCapability:
    """A Pydantic AI capability and/or a LangChain middleware behind one Kedi name."""

    identity: str
    name: str
    objects: Mapping[NativeFramework, Any]

    def __deepcopy__(self, memo: dict[int, Any]) -> NativeCapability:
        return self

    def same(self, other: NativeCapability) -> bool:
        return self.identity == other.identity and all(
            self.objects.get(framework) is other.objects.get(framework)
            for framework in self.objects.keys() | other.objects.keys()
        )

    def for_framework(self, framework: NativeFramework) -> Any:
        if framework not in self.objects:
            (other,) = self.objects
            raise KediExecutionError(
                f"Capability {self.name!r} wraps no {framework}= object, so it runs only with "
                f"`> agent: {other}`"
            )
        return self.objects[framework]


def native_object(name: str, framework: NativeFramework, value: Any) -> Any:
    """Refuse a class, an object of another framework, and one that only asks for approval."""

    if framework == "pydantic":
        from pydantic_ai.capabilities import AbstractCapability as Expected

        label = "a Pydantic AI capability"
    else:
        from langchain.agents.middleware import AgentMiddleware as Expected

        label = "a LangChain middleware"
    if not isinstance(value, Expected):
        given = (
            f"the class {value.__name__}; pass an instance"
            if isinstance(value, type)
            else type(value).__name__
        )
        raise TypeError(f"capability {name!r}: {framework}= needs {label}, got {given}")
    if any(base.__name__ in _APPROVAL_ONLY for base in type(value).__mro__):
        raise ValueError(
            f"capability {name!r}: {type(value).__name__} only asks for approval, which Kedi does "
            "itself; use `> approval:`"
        )
    return value


def check_native_capabilities(profile: AgentProfile, adapter: Any) -> None:
    """Report before the first request that a wrapped object cannot run here."""

    from .capabilities import deferred_boundaries

    for boundary in deferred_boundaries(profile):
        for native in boundary.capability.profile.native_capabilities:
            raise KediExecutionError(
                f"Capability {native.name!r} wraps a framework object, which "
                f"`> defer: true` of {boundary.capability.name!r} cannot hold back; apply it "
                "outside the deferred capability"
            )
    framework = getattr(adapter, "native_framework", None)
    for native in profile.native_capabilities:
        if framework is None:
            sides = " or ".join(f"`> agent: {side}`" for side in native.objects)
            raise KediExecutionError(
                f"Capability {native.name!r} wraps a framework object, so it runs only with {sides}"
            )
        native.for_framework(framework)


def common_policy(
    profile: AgentProfile, owners: Iterable[str | None], tool_name: str
) -> CapabilityToolPolicy | None:
    """The one rule of all who may have brought a tool; ``None`` stands for the call itself."""

    from .capabilities import capability_native_policy

    policies = [
        None if identity is None else capability_native_policy(profile, identity)
        for identity in owners
    ]
    rules = [
        (profile.approval, ())
        if policy is None
        else (policy.approval or profile.approval, policy.hook_contributions)
        for policy in policies
    ]
    if any(rule != rules[0] for rule in rules[1:]):
        raise KediExecutionError(
            f"Kedi cannot tell which capability brought the tool {tool_name!r}, and the "
            "possible ones have different `> approval:` or `> hooks:`; give them the same"
        )
    return policies[0] if policies else None
