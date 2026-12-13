from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import pytest

from kedi.agent_adapter import AgentAdapter
from kedi.candidates import current_span_trace
from kedi.resolved_types import ResolvedKediType
from kedi.utils import AttrDict

# =========
# Utilities
# =========

_RANGE_RE = re.compile(r"RANGE\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")

REFLECTION_STEP = 100.0


def parse_first_range(
    text: str, default: Tuple[float, float] = (-100.0, -50.0)
) -> Tuple[float, float]:
    """Parse the first RANGE[min,max] token from text. Returns default if absent or invalid."""
    if not isinstance(text, str):
        return default
    m = _RANGE_RE.search(text)
    if not m:
        return default
    try:
        lo, hi = float(m.group(1)), float(m.group(2))
    except Exception:
        return default
    if not (lo < hi):
        return default
    return (lo, hi)


def deterministic_uniform_0_1(key: str) -> float:
    """Deterministic pseudo-random in [0,1) derived from a stable key."""
    h = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "big")
    return (val % 10_000_000) / 10_000_000.0


def sample_from_range(template: str, *, prefer_midpoint: bool = True) -> Tuple[int, float]:
    """Produce an (int_value, float_value) determined by RANGE[...] in template."""
    lo, hi = parse_first_range(template)
    if prefer_midpoint:
        mid = (lo + hi) / 2.0
        return (int(round(mid)), float(mid))
    frac = deterministic_uniform_0_1(template)
    value = lo + (hi - lo) * frac
    return (int(round(value)), float(value))


def dist_to_target(lo: float, hi: float, target_lo: float = 40.0, target_hi: float = 60.0) -> float:
    """Distance from interval [lo,hi] to target [target_lo,target_hi]."""
    if hi < target_lo:
        return target_lo - hi
    if lo > target_hi:
        return lo - target_hi
    return 0.0


# =========
# Recorder
# =========


@dataclass
class TemplateCall:
    prompt: str
    schema: dict[str, Any]


class Recorder:
    calls: list[TemplateCall] = []
    reflections: list[str] = []

    @classmethod
    def reset(cls):
        cls.calls.clear()
        cls.reflections.clear()

    @classmethod
    def predict_ranges(cls):
        return [parse_first_range(call.prompt) for call in cls.calls]


class RangeAwareAdapter(AgentAdapter[AttrDict[str, Any]]):
    """Adapter that generates outputs guided by RANGE[min,max] tokens present in the prompt."""

    def __init__(self, *, prefer_midpoint: bool = True):
        self.prefer_midpoint = prefer_midpoint

    async def produce(
        self,
        *,
        template: str,
        output_schema: dict[str, ResolvedKediType],
        **_: Any,
    ) -> AttrDict[str, Any]:
        return self.produce_sync(template=template, output_schema=output_schema)

    def produce_sync(
        self,
        *,
        template: str,
        output_schema: dict[str, ResolvedKediType] | None = None,
        **_: Any,
    ) -> AttrDict[str, Any]:
        ival, fval = sample_from_range(template, prefer_midpoint=self.prefer_midpoint)
        if current_span_trace():
            Recorder.calls.append(TemplateCall(template, output_schema or {}))

        data: Dict[str, Any] = {}
        if output_schema:
            for key, typ in output_schema.items():
                if typ is int:
                    data[key] = ival
                elif typ is float:
                    data[key] = fval
                elif hasattr(typ, "__origin__"):
                    origin = getattr(typ, "__origin__", None)
                    if origin in (list, List):
                        data[key] = [f"{key}_item1", f"{key}_item2"]
                    else:
                        data[key] = str(fval)
                else:
                    data[key] = str(fval)

        return AttrDict(data)

    async def invoke(self, *, prompt: str, **_: Any) -> str:
        return self.invoke_sync(prompt=prompt)

    def invoke_sync(self, *, prompt: str, **_: Any) -> str:
        return f"response:{prompt}"


# ======================
# Mocked LM Layer
# ======================

_REFLECTION_FAIL_NEXT = False


def reflection_fail_once() -> None:
    """Configure the mock reflection LM to emit invalid content on its next call."""
    global _REFLECTION_FAIL_NEXT
    _REFLECTION_FAIL_NEXT = True


class FakeReflector:
    def invoke_sync(self, *, prompt):
        Recorder.reflections.append(prompt)
        return self._reflection_response(prompt)

    def _reflection_response(self, prompt: str) -> str:
        """Shift RANGE based on TOO_LOW / TOO_HIGH feedback in the prompt."""
        global _REFLECTION_FAIL_NEXT

        if _REFLECTION_FAIL_NEXT:
            _REFLECTION_FAIL_NEXT = False
            return "RANGE[NaN,NaN]"

        lo, hi = parse_first_range(prompt, default=(-100.0, -50.0))
        txt = prompt or ""
        step = REFLECTION_STEP

        has_too_low = "TOO_LOW" in txt and "TOO_HIGH" not in txt
        has_too_high = "TOO_HIGH" in txt and "TOO_LOW" not in txt

        if has_too_low:
            lo += step
            hi += step
        elif has_too_high:
            lo -= step
            hi -= step

        return f"Generate numeric outputs using RANGE[{lo:.3f},{hi:.3f}]."


def install_reflector(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "kedi.optimization.reflection.build_adapter", lambda *args, **kwargs: FakeReflector()
    )
