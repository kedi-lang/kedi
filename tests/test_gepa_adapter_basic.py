">> Unit tests for mock components used in GEPA optimizer testing.\n\n>> Verifies that every piece of the RANGE[lo,hi] mock protocol behaves\ndeterministically and correctly in isolation, before any end-to-end tests.\n"

from __future__ import annotations

import pytest

from tests.gepa_fakes import (
    REFLECTION_STEP,
    FakeReflector,
    RangeAwareAdapter,
    Recorder,
    install_reflector,
    parse_first_range,
    sample_from_range,
)

# ── parse_first_range ────────────────────────────────────────────────


class TestParseFirstRange:
    def test_valid_positive(self):
        assert parse_first_range("prefix RANGE[10,20] suffix") == (10.0, 20.0)

    def test_valid_negative(self):
        assert parse_first_range("RANGE[-100,-50]") == (-100.0, -50.0)

    def test_valid_decimals(self):
        assert parse_first_range("RANGE[1.5,3.7]") == (1.5, 3.7)

    def test_returns_first_when_multiple(self):
        assert parse_first_range("RANGE[10,20] and RANGE[100,200]") == (10.0, 20.0)

    def test_missing_returns_default(self):
        assert parse_first_range("no range here") == (-100.0, -50.0)

    def test_custom_default(self):
        assert parse_first_range("nothing", default=(0.0, 1.0)) == (0.0, 1.0)

    def test_inverted_range_returns_default(self):
        assert parse_first_range("RANGE[20,10]") == (-100.0, -50.0)

    def test_equal_bounds_returns_default(self):
        assert parse_first_range("RANGE[5,5]") == (-100.0, -50.0)

    def test_non_string_returns_default(self):
        assert parse_first_range(42) == (-100.0, -50.0)

    def test_nan_returns_default(self):
        assert parse_first_range("RANGE[NaN,NaN]") == (-100.0, -50.0)

    def test_whitespace_tolerant(self):
        assert parse_first_range("RANGE[ 10 , 20 ]") == (10.0, 20.0)


# ── sample_from_range ────────────────────────────────────────────────


class TestSampleFromRange:
    def test_midpoint_positive_range(self):
        ival, fval = sample_from_range("RANGE[10,20]", prefer_midpoint=True)
        assert ival == 15
        assert fval == 15.0

    def test_midpoint_negative_range(self):
        ival, fval = sample_from_range("RANGE[-100,-50]", prefer_midpoint=True)
        assert ival == -75
        assert fval == -75.0

    def test_seeded_is_deterministic(self):
        a = sample_from_range("RANGE[0,100]", prefer_midpoint=False)
        b = sample_from_range("RANGE[0,100]", prefer_midpoint=False)
        assert a == b

    def test_seeded_within_bounds(self):
        for text in ["RANGE[0,100]", "RANGE[-50,50]", "RANGE[1000,2000]"]:
            lo, hi = parse_first_range(text)
            ival, fval = sample_from_range(text, prefer_midpoint=False)
            assert lo <= fval <= hi
            assert lo <= ival <= hi

    def test_missing_range_uses_default(self):
        ival, fval = sample_from_range("no range", prefer_midpoint=True)
        assert ival == -75
        assert fval == -75.0


# ── FakeReflector optimizer response ────────────────────────────────────────


class TestReflection:
    def _call(self, prompt):
        Recorder.reset()
        return FakeReflector().invoke_sync(prompt=prompt)

    def test_shifts_up_on_too_low(self):
        response = self._call("current RANGE[-100.000,-50.000] feedback: TOO_LOW")
        lo, hi = parse_first_range(response)
        assert lo == pytest.approx(-100.0 + REFLECTION_STEP)
        assert hi == pytest.approx(-50.0 + REFLECTION_STEP)

    def test_shifts_down_on_too_high(self):
        response = self._call("current RANGE[100.000,150.000] feedback: TOO_HIGH")
        lo, hi = parse_first_range(response)
        assert lo == pytest.approx(100.0 - REFLECTION_STEP)
        assert hi == pytest.approx(150.0 - REFLECTION_STEP)

    def test_no_shift_on_ok(self):
        response = self._call("current RANGE[40.000,60.000] feedback: OK")
        lo, hi = parse_first_range(response)
        assert lo == pytest.approx(40.0)
        assert hi == pytest.approx(60.0)

    def test_no_shift_on_mixed_signals(self):
        response = self._call("RANGE[10.000,20.000] TOO_LOW and TOO_HIGH")
        lo, hi = parse_first_range(response)
        assert lo == pytest.approx(10.0)
        assert hi == pytest.approx(20.0)

    def test_no_shift_when_no_feedback(self):
        response = self._call("RANGE[10.000,20.000] no specific feedback")
        lo, hi = parse_first_range(response)
        assert lo == pytest.approx(10.0)
        assert hi == pytest.approx(20.0)

    def test_default_range_when_no_range_in_prompt(self):
        response = self._call("no range here TOO_LOW")
        lo, hi = parse_first_range(response)
        assert lo == pytest.approx(-100.0 + REFLECTION_STEP)
        assert hi == pytest.approx(-50.0 + REFLECTION_STEP)

    def test_records_to_recorder(self):
        Recorder.reset()
        self._call("RANGE[10,20] TOO_LOW")
        assert len(Recorder.reflections) == 1
        assert Recorder.reflections == ["RANGE[10,20] TOO_LOW"]


class TestRangeAwareAdapter:
    def test_int_output(self):
        adapter = RangeAwareAdapter()
        result = adapter.produce_sync(
            template="RANGE[10,20]",
            output_schema={"val": int},
        )
        assert result["val"] == 15

    def test_float_output(self):
        adapter = RangeAwareAdapter()
        result = adapter.produce_sync(
            template="RANGE[10,20]",
            output_schema={"val": float},
        )
        assert result["val"] == 15.0

    def test_str_output(self):
        adapter = RangeAwareAdapter()
        result = adapter.produce_sync(
            template="RANGE[10,20]",
            output_schema={"val": str},
        )
        assert result["val"] == "15.0"

    def test_list_output(self):
        adapter = RangeAwareAdapter()
        result = adapter.produce_sync(
            template="RANGE[10,20]",
            output_schema={"items": list[str]},
        )
        assert isinstance(result["items"], list)
        assert len(result["items"]) == 2

    def test_multiple_outputs_and_range_change(self):
        adapter = RangeAwareAdapter()
        low, high = [
            adapter.produce_sync(template=prompt, output_schema={"value": int, "name": str})
            for prompt in ("RANGE[0,10]", "RANGE[100,200]")
        ]
        assert low.value < high.value
        assert low.name == "5.0"

    def test_empty_schema_returns_empty(self):
        adapter = RangeAwareAdapter()
        result = adapter.produce_sync(template="RANGE[0,10]", output_schema={})
        assert len(result) == 0


def test_reflection_and_target_record_separately(monkeypatch):
    import asyncio

    from kedi.candidates import span_trace
    from kedi.lang import compile_program, parse_program
    from kedi.optimization.config import OptimizerConfig
    from kedi.optimization.reflection import build_reflection_lm
    from kedi.reporter import NullReporter

    Recorder.reset()
    install_reflector(monkeypatch)
    target = RangeAwareAdapter()
    reflection = build_reflection_lm(
        target, OptimizerConfig(reflection_model="mock/reflection"), NullReporter()
    )
    assert isinstance(reflection.adapter, FakeReflector)
    reflection("TOO_LOW")
    program = parse_program("@f():\n  > optimize: g:\n    >> Hi [name]\n  = <name>\n= <f()>")
    rt = compile_program(program, agent=target)
    try:
        with span_trace("kedi:group:main:f.g"):
            rt.run_main()
    finally:
        asyncio.run(rt.aclose())
    assert Recorder.calls[0].schema == {"name": str}
    assert "Hi" in Recorder.calls[0].prompt
    assert Recorder.reflections == ["TOO_LOW"]
    Recorder.reset()
    assert not Recorder.calls and not Recorder.reflections
