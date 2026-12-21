from __future__ import annotations

import importlib
import sys
from typing import Any, cast

import pytest

from kedi.core import KediRuntime
from kedi.lang.ast import (
    CallSegment,
    InputReference,
    InputSegment,
    LiteralArg,
    OutputSegment,
    PythonExprNativeSegment,
    PythonExprSegment,
    TemplateLine,
    TextSegment,
)
from kedi.optimization import get_optimizer
from kedi.optimization.mock import MockOptimizer
from kedi.optimization.utils import (
    extract_input_fields,
    extract_output_fields,
    normalize_optimized_prompt_prefix,
    plain_template_markers,
    prefix_markers,
    render_instruction_lines,
    span_to_instruction,
    template_line_to_string,
)
from tests.optimization_helpers import make_optimize_span


def test_optimizer_registry_unknown_and_gepa_import_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    assert get_optimizer("missing") is None
    assert isinstance(get_optimizer("mock"), MockOptimizer)

    optimization_module = sys.modules["kedi.optimization"]
    real_import = __import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"gepa", "kedi.optimization.gepa"}:
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "kedi.optimization.gepa", raising=False)
    monkeypatch.setattr("builtins.__import__", blocked_import)
    reloaded = importlib.reload(optimization_module)

    assert reloaded.GEPA_AVAILABLE is False
    assert reloaded.GEPAOptimizer is None

    monkeypatch.undo()
    importlib.reload(optimization_module)


def test_mock_optimizer_error_and_prompt_branches() -> None:
    optimizer = MockOptimizer()
    spans = [
        make_optimize_span("plain", [TextSegment(text="Plain prompt")]),
        make_optimize_span("think", [TextSegment(text="Think step by step already")]),
        make_optimize_span(
            "done",
            [TextSegment(text="Think step by step. Consider all aspects carefully.")],
        ),
    ]

    def broken_metric(_: Any, __: Any) -> tuple[float, str | None]:
        raise RuntimeError("metric failed")

    prompts, score = optimizer.optimize_procedure(
        "proc",
        ["x"],
        {},
        spans,
        [("input", "expected")],
        None,
        broken_metric,
    )

    assert score == 0.0
    assert prompts["plain"].startswith("Think step by step.")
    assert prompts["think"].endswith("Consider all aspects carefully.")
    assert prompts["done"].endswith("[optimized]")

    optimizer._validate_types("no_params", [], {}, [("x", "y")])
    with pytest.raises(TypeError, match="Expected tuple"):
        optimizer._validate_types("bad", ["x"], {}, [cast(Any, "not a tuple")])
    with pytest.raises(TypeError, match="Expected tuple of length"):
        optimizer._validate_types("bad", ["x", "y"], {}, [(("only-one",), "expected")])


def test_optimization_utils_render_and_normalize_edges() -> None:
    line = TemplateLine(
        segments=[
            TextSegment(text="A "),
            InputReference(name="photo"),
            OutputSegment(name="raw"),
            PythonExprSegment(code="x + 1"),
            cast(Any, object()),
            PythonExprNativeSegment(),
        ]
    )
    assert template_line_to_string(line) == "A <<photo>>[raw]<`x + 1`><expr>"

    empty_span = make_optimize_span("empty", [])
    # 5.6: normalize takes str only; a missing extraction is signalled by the
    # caller before this runs, so None no longer normalizes to "".
    assert normalize_optimized_prompt_prefix(empty_span, "") == ""
    assert normalize_optimized_prompt_prefix(empty_span, "custom") == "custom"

    base_span = make_optimize_span("base", [TextSegment(text="Base")])
    assert normalize_optimized_prompt_prefix(base_span, "prefixBase") == "prefixBase"

    rt = KediRuntime()

    @rt.procedure
    def double(value: int) -> int:
        return value * 2

    rendered_span = make_optimize_span(
        "render",
        [
            TextSegment(text="Name "),
            InputSegment(name="name"),
            TextSegment(text=" ref "),
            InputReference(name="name"),
            TextSegment(text=" missing "),
            InputSegment(name="missing"),
            TextSegment(text=" call "),
            CallSegment(name="double", args=[LiteralArg(value=cast(Any, 2))]),
            TextSegment(text=" badcall "),
            CallSegment(name="missing", args=[]),
            TextSegment(text=" out "),
            OutputSegment(name="answer"),
            TextSegment(text=" typed "),
            OutputSegment(name="count", type_annotation="int"),
            TextSegment(text=" py "),
            PythonExprSegment(code="1 + 2"),
            TextSegment(text=" bad "),
            PythonExprNativeSegment(code="1 / 0"),
            cast(Any, object()),
        ],
    )

    assert render_instruction_lines(rendered_span, rt, {"name": "Ada"}) == (
        "Name Ada ref <<name>> missing <missing> call 4 badcall <missing()> out [answer] typed [count: int] "
        "py 3 bad <`1 / 0`>"
    )

    repeated = make_optimize_span(
        "repeated",
        [
            OutputSegment(name="x"),
            TextSegment(text="skip"),
            OutputSegment(name="x"),
            InputSegment(name="x"),
            TextSegment(text="skip"),
            InputSegment(name="x"),
        ],
    )
    assert extract_output_fields(repeated) == [("x", None)]
    assert extract_input_fields(repeated) == ["x"]


def test_the_seed_names_markers_and_a_saved_prefix_keeps_none_of_the_spans_markers() -> None:
    """A saved prefix is sent as text before the span's lines, so a marker in it reaches the
    model unrendered (#454). GEPA's seed names inputs and outputs plainly, and a prefix the
    reflector still wrote with the span's markers is saved with plain names; other text with
    ``<`` or ``[`` is left alone."""
    from kedi.lang import parse_program

    source = """@style_list(cities: list[str], sep: str) -> str:
  > optimize: styler:
    >> Write every city in <cities> in our house style, joined by "<sep>". The result is [styled: str], from [parts: list[str]].
  = <styled>
"""
    span = parse_program(source).procedures[0].optimize_spans[0]
    seed = (
        'Write every city in the input `cities` in our house style, joined by "the input `sep`". '
        "The result is the output `styled` (str), from the output `parts` (list[str])."
    )
    assert span_to_instruction(span) == seed
    written = (
        "Read <cities> as an ordered list and join with <sep>. Fill [styled: str] and "
        "[parts:list[str]] then [parts: list[str]]. Keep <b> and [1]."
    )
    plain, found = plain_template_markers(span, written)
    assert found == [
        "<cities>",
        "<sep>",
        "[styled: str]",
        "[parts:list[str]]",
        "[parts: list[str]]",
    ]
    assert plain == (
        "Read the input `cities` as an ordered list and join with the input `sep`. Fill the "
        "output `styled` (str) and the output `parts` (list[str]) then the output `parts` "
        "(list[str]). Keep <b> and [1]."
    )
    assert normalize_optimized_prompt_prefix(span, written) == plain
    # A copy of the seed as the source writes it, with markers, is stripped like the seed, and
    # its markers are not the prefix's.
    old_seed = (
        'Write every city in <cities> in our house style, joined by "<sep>". '
        "The result is [styled: str], from [parts: list[str]]."
    )
    for copy in (old_seed, seed, f"{seed}\n{old_seed}"):
        assert normalize_optimized_prompt_prefix(span, f"Be brief.\n{copy}") == "Be brief."
        assert prefix_markers(span, f"Be brief.\n{copy}") == []
    assert normalize_optimized_prompt_prefix(span, old_seed) == ""
    assert prefix_markers(span, f"Use <cities>.\n{old_seed}") == ["<cities>"]


def test_references_and_expressions_are_plain_in_the_seed_and_the_prefix() -> None:
    line = TemplateLine(
        segments=[
            TextSegment(text="A "),
            InputReference(name="photo"),
            PythonExprSegment(code="x + 1"),
            PythonExprNativeSegment(),
            cast(Any, object()),
            OutputSegment(name="raw"),
        ]
    )
    span = make_optimize_span("refs", line.segments)
    assert span_to_instruction(span) == "A `photo``x + 1`the output `raw`"
    plain, found = plain_template_markers(
        span, "Use <<photo>>, << photo >> and <`x + 1`>, not <`y`>, < x > or [raw]."
    )
    assert plain == "Use `photo`, `photo` and `x + 1`, not <`y`>, < x > or the output `raw`."
    assert found == ["<<photo>>", "<< photo >>", "<`x + 1`>", "[raw]"]
    inputs = make_optimize_span("inputs", [TextSegment(text="City "), InputSegment(name="city")])
    assert plain_template_markers(inputs, "Use < city >.") == (
        "Use the input `city`.",
        ["< city >"],
    )
