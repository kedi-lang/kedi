"""Utility functions for optimizer implementations."""

from __future__ import annotations

import re
from typing import cast

from ..lang.ast import (
    REFERENCE_SEGMENTS,
    CallSegment,
    InputSegment,
    OptimizeSpan,
    OutputSegment,
    PythonExprNativeSegment,
    PythonExprSegment,
    TemplateLine,
    TextSegment,
)
from ..lang.compiler.environment import KediRuntime
from ..lang.compiler.evaluation import (
    evaluate_call,
    evaluate_python_inline,
    lookup_value,
)

__all__ = [
    "extract_input_fields",
    "extract_output_fields",
    "normalize_metric_result",
    "normalize_optimized_prompt_prefix",
    "plain_template_markers",
    "prefix_markers",
    "render_instruction_lines",
    "span_to_instruction",
    "template_line_to_string",
]


def normalize_metric_result(val: object) -> tuple[float, str | None]:
    """Normalize metric return values to ``(score, feedback)``.

    A judge's result gives its score, and its reason (or a decision model's verdict and
    confidence) as feedback.
    """
    from kedi.judges import JudgeResult

    if isinstance(val, JudgeResult):
        return (val.score, val.feedback)
    if isinstance(val, bool):
        return (1.0 if val else 0.0, None)
    if isinstance(val, tuple) and len(val) == 2:
        score = float(cast(float | int | str, val[0]))
        feedback = None if val[1] is None else str(val[1])
        return (score, feedback)
    if isinstance(val, tuple):
        raise TypeError("Metric tuple result must be (score, feedback)")
    return (float(cast(float | int | str, val)), None)


def template_line_to_string(template_line: TemplateLine) -> str:
    """Convert TemplateLine to prompt string.

    Args:
        template_line: The template line to convert

    Returns:
        String representation with placeholders:
        - TextSegment -> literal text
        - InputSegment -> <name>
        - OutputSegment -> [name] or [name: type]
    """
    parts = []
    for segment in template_line.segments:
        if isinstance(segment, TextSegment):
            parts.append(segment.text)
        elif isinstance(segment, REFERENCE_SEGMENTS):
            parts.append(f"<<{segment.name}>>")
        elif isinstance(segment, InputSegment):
            parts.append(f"<{segment.name}>")
        elif isinstance(segment, OutputSegment):
            # Include type annotation in output placeholder if present
            if segment.type_annotation:
                parts.append(f"[{segment.name}: {segment.type_annotation}]")
            else:
                parts.append(f"[{segment.name}]")
        elif isinstance(segment, (PythonExprSegment, PythonExprNativeSegment)):
            # Preserve visibility of dynamic hints in instructions; do not evaluate here
            # Represent as inline code within angle brackets
            code = getattr(segment, "code", "")
            if code:
                parts.append(f"<`{code}`>")
            else:
                parts.append("<expr>")
    return "".join(parts)


def _plain_input(name: str) -> str:
    return f"the input `{name}`"


def _plain_output(name: str, type_annotation: str | None) -> str:
    return f"the output `{name}` ({type_annotation})" if type_annotation else f"the output `{name}`"


def template_line_to_plain_text(template_line: TemplateLine) -> str:
    """A template line as GEPA's seed: its markers as plain names.

    An optimized prompt is saved as a prefix and sent as text, before the span's own template
    lines. Markers it copied from the seed (``<cities>``, ``[styled: str]``) would reach the model
    unrendered, as placeholders nobody filled in and a second output slot (#454). The seed names
    them instead: ``the input `cities```, ``the output `styled` (str)``.
    """
    parts = []
    for segment in template_line.segments:
        if isinstance(segment, TextSegment):
            parts.append(segment.text)
        elif isinstance(segment, REFERENCE_SEGMENTS):
            parts.append(f"`{segment.name}`")
        elif isinstance(segment, InputSegment):
            parts.append(_plain_input(segment.name))
        elif isinstance(segment, OutputSegment):
            parts.append(_plain_output(segment.name, segment.type_annotation))
        elif isinstance(segment, (PythonExprSegment, PythonExprNativeSegment)):
            code = getattr(segment, "code", "")
            if code:
                parts.append(f"`{code}`")
    return "".join(parts)


def plain_template_markers(span: OptimizeSpan, text: str) -> tuple[str, list[str]]:
    """``text`` with the template markers that name the span's inputs, outputs, references and
    expressions written as the seed writes them (see :func:`template_line_to_plain_text`), and
    the markers it found, in order. The span's own markers are matched as written in its source
    first, so a type with brackets (``[names: list[str]]``) is matched whole; then other
    spellings of its inputs, outputs and references (``< cities >``, ``[styled:str]``). Other
    text, ``<`` and ``[`` included, is left as written."""
    written: dict[str, str] = {}
    inputs: set[str] = set()
    outputs: set[str] = set()
    references: set[str] = set()
    for line in span.template_lines:
        for segment in line.segments:
            marker = template_line_to_string(TemplateLine(segments=[segment]))
            named = template_line_to_plain_text(TemplateLine(segments=[segment]))
            if isinstance(segment, REFERENCE_SEGMENTS):
                references.add(segment.name)
            elif isinstance(segment, InputSegment):
                inputs.add(segment.name)
            elif isinstance(segment, OutputSegment):
                outputs.add(segment.name)
            elif isinstance(segment, (PythonExprSegment, PythonExprNativeSegment)):
                if not getattr(segment, "code", ""):
                    continue
            else:
                continue
            written[marker] = named
    literal = "|".join(re.escape(marker) for marker in sorted(written, key=len, reverse=True))
    pattern = re.compile(
        f"(?P<literal>{literal})|{_MARKER.pattern}" if literal else _MARKER.pattern
    )
    found: list[str] = []

    def rewrite(match: re.Match[str]) -> str:
        marker = match.group(0)
        if match.groupdict().get("literal"):
            replaced = written[marker]
        elif match.group("reference") in references:
            replaced = f"`{match.group('reference')}`"
        elif match.group("input") in inputs:
            replaced = _plain_input(match.group("input"))
        elif match.group("output") in outputs:
            replaced = _plain_output(
                match.group("output"), (match.group("type") or "").strip() or None
            )
        else:
            return marker
        found.append(marker)
        return replaced

    return pattern.sub(rewrite, text), found


_MARKER = re.compile(
    r"<<\s*(?P<reference>[A-Za-z_]\w*)\s*>>"
    r"|<\s*(?P<input>[A-Za-z_]\w*)\s*>"
    # A type may hold one level of brackets: [names: list[str]].
    r"|\[\s*(?P<output>[A-Za-z_]\w*)\s*(?::(?P<type>(?:[^\[\]\n]|\[[^\[\]\n]*\])*))?\]"
)


def _strip_seed_copies(text: str, seeds: list[str]) -> str:
    """``text`` without trailing copies of any of ``seeds``; empty when it is one."""
    current = text.rstrip()
    while True:
        if current in seeds:
            return ""
        for seed in seeds:
            if current.endswith(seed) and current[: -len(seed)][-1:].isspace():
                current = current[: -len(seed)].rstrip()
                break
        else:
            return current


def prefix_markers(span: OptimizeSpan, instructions: str) -> list[str]:
    """The span's template markers in ``instructions`` outside trailing copies of its seed."""
    return plain_template_markers(span, _strip_seed_copies(instructions, _seeds(span)))[1]


def _seeds(span: OptimizeSpan) -> list[str]:
    """The span's seed as GEPA sees it, and as its source writes it, with markers."""
    plain = span_to_instruction(span, include_optimized_prefix=False).rstrip()
    marked = "\n".join(template_line_to_string(tl) for tl in span.template_lines).rstrip()
    return [seed for seed in dict.fromkeys((plain, marked)) if seed]


def span_to_instruction(
    span: OptimizeSpan,
    *,
    include_optimized_prefix: bool = True,
) -> str:
    """Convert OptimizeSpan to instruction string.

    If ``include_optimized_prefix`` is true and the first template line has
    ``optimized_prompt_prefix`` (from a prior run's ``.optimized.json``), it is
    prepended so DSPy/GEPA seed from the last saved prompt.

    Args:
        span: The optimize span to convert
        include_optimized_prefix: Whether to prepend saved optimized prefix text

    Returns:
        Newline-joined string of all template lines in the span, their markers as plain names
        (:func:`template_line_to_plain_text`)
    """
    lines = [template_line_to_plain_text(tl) for tl in span.template_lines]
    base = "\n".join(lines)
    if include_optimized_prefix and span.template_lines:
        prefix = getattr(span.template_lines[0], "optimized_prompt_prefix", None)
        if prefix and str(prefix).strip():
            p = str(prefix).rstrip()
            return f"{p}\n{base}" if base.strip() else p
    return base


def normalize_optimized_prompt_prefix(span: OptimizeSpan, instructions: str) -> str:
    """Convert a full DSPy instruction string into the stored prefix form.

    Kedi persists only the optimized prefix and keeps the original span lines as the
    canonical typed seed prompt. GEPA/DSPy often surface a full instruction string
    that ends with that canonical seed prompt. Strip any trailing copies of the seed
    so reloading the saved prompt does not duplicate the base instructions.

    Template markers that name the span's inputs and outputs are written as plain names
    (:func:`plain_template_markers`): the prefix is sent as text, so a marker would reach the
    model unrendered (#454). Copies of the seed are stripped as GEPA sees it and as the source
    writes it, with markers (a prefix saved from the seed of earlier Kedi versions).

    ``instructions`` must be a string; a missing extraction is signalled by the
    caller (``None``) before this runs, never by an empty prefix.
    """
    seeds = _seeds(span)
    current = _strip_seed_copies(instructions, seeds)
    current = plain_template_markers(span, current)[0]
    return _strip_seed_copies(current, seeds[:1])


def render_instruction_lines(
    span: OptimizeSpan,
    rt: KediRuntime,
    kwargs: dict[str, object],
) -> str:
    """Render optimize span template lines into a concrete instruction string.

    Substitutes inputs (<name>), evaluates inline python (both `<`expr`>` and native),
    and evaluates calls. Output placeholders are preserved as textual markers
    (e.g., `[name: type]`) so the instruction still guides the LLM to produce fields.

    Args:
        span: Optimize span whose template lines will be rendered
        rt: Active KediRuntime for evaluation
        kwargs: Values to use for substitutions and python evaluation

    Returns:
        Concrete instruction string with inputs and expressions resolved while
        preserving output placeholders.
    """
    rendered_lines: list[str] = []
    for template_line in span.template_lines:
        parts: list[str] = []
        for segment in template_line.segments:
            if isinstance(segment, TextSegment):
                parts.append(segment.text)
            elif isinstance(segment, REFERENCE_SEGMENTS):
                # A reference reaches the model as an attachment, never as text.
                parts.append(f"<<{segment.name}>>")
            elif isinstance(segment, InputSegment):
                try:
                    value = lookup_value(rt, segment.name, kwargs)
                    parts.append(str(value))
                except Exception:  # noqa: BLE001 - a placeholder that cannot render here stays a placeholder
                    # Leave placeholder if value not available in this context
                    parts.append(f"<{segment.name}>")
            elif isinstance(segment, CallSegment):
                try:
                    value = evaluate_call(rt, segment, kwargs)
                    parts.append(str(value))
                except Exception:  # noqa: BLE001 - a placeholder that cannot render here stays a placeholder
                    # Preserve call placeholder if evaluation isn't possible here
                    parts.append(f"<{segment.name}()>")
            elif isinstance(segment, OutputSegment):
                if segment.type_annotation:
                    parts.append(f"[{segment.name}: {segment.type_annotation}]")
                else:
                    parts.append(f"[{segment.name}]")
            elif isinstance(segment, (PythonExprSegment, PythonExprNativeSegment)):
                try:
                    value = evaluate_python_inline(rt, getattr(segment, "code", ""), kwargs)
                    parts.append(str(value))
                except Exception:  # noqa: BLE001 - a placeholder that cannot render here stays a placeholder
                    code = getattr(segment, "code", "")
                    parts.append(f"<`{code}`>")
        rendered_lines.append("".join(parts))
    return "\n".join(rendered_lines)


def extract_output_fields(span: OptimizeSpan) -> list[tuple[str, str | None]]:
    """Extract output field names and types from an OptimizeSpan.

    Args:
        span: The optimize span to analyze

    Returns:
        List of (field_name, type_annotation) tuples, preserving order
        type_annotation is None if no type specified
    """
    outputs: list[tuple[str, str | None]] = []
    seen_names: set[str] = set()

    for template_line in span.template_lines:
        for segment in template_line.segments:
            if isinstance(segment, OutputSegment):
                # Only add if not already seen (avoid duplicates)
                if segment.name not in seen_names:
                    outputs.append((segment.name, segment.type_annotation))
                    seen_names.add(segment.name)

    return outputs


def extract_input_fields(span: OptimizeSpan) -> list[str]:
    """Extract input field names from an OptimizeSpan.

    Args:
        span: The optimize span to analyze

    Returns:
        List of input field names (e.g., from <name> substitutions)
    """
    inputs: list[str] = []
    seen_names: set[str] = set()

    for template_line in span.template_lines:
        for segment in template_line.segments:
            if isinstance(segment, InputSegment):
                if segment.name not in seen_names:
                    inputs.append(segment.name)
                    seen_names.add(segment.name)

    return inputs
