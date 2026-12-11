"""Judges (#239): one typed model request that rates a subject.

``> judge: name(params):`` compiles to a :class:`Judge`. Calling it with a subject sends one
direct-mode request under an isolated profile, like ``llm_approval``'s (no tools, hooks, guards,
history or artifacts), and returns a :class:`JudgeResult`. The request is an ordinary managed
request: run budgets, observers, telemetry and decision evidence see it as they see a template.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from pydantic import Field, TypeAdapter

from .errors import KediExecutionError, KediTraceFrame
from .telemetry import TelemetrySpan, capture_enabled, span

if TYPE_CHECKING:
    from .agent_profile import AgentProfile
    from .agent_profile.capture import CapturedAgentProfile
    from .core import KediRuntime
    from .lang.ast import JudgeDefStmt

ScaleKind = Literal["bool", "probability", "rubric"]

# kedi_decisions.metadata.SCHEMA_KEY: a rubric's levels in its JSON Schema. Read here without
# importing the optional package, which only a rubric needs.
_DECISIONS_SCHEMA_KEY = "x-typesafe"

_REASON = Annotated[str, Field(description="One sentence on why the subject got this verdict.")]


class JudgeError(KediExecutionError):
    """A judge that cannot run, or a result read in a way its judge does not support."""

    def __init__(self, message: str, *, original: BaseException | None = None) -> None:
        super().__init__(message=message, original=original)


@dataclass(frozen=True)
class JudgeResult:
    """What one judge call found.

    ``verdict`` is the model's answer: ``True``/``False``, a probability, or a rubric level (its
    name for a ``> verdict: Rubric:`` block). ``score`` puts it on [0, 1]. ``passed`` compares
    it with the judge's threshold; a judge without one raises when ``passed`` is read.
    ``reason`` is the model's explanation, which only generative models give.
    """

    judge: str
    verdict: Any
    score: float
    threshold: float | None = None
    reason: str | None = None
    confidence: float | None = None
    _passed: bool | None = field(default=None, repr=False, compare=False)

    @property
    def passed(self) -> bool:
        if self._passed is None:
            raise JudgeError(
                f"judge {self.judge!r} has no threshold, so its result has no pass or fail: "
                "give it a > threshold:, or read its score"
            )
        return self._passed

    @property
    def feedback(self) -> str:
        """The reason, or for a decision model its verdict and confidence."""

        if self.reason:
            return self.reason
        if self.confidence is None:
            return str(self.verdict)
        return f"{self.verdict}, confidence {self.confidence:.2f}"

    def __str__(self) -> str:
        state = "" if self._passed is None else (", passed" if self._passed else ", failed")
        return f"{self.judge}: {self.verdict} (score {self.score:.2f}{state})"


@dataclass(frozen=True)
class _Scale:
    kind: ScaleKind
    # A rubric's levels as the model reads them, worst first, and how a verdict names them.
    levels: tuple[Any, ...] = ()
    names: tuple[Any, ...] = ()


class Judge:
    """A compiled ``> judge:``; call it as ``judge(subject, **params)``."""

    def __init__(
        self,
        rt: KediRuntime,
        stmt: JudgeDefStmt,
        lexical_env: dict[str, Any] | None,
        captured_profile: AgentProfile | CapturedAgentProfile | None,
    ) -> None:
        from .lang.ast import ProcedureDef
        from .lang.compiler.procedure_compiler import ProcedureCompiler

        self.name = stmt.name
        self._rt = rt
        self._stmt = stmt
        self._lexical_env = lexical_env
        self._captured_profile = captured_profile
        self._params = ProcedureDef(
            name=stmt.name,
            params=list(stmt.params),
            param_type_annotations=dict(stmt.param_type_annotations),
            param_type_exprs=dict(stmt.param_type_exprs),
            param_defaults=dict(stmt.param_defaults) or None,
            loc=stmt.loc,
        )
        self._procedures = ProcedureCompiler(rt)
        defaults = self._procedures._evaluate_param_defaults(self._params, lexical_env)
        self.__signature__ = inspect.Signature(
            [inspect.Parameter("subject", inspect.Parameter.POSITIONAL_ONLY)]
            + [
                inspect.Parameter(
                    name,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=defaults.get(name, inspect.Parameter.empty),
                )
                for name in stmt.params
            ]
        )
        self.__name__ = stmt.name
        self.__doc__ = f"Judge {stmt.name!r}: returns a JudgeResult for a subject."

    @property
    def needs_arguments(self) -> bool:
        """Whether a call needs more than the subject: a guard can give it nothing else."""

        return any(
            parameter.default is inspect.Parameter.empty
            for parameter in list(self.__signature__.parameters.values())[1:]
        )

    @property
    def decides_alone(self) -> bool:
        """Whether a result can pass or fail: the judge has a threshold, or its verdict is a
        bool. A computed verdict type shows this only when the judge runs."""

        from .lang.ast import TypeRef

        stmt = self._stmt
        verdict = stmt.verdict_type_expr
        return (
            stmt.threshold_plain is not None
            or stmt.threshold_code is not None
            or (isinstance(verdict, TypeRef) and verdict.name == "bool")
            or (stmt.verdict_scale is None and not isinstance(verdict, TypeRef))
        )

    def __repr__(self) -> str:
        return f"<judge {self.name}>"

    def __call__(self, *args: Any, **kwargs: Any) -> JudgeResult:
        from .lang.compiler.environment import BindingMetadata, ScopeFrame

        try:
            bound = self.__signature__.bind(*args, **kwargs)
        except TypeError as exc:
            raise JudgeError(f"judge {self.name!r}: {exc}") from None
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        subject = arguments.pop("subject")
        self._procedures._enforce_param_types(self._params, arguments)
        # A judge bound before the program runs reads the module's globals as they are now.
        lexical = self._rt._globals_env if self._lexical_env is None else self._lexical_env
        env = ScopeFrame(parent=lexical)
        for name, value in arguments.items():
            env.declare(name, value, BindingMetadata(kind="parameter"))
        env.declare("subject", subject, BindingMetadata(kind="parameter", assignable=False))
        rt = self._rt
        token = rt._current_env.set(env)
        try:
            with (
                rt.trace_frame(
                    KediTraceFrame(kind="judge", label=f"judge {self.name}", span=self._stmt.loc)
                ),
                span(
                    "agent",
                    f"judge {self.name}",
                    "judge",
                    attributes={"kedi.judge.name": self.name},
                ) as active,
            ):
                result = self._run(env)
                _record(active, result)
                return result
        finally:
            rt._current_env.reset(token)

    def _run(self, env: dict[str, Any]) -> JudgeResult:
        from .agent_adapter.direct import SupportsDirectRequest
        from .agent_adapter.meta import SupportsTemplatePromptMode
        from .agent_profile.directives import eval_system_value
        from .agent_profile.scope import replace_block_agent_profile_scope
        from .core.expressions import ReferenceExpr
        from .core.model_calls import inline_requests
        from .promise import force

        rt = self._rt
        stmt = self._stmt
        profile = self._profile(env)
        with replace_block_agent_profile_scope(profile):
            adapter = rt._concrete_adapter(rt._resolve_adapter(profile))
            if not isinstance(adapter, SupportsDirectRequest):
                shortname = getattr(adapter, "shortname", type(adapter).__name__)
                raise JudgeError(
                    f"judge {self.name!r} sends one direct request, which the {shortname!r} "
                    "adapter cannot make: give the judge its own > adapter: pydantic (or "
                    "langchain) and > model:"
                )
            question = eval_system_value(
                rt, plain_value=None, backtick_code=None, template_lines=stmt.question, env=env
            )
            scale, verdict_type = self._verdict(question, env)
            threshold = self._threshold(scale, env)
            decision = (
                isinstance(adapter, SupportsTemplatePromptMode)
                and adapter.template_prompt_mode(profile) == "decision"
            )
            expressions: list[Any] = [] if decision else [question, _scale_text(scale), "\n\n"]
            expressions += ["Subject: ", ReferenceExpr(key="subject"), "\n\nVerdict: "]
            expressions.append(rt.o("verdict", verdict_type))
            if not decision:
                expressions += ["\nReason: ", rt.o("reason", _REASON)]
            with inline_requests():
                outputs = rt.m(expressions)
            verdict = force(outputs["verdict"])
            reason = None if decision else force(outputs["reason"])
        info = _decision_info(env) if decision else None
        return _result(self.name, scale, verdict, threshold, reason, info)

    def _profile(self, env: dict[str, Any]) -> AgentProfile:
        """The judge's request profile: its own members over the model and adapter it was
        written under (an unbound model is the invoking agent's, as for a procedure); no tools,
        hooks, guards, history or artifacts."""

        from .agent_profile import AgentProfile, current_block_agent_profile
        from .agent_profile.capture import resolve_profile_capture
        from .agent_profile.directives import (
            eval_adapter_directive,
            eval_effort_directive,
            eval_model_directive,
            eval_settings_directive,
        )
        from .artifacts import ArtifactPolicy
        from .lang.ast import (
            AdapterDirectiveStmt,
            EffortDirectiveStmt,
            ModelDirectiveStmt,
            SettingsDirectiveStmt,
        )

        captured = self._captured_profile
        base = (
            self._rt.default_agent_profile
            if captured is None
            else resolve_profile_capture(captured)
        )
        if base.model is None:
            invoking = current_block_agent_profile()
            base = base.merge(
                AgentProfile(model=invoking.model, package_model=invoking.package_model)
            )
        profile = AgentProfile(
            model=base.model,
            package_model=base.package_model,
            adapter_kind=base.adapter_kind,
            adapter_shortname=base.adapter_shortname,
            package_adapter=base.package_adapter,
            agent_command=base.agent_command,
            a2a_connection=base.a2a_connection,
            effort=base.effort,
            settings=base.settings,
            history=False,
            artifacts=ArtifactPolicy.patch({"enabled": False}),
        )
        rt = self._rt
        for directive in self._stmt.directives:
            if isinstance(directive, AdapterDirectiveStmt):
                patch = eval_adapter_directive(rt, directive, env)
            elif isinstance(directive, ModelDirectiveStmt):
                patch = eval_model_directive(rt, directive, env)
            elif isinstance(directive, EffortDirectiveStmt):
                patch = eval_effort_directive(rt, directive, env)
            else:
                assert isinstance(directive, SettingsDirectiveStmt)
                patch = eval_settings_directive(rt, directive, env)
            profile = profile.merge(patch)
        return profile.merge(AgentProfile(mode="direct"))

    def _verdict(self, question: str, env: dict[str, Any]) -> tuple[_Scale, Any]:
        """The verdict's scale, and the field type that asks for it under ``question``."""

        from .agent_profile.directives import eval_system_value
        from .lang.compiler.type_system import KediType

        stmt = self._stmt
        described = Field(description=question)
        if stmt.verdict_scale is not None:
            # kedi-decisions is optional: only a rubric block needs it.
            from kedi.decisions import Rubric

            names = tuple(level.name for level in stmt.levels)
            levels = tuple(
                level.name
                if level.description is None
                else level.name
                + ": "
                + eval_system_value(
                    self._rt,
                    plain_value=None,
                    backtick_code=None,
                    template_lines=[level.description],
                    env=env,
                )
                for level in stmt.levels
            )
            return _Scale("rubric", levels, names), Annotated[float, described, Rubric(levels)]
        resolved = KediType.from_node(
            stmt.verdict_type_expr, stmt.verdict_type_annotation
        ).resolve_required(self._rt, env)
        scale = _scale_of(self.name, resolved)
        # A computed type is a value here: Annotated is subscripted at run time.
        return scale, cast(Any, Annotated)[resolved, described]

    def _threshold(self, scale: _Scale, env: dict[str, Any]) -> float | None:
        """The threshold on the verdict's own scale: a probability, or a rubric level's index."""

        stmt = self._stmt
        if stmt.threshold_code is not None:
            value: Any = self._rt.executor.evaluate_inline(self._rt, stmt.threshold_code, env)
        elif stmt.threshold_plain is not None:
            value = stmt.threshold_plain
        else:
            return None
        if scale.kind == "bool":
            raise JudgeError(f"judge {self.name!r} has a bool verdict: it takes no threshold")
        if scale.kind == "rubric" and isinstance(value, str) and value in scale.names:
            value = scale.names.index(value)
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise JudgeError(f"judge {self.name!r}: threshold {value!r} is not a number")
        try:
            number = float(value)
        except ValueError:
            raise JudgeError(
                f"judge {self.name!r}: threshold {value!r} is not a number"
                + (" or a level of its rubric" if scale.kind == "rubric" else "")
            ) from None
        top = 1.0 if scale.kind == "probability" else float(len(scale.levels) - 1)
        if not math.isfinite(number) or not 0 <= number <= top:
            raise JudgeError(
                f"judge {self.name!r}: threshold {value!r} is outside its verdict's range 0-{top:g}"
            )
        if number == 0:
            raise JudgeError(
                f"judge {self.name!r}: a threshold at the bottom of its scale passes every verdict"
            )
        return number


def bind_judge(
    rt: KediRuntime,
    stmt: JudgeDefStmt,
    env: dict[str, Any] | None,
    profile: AgentProfile | CapturedAgentProfile | None,
) -> None:
    """Bind ``stmt``'s judge in ``env``, or in the runtime's globals when ``env`` is None."""

    from .lang.compiler.environment import BindingMetadata, ScopeFrame

    judge = Judge(rt, stmt, env, profile)
    target = rt._globals_env if env is None else env
    if isinstance(target, ScopeFrame):
        target.declare(stmt.name, judge, BindingMetadata(kind="judge", source=stmt.loc))
    else:
        target[stmt.name] = judge


def _record(active: TelemetrySpan, result: JudgeResult) -> None:
    """A verdict's span: its score and outcome; the reason only where content is captured."""

    active.set_attribute("kedi.judge.verdict", str(result.verdict))
    active.set_attribute("kedi.judge.score", result.score)
    if result.threshold is not None:
        active.set_attribute("kedi.judge.threshold", result.threshold)
    if result._passed is not None:
        active.set_attribute("kedi.judge.passed", result._passed)
    if result.reason is not None and capture_enabled("content"):
        active.set_attribute("kedi.judge.reason", result.reason)


def _scale_of(judge: str, annotation: Any) -> _Scale:
    """Classify a computed verdict type as its JSON Schema shows it, as decisions does."""

    schema = TypeAdapter(annotation).json_schema()
    if schema.get("type") == "boolean":
        return _Scale("bool")
    criteria = schema.get(_DECISIONS_SCHEMA_KEY)
    if isinstance(criteria, dict) and criteria.get("kind") == "score":
        levels = tuple(criteria.get("criteria") or ())
        return _Scale("rubric", levels, levels)
    if schema.get("type") == "number" and schema.get("minimum") == 0 and schema.get("maximum") == 1:
        return _Scale("probability")
    raise JudgeError(
        f"judge {judge!r}: a verdict is bool, Probability or a Rubric, not {annotation!r}"
    )


def _scale_text(scale: _Scale) -> str:
    if scale.kind == "bool":
        return "\nAnswer true or false."
    if scale.kind == "probability":
        return "\nAnswer with the probability, from 0 to 1, that the answer is yes."
    top = len(scale.levels) - 1
    lines = "\n".join(f"{index}. {level}" for index, level in enumerate(scale.levels))
    return (
        f"\nAnswer with the number of the level that fits, from 0 (worst) to {top} (best); "
        f"a value between two levels is allowed.\n{lines}"
    )


def _decision_info(env: dict[str, Any]) -> Any:
    from .decisions import decision_info_for_env

    return decision_info_for_env(env, "verdict")


def _result(
    judge: str,
    scale: _Scale,
    verdict: Any,
    threshold: float | None,
    reason: str | None,
    info: Any,
) -> JudgeResult:
    confidence = None if info is None else info.confidence
    if scale.kind == "bool":
        probability = None if info is None else info.probability
        return JudgeResult(
            judge=judge,
            verdict=bool(verdict),
            score=float(verdict) if probability is None else probability,
            reason=reason,
            confidence=confidence if probability is None else probability,
            _passed=bool(verdict),
        )
    raw = float(verdict)
    passed = None if threshold is None else raw >= threshold
    if scale.kind == "probability":
        return JudgeResult(
            judge=judge,
            verdict=raw,
            score=raw,
            threshold=threshold,
            reason=reason,
            confidence=confidence,
            _passed=passed,
        )
    top = len(scale.levels) - 1
    # The nearest level, rounding half up as decisions does for an integer rubric field.
    nearest = min(int(raw + 0.5), top)
    return JudgeResult(
        judge=judge,
        verdict=scale.names[nearest],
        score=raw / top,
        threshold=threshold,
        reason=reason,
        confidence=confidence,
        _passed=passed,
    )


__all__ = ["Judge", "JudgeError", "JudgeResult", "bind_judge"]
