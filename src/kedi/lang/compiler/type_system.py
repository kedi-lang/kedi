"""Type system for the Kedi compiler.

``KediType`` is driven by structured ``TypeExpr`` nodes produced by the
CST→AST walker. It dispatches on ``TypeRef`` / ``TypeApply`` /
``TypeUnion``, and ``eval`` survives only inside the explicit
``TypePython`` (backtick) escape hatch.

Backward-compat: ``KediType`` still accepts a raw string for callers
that pass legacy annotations; in that mode it falls back to
``eval``-based resolution.
"""

from __future__ import annotations

import ast
import copy
import json
from typing import Annotated, Any, ForwardRef, Literal, Optional, Union, cast, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ...core import KediRuntime
from ...dynamic_models import build_dynamic_model
from ...errors import KediTypeExecutionError, validation_summary
from ...resolved_types import is_resolved_kedi_type
from ..ast import (
    TypeApply,
    TypeDef,
    TypeExpr,
    TypeLiteral,
    TypePython,
    TypeRef,
    TypeUnion,
)
from ..type_introspection import make_type_init
from .environment import build_type_env

UNSUPPORTED_KEDI_TYPE_NAMES = frozenset(
    {
        "Iterable",
        "Mapping",
        "Sequence",
        "Tuple",
        "bytearray",
        "object",
        "range",
        "slice",
        "tuple",
    }
)

# What to write instead, where a refused name has a usual replacement.
_UNSUPPORTED_TYPE_HINTS: dict[str, str] = dict.fromkeys(
    ("tuple", "Tuple"),
    ": an answer is JSON, which has no tuple. Use list[T], or a ~Type with a field for each part",
)

# ---------------------------------------------------------------------
# TypeExpr resolution
# ---------------------------------------------------------------------

# Private "unresolvable" sentinel for the structured resolver. ``None`` is
# a legitimate resolved value (e.g. an Annotated metadata value of `None`),
# so it must not double as the failure signal.
_UNRESOLVED: Any = object()


def _lookup_name(rt: KediRuntime, name: str, type_env: dict[str, Any]) -> Any:
    """Resolve a bare type name against the type environment.

    Falls back to Python's ``eval`` so builtins (``int``, ``list``, …)
    and qualified names (``typing.Optional``) work without us
    enumerating every supported source.
    """
    if name in type_env:
        value = type_env[name]
        if is_resolved_kedi_type(value):
            return value
    try:
        return rt.executor.evaluate_type_expression(rt, name, type_env)
    except RecursionError:
        raise  # the program's own depth: nothing is wrong with the name
    except Exception:  # noqa: BLE001 - user type expression: a failure leaves it unresolved
        return None


def _resolve_expr(
    rt: KediRuntime, expr: TypeExpr, type_env: dict[str, Any], *, metadata: bool = False
) -> Optional[Any]:
    """Resolve a structured ``TypeExpr`` against a type environment."""
    if isinstance(expr, TypeRef):
        # ``None`` in a type position means ``NoneType`` (e.g. ``Union[str, None]``,
        # ``str | None``). Resolving it to the *value* ``None`` would collide with the
        # "unresolvable" sentinel and make any Optional-style annotation look unresolved.
        if expr.name == "None":
            return type(None)
        if expr.name in UNSUPPORTED_KEDI_TYPE_NAMES:
            return _UNRESOLVED
        resolved = _lookup_name(rt, expr.name, type_env)
        return _UNRESOLVED if resolved is None else resolved

    if isinstance(expr, TypeApply):
        if expr.name in UNSUPPORTED_KEDI_TYPE_NAMES:
            return _UNRESOLVED
        base = _lookup_name(rt, expr.name, type_env)
        if base is None:
            return _UNRESOLVED
        args = tuple(
            _resolve_expr(rt, a, type_env, metadata=base is Annotated and index > 0)
            for index, a in enumerate(expr.args)
        )
        if any(a is _UNRESOLVED for a in args):
            return _UNRESOLVED
        if any(isinstance(a, (str, list)) for a in args) and not _takes_text(base, args):
            # What follows Annotated's type is metadata.
            types = 1 if base is Annotated else len(args)
            args = (*(_resolve_text(rt, a, type_env) for a in args[:types]), *args[types:])
            if any(a is _UNRESOLVED for a in args):
                return _UNRESOLVED
        if base is Annotated:
            if not args:
                return _UNRESOLVED
            if len(args) == 1:
                return args[0]
        try:
            return _apply(base, args)
        except Exception:  # noqa: BLE001 - user type expression: a failure leaves it unresolved
            return _UNRESOLVED

    if isinstance(expr, TypeUnion):
        left, right = (
            None if side is None else _resolve_text(rt, _resolve_expr(rt, side, type_env), type_env)
            for side in (expr.left, expr.right)
        )
        if left is None or right is None or left is _UNRESOLVED or right is _UNRESOLVED:
            return _UNRESOLVED
        try:
            return left | right
        except Exception:  # noqa: BLE001 - user type expression: a failure leaves it unresolved
            return _UNRESOLVED

    if isinstance(expr, TypePython):
        # Explicit `\`code\`` escape hatch: the user opted into running Python here. A failing
        # eval (undefined name, syntax error) is an invalid annotation, not a mismatched value.
        try:
            result = rt.executor.evaluate_type_expression(rt, expr.code, type_env)
        except Exception as exc:
            detail = exc.msg if isinstance(exc, SyntaxError) else str(exc)
            if isinstance(exc, NameError):
                # The usual cause: the name is imported in a Python block after the directives.
                detail += (
                    "; a type annotation reads the names the program's first Python block "
                    "defines or imports"
                )
            raise TypeError(f"Invalid type expression {expr.code!r}: {detail}") from exc
        # Annotated's trailing arguments are values (FieldInfo, Jev criteria,
        # and other validation metadata), not types.
        if not metadata and not is_resolved_kedi_type(result):
            raise TypeError(f"Expression {expr.code!r} does not evaluate to a valid type")
        return result

    if isinstance(expr, TypeLiteral):
        return expr.value

    return _UNRESOLVED


def _apply(base: Any, args: tuple[Any, ...]) -> Any:
    return base[args[0]] if len(args) == 1 else base[args]


def _takes_text(base: Any, args: tuple[Any, ...]) -> bool:
    """Whether the text among ``args`` is a value that ``base`` reads, as ``Literal`` does, or a
    type of the program's own with a pattern or dimensions in its brackets."""
    if isinstance(base, type) and issubclass(base, BaseModel):
        return False
    try:
        return not _names_type_by_text(_apply(base, args))
    except Exception:  # noqa: BLE001 - user type: one that refuses the text does not read it
        return False


def _names_type_by_text(annotation: Any) -> bool:
    """Whether text still stands in a type's place somewhere in ``annotation``."""
    if isinstance(annotation, (str, ForwardRef)):
        return True
    if isinstance(annotation, list):
        return any(_names_type_by_text(item) for item in annotation)
    origin = get_origin(annotation)
    if origin is Literal:
        return False
    args = get_args(annotation)
    return any(_names_type_by_text(arg) for arg in (args[:1] if origin is Annotated else args))


def _resolve_text(rt: KediRuntime, value: Any, type_env: dict[str, Any]) -> Any:
    """Text in a type's place is a type written ahead of its definition (``list["Node"]``).

    Kedi resolves it as it resolves every other type expression, through the executor.
    """
    if isinstance(value, list):
        # The parameter list of a Callable.
        items = [_resolve_text(rt, item, type_env) for item in value]
        return _UNRESOLVED if any(item is _UNRESOLVED for item in items) else items
    if not isinstance(value, str):
        return value
    expr = TypeRef(name=value) if value.isidentifier() else TypePython(code=value)
    resolved = _resolve_expr(rt, expr, type_env)
    # A name bound to more text names no type: following `[T] = T` would never end.
    return resolved if is_resolved_kedi_type(resolved) else _UNRESOLVED


def _build_type_adapter(resolved: Any) -> TypeAdapter:
    """Build a strict ``TypeAdapter`` for a resolved Python type.

    BaseModels, dataclasses and ``TypedDict``s carry their own config, so
    pydantic rejects a ``config`` argument for them; build those without one.
    Everything else gets a strict, ``arbitrary_types_allowed`` adapter.
    """
    import dataclasses

    if (
        (isinstance(resolved, type) and issubclass(resolved, BaseModel))
        or dataclasses.is_dataclass(resolved)
        or hasattr(resolved, "__required_keys__")
    ):
        return TypeAdapter(cast(Any, resolved))
    return TypeAdapter(resolved, config={"strict": True, "arbitrary_types_allowed": True})


# ---------------------------------------------------------------------
# KediType
# ---------------------------------------------------------------------


class KediType:
    """A type annotation, either structured (``TypeExpr``) or legacy string.

    Prefer constructing from the AST's ``type_expr`` field when available.
    The legacy string path remains for unmigrated callers (codegen,
    optimizer utilities, hand-built AST in tests) and routes through
    ``eval``.
    """

    def __init__(self, source: Union[TypeExpr, str, None]):
        if source is None:
            self._expr: Optional[TypeExpr] = None
            self._legacy_str: Optional[str] = None
        elif isinstance(source, TypeExpr):
            self._expr = source
            self._legacy_str = None
        else:
            # Treat as legacy raw annotation string.
            self._expr = None
            self._legacy_str = source if str(source).strip() else None

    @classmethod
    def from_node(
        cls,
        type_expr: Optional[TypeExpr],
        type_annotation: Optional[str],
    ) -> "KediType":
        """Build a ``KediType`` from a pair of AST fields.

        Prefers the structured ``type_expr``; falls back to
        ``type_annotation`` when the structured form is absent.
        """
        if type_expr is not None:
            return cls(type_expr)
        return cls(type_annotation)

    # ---- public API ----

    def is_none(self) -> bool:
        return self._expr is None and self._legacy_str is None

    def resolve(
        self, rt: KediRuntime, env: dict[str, Any] | None = None, *, metadata: bool = False
    ) -> Optional[Any]:
        """With ``metadata``, a backtick may evaluate to an ``Annotated`` metadata value (decision
        criteria such as ``Rubric([...])``), not only to a type."""
        if self._expr is not None:
            type_env = build_type_env(rt, env)
            resolved = _resolve_expr(rt, self._expr, type_env, metadata=metadata)
            if not metadata:
                resolved = _resolve_text(rt, resolved, type_env)
            return None if resolved is _UNRESOLVED else resolved
        if self._legacy_str:
            return self._legacy_resolve(rt, env)
        return None

    def resolve_required(
        self, rt: KediRuntime, env: dict[str, Any] | None = None, *, metadata: bool = False
    ) -> Optional[Any]:
        """``None`` only when no annotation was written; a written-but-unresolvable
        annotation raises instead of silently degrading to ``str``."""
        if self.is_none():
            return None
        unsupported = self._unsupported_type_name()
        if unsupported is not None:
            hint = _UNSUPPORTED_TYPE_HINTS.get(unsupported, "")
            raise KediTypeExecutionError(f"Unsupported type annotation {unsupported}{hint}")
        resolved = self.resolve(rt, env, metadata=metadata)
        if resolved is None:
            raise KediTypeExecutionError(f"Unknown type annotation {self!s}")
        return resolved

    def get_adapter(
        self, rt: KediRuntime, env: dict[str, Any] | None = None
    ) -> Optional[TypeAdapter]:
        """Lenient adapter build for introspection-only callers (returns ``None`` on a
        typo so editor hovers don't crash); runtime validation uses strict ``validate``.
        """
        if self.is_none():
            return None
        resolved = self.resolve(rt, env)
        if resolved is None:
            return None
        try:
            return _build_type_adapter(resolved)
        except Exception:  # noqa: BLE001 - a type without an adapter is not checked
            return None

    def validate(
        self,
        rt: KediRuntime,
        env: dict[str, Any] | None,
        value: Any,
        *,
        context: Any = None,
        wire: bool = False,
    ) -> Any:
        """Validate ``value``; ``context`` is Pydantic's validation context, such as the media
        names a model's tool arguments may use.

        ``wire`` says the value came decoded from JSON, as a model's tool arguments do. It is
        then validated as that JSON: strict validation takes a date, a UUID or a set from its
        JSON form only when it validates JSON. A value that has no JSON form is a Python
        caller's, and is validated as the object it is.
        """

        from ...promise import force

        value = force(value)  # never hand a promise to pydantic; resolve first
        resolved = self.resolve_required(rt, env)
        if resolved is None:
            return value
        try:
            adapter = _build_type_adapter(resolved)
        except Exception as exc:  # pragma: no cover - defensive; TypeAdapter is permissive
            raise KediTypeExecutionError(
                f"Cannot build validator for type {self!s}: {exc}"
            ) from exc
        text = json_form(value) if wire else None
        if text is not None:
            return adapter.validate_json(text, strict=True, context=context)
        return adapter.validate_python(value, strict=True, context=context)

    def __repr__(self) -> str:
        if self._expr is not None:
            return f"KediType({self._expr!r})"
        return f"KediType({self._legacy_str!r})"

    def __str__(self) -> str:
        if self._expr is not None:
            return _typeexpr_to_str(self._expr)
        return self._legacy_str or "Any"

    # ---- legacy fallback ----

    def _unsupported_type_name(self) -> Optional[str]:
        if self._expr is not None:
            return _unsupported_type_name_from_expr(self._expr)
        return _unsupported_type_name_from_legacy(cast(str, self._legacy_str))

    def _legacy_resolve(self, rt: KediRuntime, env: dict[str, Any] | None) -> Optional[Any]:
        """Resolve a raw annotation string via ``eval``."""
        annotation = (self._legacy_str or "").strip()
        if not annotation:
            return None
        if _unsupported_type_name_from_legacy(annotation) is not None:
            return None
        # Backtick-wrapped legacy strings (``[x: `Optional[int]`]``).
        if (
            len(annotation) >= 2
            and annotation.startswith("`")
            and annotation.endswith("`")
            and annotation.count("`") == 2
        ):
            annotation = annotation[1:-1]
        type_env = build_type_env(rt, env)
        try:
            resolved = rt.executor.evaluate_type_expression(rt, annotation, type_env)
            resolved = _resolve_text(rt, resolved, type_env)
        except Exception:  # noqa: BLE001 - user type expression: a failure leaves it unresolved
            return None
        return None if resolved is _UNRESOLVED else resolved


def _unsupported_type_name_from_expr(expr: Optional[TypeExpr]) -> Optional[str]:
    if expr is None:
        return None
    if isinstance(expr, (TypeRef, TypeApply)):
        if expr.name in UNSUPPORTED_KEDI_TYPE_NAMES:
            return expr.name
        if isinstance(expr, TypeApply):
            for arg in expr.args:
                unsupported = _unsupported_type_name_from_expr(arg)
                if unsupported is not None:
                    return unsupported
    elif isinstance(expr, TypeUnion):
        return _unsupported_type_name_from_expr(expr.left) or _unsupported_type_name_from_expr(
            expr.right
        )
    return None


def _unsupported_type_name_from_legacy(annotation: str) -> Optional[str]:
    expression = annotation.strip("`").strip()
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    return next(
        (
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id in UNSUPPORTED_KEDI_TYPE_NAMES
        ),
        None,
    )


def _typeexpr_to_str(e: Optional[TypeExpr]) -> str:
    """Render a structured ``TypeExpr`` back to a human-readable form."""
    if e is None:
        return "None"
    if isinstance(e, TypeRef):
        return e.name
    if isinstance(e, TypeApply):
        return f"{e.name}[{', '.join(_typeexpr_to_str(a) for a in e.args)}]"
    if isinstance(e, TypeUnion):
        return f"{_typeexpr_to_str(e.left)} | {_typeexpr_to_str(e.right)}"
    if isinstance(e, TypePython):
        return f"`{e.code}`"
    if isinstance(e, TypeLiteral):
        return e.source or repr(e.value)
    return repr(e)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def json_form(value: Any) -> str | None:
    """``value`` as JSON text, or ``None`` when it holds something JSON does not."""

    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return None


def coerce_model_value(model: type[BaseModel], value: Any, *, context: Any = None) -> Any:
    """Coerce a model instance, a dict, or a JSON object string to a Pydantic model.

    Text in any other form, such as a model's ``str()`` (``name='Ada' age=3``), is never parsed.
    ``context`` is Pydantic's validation context, such as the media names a model's tool
    arguments may use.
    """
    from ...promise import force

    value = force(value)
    if isinstance(value, model):
        return value
    if isinstance(value, BaseModel):
        return value
    if isinstance(value, dict):
        return model(**value) if context is None else model.model_validate(value, context=context)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") and text.endswith("}"):
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                return coerce_model_value(model, loaded, context=context)
            raise ValueError(f"Cannot coerce non-object JSON to {model.__name__}")
    raise ValueError(f"Cannot coerce {type(value).__name__} to {model.__name__}")


def is_value_compatible(
    kedi_type: KediType, value: Any, rt: KediRuntime, env: dict[str, Any] | None = None
) -> bool:
    try:
        kedi_type.validate(rt, env, value)
        return True
    except Exception:  # noqa: BLE001 - user validator: a failure means no match
        return False


def _resolve_typedef_fields(
    rt: KediRuntime, typedef: TypeDef, type_env: dict[str, Any]
) -> list[Any]:
    resolved_fields = []
    for field in typedef.fields:
        kedi_type = KediType.from_node(field.type_expr, field.type_annotation)
        if kedi_type.is_none():
            if field.default_expr is not None:
                raise TypeError(
                    f"Defaulted field {field.name!r} in type {typedef.name} "
                    "requires a type annotation"
                )
            # Untyped field defaults to `str` (legacy behaviour).
            kedi_type = KediType(TypeRef(name="str"))
        resolved = kedi_type.resolve(rt, env=type_env)
        if resolved is None:
            raise TypeError(f"Unknown type annotation {kedi_type!s} in type {typedef.name}")
        resolved_fields.append(resolved)
    return resolved_fields


def register_type(
    rt: KediRuntime,
    typedef: TypeDef,
    type_env: dict[str, Any],
    local_env: dict[str, Any] | None = None,
) -> None:
    """Register a custom type definition as a Pydantic model."""
    annotations: dict[str, Any] = {}
    field_defs: dict[str, tuple[Any, Any]] = {}
    default_values: dict[str, Any] = {}
    default_env = build_type_env(rt, local_env or {})
    # A field may refer to the type being defined (``children: list[Person]``); it
    # resolves as a forward reference that the finished model rebuilds against itself.
    field_env = {**type_env, **default_env, typedef.name: ForwardRef(typedef.name)}
    field_types = _resolve_typedef_fields(rt, typedef, field_env)

    for field, resolved in zip(typedef.fields, field_types, strict=True):
        annotation, description = _annotated_field_metadata(resolved)
        annotations[field.name] = annotation
        if field.default_expr is None:
            field_defs[field.name] = (annotation, _required_field(description))
        else:
            default_value = rt.executor.evaluate_type_expression(
                rt, field.default_expr, default_env
            )
            default_values[field.name] = default_value
            field_defs[field.name] = (
                annotation,
                _pydantic_default(default_value, description=description),
            )

    new_model = build_dynamic_model(
        typedef.name,
        BaseModel,
        field_defs,
        __config__=ConfigDict(strict=True, extra="forbid"),
    )
    setattr(
        new_model,
        "__init__",
        make_type_init(
            typedef,
            new_model,
            default_values=default_values,
            field_types=field_types,
        ),
    )

    new_model.model_rebuild(_types_namespace={typedef.name: new_model})
    type_env[typedef.name] = new_model
    type_env[f"__{typedef.name}_fields__"] = annotations


def _annotated_field_metadata(resolved: Any) -> tuple[Any, str | None]:
    from ...resolved_types import annotated_field_metadata

    return annotated_field_metadata(resolved)


def _required_field(description: str | None) -> Any:
    if description is None:
        return ...
    return Field(description=description)


def _pydantic_default(value: Any, *, description: str | None = None) -> Any:
    if _is_immutable_default(value):
        return Field(default=value, description=description)
    return Field(default_factory=_default_factory(copy.deepcopy(value)), description=description)


def _default_factory(value: Any):
    def factory() -> Any:
        return copy.deepcopy(value)

    return factory


def _is_immutable_default(value: Any) -> bool:
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return True
    if isinstance(value, tuple):
        return all(_is_immutable_default(item) for item in value)
    if isinstance(value, frozenset):
        return all(_is_immutable_default(item) for item in value)
    return False


def mismatch_message(message: str, exc: BaseException) -> str:
    """A type mismatch message with its reason: where the value does not fit, and why. A model
    reads it about the arguments of its own call."""
    from ...media import media_error_detail

    detail = media_error_detail(exc)
    if detail is None and isinstance(exc, ValidationError):
        detail = validation_summary(exc)
    return message if detail is None else f"{message}: {detail}"


def initialize_value_from_native(
    native: Any,
    kedi_type: KediType,
    rt: KediRuntime,
    env: dict[str, Any] | None,
) -> Any:
    """Initialize a binding from a single-backtick value under its annotation."""
    if kedi_type.is_none():
        if isinstance(native, str):
            return native
        raise KediTypeExecutionError(
            "Native non-string initialization requires explicit type annotation"
        )
    # Resolve up front: an unknown name or an invalid type expression is reported as
    # such, never as a mismatched value.
    kedi_type.resolve_required(rt, env)
    try:
        return kedi_type.validate(rt, env, native)
    except ValidationError as exc:
        if isinstance(native, str):
            raise KediTypeExecutionError(
                mismatch_message("Annotation type mismatch: got str value", exc)
            ) from None
        raise KediTypeExecutionError(
            mismatch_message("Native initialization value does not match annotated type", exc)
        ) from None


def push_type_env(rt: KediRuntime) -> dict[str, Any]:
    if rt._type_env_stack is None:
        rt._type_env_stack = []
    new_env: dict[str, Any] = {}
    rt._type_env_stack.append(new_env)
    return new_env


def pop_type_env(rt: KediRuntime) -> None:
    if rt._type_env_stack:
        rt._type_env_stack.pop()
