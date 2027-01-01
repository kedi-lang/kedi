"""Output fields a CodeMode script fills: ``submit_output_field`` and ``finalize`` (#330).

With ``> codemode: submit_outputs: enabled``, a request with typed captures runs as a CodeMode
text turn. Code fills each field with ``await submit_output_field(name, value)``, and the
request's result is built from the accepted values, not from the model's final answer.
"""

from __future__ import annotations

import enum
import json
import threading
import types
import typing
from collections import abc
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union

from pydantic import BaseModel, ValidationError
from pydantic_core import to_jsonable_python

from kedi.errors import validation_summary

from ..output_schema import build_output_model, output_field_metadata, output_value
from .telemetry import codemode_span

if TYPE_CHECKING:
    from ..tools.scope import RequiredToolCalls
    from ..tools.specs import ToolSpec

SUBMIT_FUNCTION_NAMES = frozenset({"submit_output_field", "finalize"})

SUBMIT_INSTRUCTIONS = """\
This request's result is made of its output fields, listed at the end of the request. Fill each
one from `execute_code` with `await submit_output_field(name, value)`, passing values from your
code rather than retyping data. A submitted value is validated at once: a rejected value raises
in the sandbox with the reason and the field's type. An accepted field is final; it stays
accepted across `execute_code` calls, so after an error submit only what is still missing.
Then call `await finalize()`. It returns True when every required field is filled; otherwise it
raises and lists the missing fields. End your turn only after `finalize()` returns True; your
final message is not part of the result and may be empty.
"""

_NOT_FOUND = object()
# A history record shows a value up to this size where no artifact can hold a larger one.
_RECORDED_BYTES = 1024
_ARRAYS = (list, abc.Sequence, abc.MutableSequence)
_SETS = (set, frozenset, abc.Set, abc.MutableSet)
_MAPPINGS = (dict, abc.Mapping, abc.MutableMapping)


class SubmittedOutputsInterrupted(RuntimeError):
    """A call failed after it accepted an output field, so Kedi does not run it again.

    Work that waits on an accepted field may already have started.
    """


class _Field:
    __slots__ = ("model", "name", "required", "type_text")

    def __init__(self, name: str, type_: Any, type_text: str) -> None:
        self.name = name
        # The same one-field model the structured answer is validated with.
        self.model = build_output_model({name: type_})
        self.required = not _accepts_none(self.model, name)
        self.type_text = type_text


class SubmittedFields:
    """The output fields of one submit-mode request, and the values code submitted.

    The adapter's run submits from its event loop's worker threads while Kedi reads the
    result, so every state change holds a lock. ``on_accept(name, value)`` runs once per
    field, outside the lock, when the field is accepted. ``record(name, type_text, value,
    artifact, sensitive)``, given with ``> history: enabled``, builds how the conversation records an
    accepted field (:func:`submission_record`). ``artifacts``, the scope's artifact manager when
    artifacts are enabled, lets code submit a field by an artifact's ``ref_id``.
    """

    def __init__(
        self,
        fields: Mapping[str, Any],
        *,
        on_accept: Callable[[str, Any], None] | None = None,
        record: Callable[[str, str, Any, dict[str, Any] | None, bool], dict[str, Any]]
        | None = None,
        artifacts: Any = None,
    ) -> None:
        if not fields:
            raise ValueError("a submit-mode request needs at least one output field")
        self._definitions: list[str] = []
        self._fields = {
            name: _Field(name, type_, python_type_text(type_, self._definitions))
            for name, type_ in fields.items()
        }
        self._descriptions = {
            name: output_field_metadata(type_)[1] for name, type_ in fields.items()
        }
        self._values: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._on_accept = on_accept
        self._record = record
        self._records: dict[str, dict[str, Any]] = {}
        self._unreported: list[str] = []
        self._artifacts = artifacts
        self._finalized = False
        # Code called a `sensitive` tool: what it submits from here on is not shown in the history.
        self.sensitive = False
        # With sandbox snapshots: the snapshot the last cell left, which a correction names.
        self.sandbox_snapshot: str | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._fields)

    def type_text(self, name: str) -> str:
        return self._fields[name].type_text

    def accepted(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(name for name in self._fields if name in self._values)

    def missing(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(
                name
                for name, field in self._fields.items()
                if field.required and name not in self._values
            )

    @property
    def finalized(self) -> bool:
        """Whether ``finalize()`` has returned ``True``: the run ends after that cell."""

        with self._lock:
            return self._finalized

    def submit(self, name: str, value: Any) -> str:
        """Validate and accept one field; raise ``ValueError`` with the reason otherwise."""

        return self._accept(name, lambda: (value, None))

    def submit_artifact(self, name: str, artifact: Any) -> str:
        """Accept one field from an artifact, read and validated here: the value never enters
        the sandbox or the prompt. ``artifact`` is its ``ref_id``, or the reference holding it."""

        ref_id = artifact.get("ref_id") if isinstance(artifact, Mapping) else artifact
        if not isinstance(ref_id, str) or not ref_id:
            raise ValueError("artifact takes an artifact's ref_id, or a reference that has one")
        if self._artifacts is None:
            raise ValueError("artifacts are not enabled here, so submit the field's value")
        manager = self._artifacts

        def read() -> tuple[Any, dict[str, Any]]:
            from kedi.artifacts import ArtifactRef
            from kedi.artifacts.errors import ArtifactError

            try:
                metadata = manager.metadata(ref_id)
                value = manager.get_value(ref_id)
            except ArtifactError as exc:
                raise ValueError(f"artifact {ref_id!r} cannot be read: {exc}") from None
            return value, {
                key: metadata[key] for key in ArtifactRef.model_fields if key in metadata
            }

        return self._accept(name, read)

    def _accept(self, name: str, resolve: Callable[[], tuple[Any, dict[str, Any] | None]]) -> str:
        field = self._fields.get(name)
        type_text = "unknown" if field is None else field.type_text
        with codemode_span(
            "submit output field",
            "submit_output_field",
            {"kedi.codemode.submit.field": str(name), "kedi.codemode.submit.type": type_text},
        ) as active:
            if field is None:
                active.set_attribute("kedi.codemode.submit.outcome", "unknown_field")
                raise ValueError(
                    f"unknown output field {name!r}; the fields are: {', '.join(self._fields)}"
                )
            value, artifact = resolve()
            if artifact is not None:
                active.set_attribute("kedi.codemode.submit.artifact", artifact["ref_id"])
            try:
                encoded = _field_json(name, value)
            except ValueError as exc:
                active.set_attribute("kedi.codemode.submit.outcome", "rejected")
                raise ValueError(self._rejection(field, str(exc))) from None
            active.set_attribute("kedi.codemode.submit.bytes", len(encoded))
            try:
                validated = output_value(
                    field.model.model_validate_json(encoded, context=_media_context()),
                    name,
                    _NOT_FOUND,
                )
            except ValidationError as exc:
                active.set_attribute("kedi.codemode.submit.outcome", "rejected")
                raise ValueError(self._rejection(field, validation_summary(exc))) from None
            with self._lock:
                previous = self._values.get(name, _NOT_FOUND)
                if previous is _NOT_FOUND:
                    self._values[name] = validated
            if previous is not _NOT_FOUND:
                if previous == validated:
                    active.set_attribute("kedi.codemode.submit.outcome", "unchanged")
                    return f"{name} already accepted, unchanged"
                active.set_attribute("kedi.codemode.submit.outcome", "conflict")
                raise ValueError(
                    f"{name} was already accepted with a different value; an accepted field is "
                    f"final. {self._state()}"
                )
            active.set_attribute("kedi.codemode.submit.outcome", "accepted")
        if self._record is not None:
            entry = self._record(name, field.type_text, validated, artifact, self.sensitive)
            with self._lock:
                self._records[name] = entry
                self._unreported.append(name)
        if self._on_accept is not None:
            self._on_accept(name, validated)
        return f"{name} accepted"

    def finalize(self) -> bool:
        """``True`` when every required field is filled and every tool the call requires (its
        `@` captures) has returned; raise naming what is missing otherwise."""

        from ..tools.scope import current_required_tool_calls

        missing = self.missing()
        if missing:
            raise ValueError(
                f"Missing output fields: {self._listing(missing)}. Submit them with "
                "submit_output_field, then call finalize() again."
            )
        required = current_required_tool_calls()
        waiting = () if required is None else required.missing()
        if waiting:
            names = ", ".join(" or ".join(sorted(group)) for group in waiting)
            raise ValueError(
                f"Required tool {names} has not returned. Call it, then call finalize() again."
            )
        with self._lock:
            self._finalized = True
        return True

    def take_records(self) -> list[dict[str, Any]]:
        """The history records of the fields accepted since the last call, in acceptance order.

        ``execute_code`` reports them in the cell's result, so the conversation keeps them.
        """

        with self._lock:
            names, self._unreported = self._unreported, []
            return [self._records[name] for name in names]

    def history_records(self) -> list[dict[str, Any]]:
        """Every accepted field's history record, in field order: the turn's portable result."""

        with self._lock:
            return [self._records[name] for name in self._fields if name in self._records]

    def missing_message(self) -> str:
        """What a correction turn tells the model when it ended with fields still missing."""

        message = (
            f"Missing outputs: {self._listing(self.missing())}. Submit them with "
            "`await submit_output_field(name, value)` from execute_code, then call "
            "`await finalize()`."
        )
        if self.sandbox_snapshot is None:
            return message
        return (
            f'{message} Pass `snapshot_id="{self.sandbox_snapshot}"` to continue the sandbox '
            "of your last cell."
        )

    def values(self) -> dict[str, Any]:
        """The result: every field's accepted value, ``None`` for an optional one never sent."""

        missing = self.missing()
        if missing:
            raise ValueError(f"missing outputs: {self._listing(missing)}")
        with self._lock:
            return {name: self._values.get(name) for name in self._fields}

    def prompt_section(self) -> str:
        """The fields as the request's prompt lists them, in Python notation."""

        lines = [
            "Output fields. Fill each with `await submit_output_field(name, value)`, "
            "then `await finalize()`:"
        ]
        for name, field in self._fields.items():
            status = "required" if field.required else "optional, None if not submitted"
            description = self._descriptions[name]
            lines.append(
                f"- {name}: {field.type_text} ({status})"
                + (f": {description}" if description else "")
            )
        if self._artifacts is not None:
            lines.append(
                "A value held in an artifact is submitted by its ref_id, without reading it: "
                "`await submit_output_field(name, artifact=ref_id)`."
            )
        if self._definitions:
            lines.extend(("", "\n\n".join(self._definitions)))
        return "\n".join(lines)

    def _rejection(self, field: _Field, reason: str) -> str:
        return f"{field.name} rejected: {reason}. Expected type: {field.type_text}. {self._state()}"

    def _state(self) -> str:
        accepted = self.accepted()
        missing = self.missing()
        return (
            f"Already accepted (final): {', '.join(accepted) or 'none'}. "
            f"Still missing: {', '.join(missing) or 'none'}."
        )

    def _listing(self, names: tuple[str, ...]) -> str:
        return ", ".join(f"{name}: {self._fields[name].type_text}" for name in names)


class MissingOutputCorrections:
    """Corrections for turns that end with required work missing, like Pydantic AI's output
    retries: output fields code has not submitted, then tools that must return first (an
    agent-mode `@` capture's tool), then what ``invalid`` says is wrong with the answer. At most
    ``retries``; after that the run ends and Kedi fails the call."""

    def __init__(
        self,
        submissions: SubmittedFields | None,
        *,
        retries: int,
        required: RequiredToolCalls | None = None,
        invalid: Callable[[str], str | None] | None = None,
    ) -> None:
        self.submissions = submissions
        self.required = required
        self.invalid = invalid
        self.retries = retries
        self.sent = 0

    def next(self, answer: str = "") -> str | None:
        """The correction to send after a turn ended with ``answer``, or ``None`` to let the run
        end."""

        if self.sent >= self.retries:
            return None
        if self.submissions is not None and self.submissions.missing():
            text: str | None = self.submissions.missing_message()
        else:
            text = None if self.required is None else self.required.correction()
            if text is None and self.invalid is not None:
                text = self.invalid(answer)
        if text is not None:
            self.sent += 1
        return text


def turn_corrections(
    submissions: SubmittedFields | None,
    *,
    retries: int,
    tools: Sequence[ToolSpec],
    invalid: Callable[[str], str | None] | None = None,
) -> MissingOutputCorrections | None:
    """The corrections a run's turn needs: for submitted fields, for the tools the current call
    requires when the run registered them (``tools``), and for an ``invalid`` answer, or ``None``
    when it has none of them."""

    from ..tools.scope import required_tool_calls_for

    required = required_tool_calls_for(tools)
    if submissions is None and required is None and invalid is None:
        return None
    return MissingOutputCorrections(
        submissions, retries=retries, required=required, invalid=invalid
    )


def request_submissions() -> SubmittedFields | None:
    """The fields this adapter run fills from code: those of Kedi's own submit-mode request.

    ``None`` for any other request, outside a Kedi call, and for a subagent child, whose
    request is its parent's.
    """

    from ..request import SubmittedOutput, current_request, has_current_request

    if not has_current_request():
        return None
    output = current_request().output
    return output.fields if isinstance(output, SubmittedOutput) else None


def submission_record(
    name: str,
    type_text: str,
    value: Any,
    artifact: dict[str, Any] | None = None,
    sensitive: bool = False,
    *,
    manager: Any = None,
    policy: Any = None,
) -> dict[str, Any]:
    """How the conversation records one accepted field (``> history: enabled``).

    The record names the field, its type and size. A field submitted from an artifact keeps
    that reference. Otherwise the value follows the artifact policy: under the threshold it is
    recorded inline, above it as an artifact reference that a later turn reads with the artifact
    tools. Without artifacts the record holds a value of up to 1 KB. It holds none for media, or
    once a ``sensitive`` tool gave the code its data. The capture itself always holds the native
    value.
    """

    from kedi.media import contains_media

    if contains_media(value):
        return {"field": name, "type": type_text, "size": "media"}
    jsonable = to_jsonable_python(value)
    encoded = json.dumps(jsonable, ensure_ascii=False, separators=(",", ":")).encode()
    record: dict[str, Any] = {
        "field": name,
        "type": type_text,
        "size": _size_text(jsonable, len(encoded)),
    }
    if artifact is not None:
        return {**record, "artifact": _reference(artifact)}
    if manager is None or policy is None or not policy.resolved().enabled:
        shown = not sensitive and len(encoded) <= _RECORDED_BYTES
        return {**record, "value": jsonable} if shown else record

    from kedi.artifacts import ArtifactHandle
    from kedi.artifacts.errors import ArtifactError

    try:
        stored = manager.artifactize(
            jsonable, policy=policy, source=f"output:{name}", sensitive=sensitive
        )
    except ArtifactError as exc:
        # The field is accepted either way; the history then holds no copy of its value.
        return {**record, "artifact_error": str(exc)}
    if isinstance(stored, ArtifactHandle):
        return {**record, "artifact": _reference(stored.as_ref().model_dump(mode="json"))}
    return record if sensitive else {**record, "value": jsonable}


def _reference(artifact: dict[str, Any]) -> dict[str, Any]:
    """An artifact's reference, without the preview of its value when it is a ``sensitive`` one."""

    return {
        key: value
        for key, value in artifact.items()
        if key != "preview" or not artifact.get("sensitive")
    }


def _size_text(jsonable: Any, size_bytes: int) -> str:
    if isinstance(jsonable, str):
        count, unit = len(jsonable), "char"
    elif isinstance(jsonable, list):
        count, unit = len(jsonable), "item"
    elif isinstance(jsonable, dict):
        count, unit = len(jsonable), "key"
    else:
        count, unit = size_bytes, "byte"
    return f"{count} {unit}" if count == 1 else f"{count} {unit}s"


def _field_json(name: str, value: Any) -> str:
    """``{name: value}`` as JSON, the form the structured answer is validated in."""

    from .core import _value_without_json_form

    unsupported = _value_without_json_form(value)
    if unsupported is not None:
        raise ValueError(f"the value contains a {unsupported}, which has no JSON form")
    try:
        return json.dumps(
            {name: to_jsonable_python(value)},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except ValueError as exc:  # NaN and infinity have no JSON form
        raise ValueError(f"the value has no JSON form: {exc}") from None


def _media_context() -> Any:
    from ..request.media import media_validation_context

    return media_validation_context()


def _accepts_none(model: type[BaseModel], name: str) -> bool:
    try:
        model.model_validate_json(json.dumps({name: None}), context=_media_context())
    except ValidationError:
        return False
    return True


def python_type_text(annotation: Any, definitions: list[str]) -> str:
    """A Kedi type in Python notation; declared types are added to ``definitions`` as
    ``TypedDict`` classes, once each."""

    from kedi.media import Media

    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is Annotated:
        return python_type_text(args[0], definitions)
    if annotation is type(None) or annotation is None:
        return "None"
    if annotation is Any:
        return "Any"
    if origin is Literal:
        return "Literal[" + ", ".join(json.dumps(to_jsonable_python(arg)) for arg in args) + "]"
    if origin in (Union, types.UnionType):
        rendered = [python_type_text(arg, definitions) for arg in args if arg is not type(None)]
        if type(None) in args:
            rendered.append("None")
        return " | ".join(rendered)
    container = origin or annotation  # ``list`` and ``list[int]`` alike
    if container in _ARRAYS or container in _SETS:
        name = "list" if container in _ARRAYS else "set"
        return f"{name}[{python_type_text(args[0], definitions) if args else 'Any'}]"
    if container is tuple:
        if not args or (len(args) == 2 and args[1] is Ellipsis):
            return f"tuple[{python_type_text(args[0], definitions) if args else 'Any'}, ...]"
        return "tuple[" + ", ".join(python_type_text(arg, definitions) for arg in args) + "]"
    if container in _MAPPINGS:
        key, value = args if args else (Any, Any)
        return f"dict[{python_type_text(key, definitions)}, {python_type_text(value, definitions)}]"
    if isinstance(annotation, type):
        if issubclass(annotation, Media):
            return annotation.__name__
        if issubclass(annotation, enum.Enum):
            values = ", ".join(json.dumps(to_jsonable_python(item.value)) for item in annotation)
            return f"Literal[{values}]"
        if issubclass(annotation, datetime):
            return "str (ISO 8601 datetime)"
        if issubclass(annotation, date):
            return "str (ISO 8601 date)"
        if issubclass(annotation, time):
            return "str (ISO 8601 time)"
        if issubclass(annotation, BaseModel):
            _define(annotation, definitions)
            return annotation.__name__
        return annotation.__name__
    return getattr(annotation, "__name__", None) or repr(annotation)


def _define(model: type[BaseModel], definitions: list[str]) -> None:
    header = f"class {model.__name__}(TypedDict):"
    if any(item.startswith(header) for item in definitions):
        return
    index = len(definitions)
    definitions.append(header)  # reserved first, so a recursive type ends here
    body = []
    for field_name, info in model.model_fields.items():
        rendered = python_type_text(info.annotation, definitions)
        if not info.is_required():
            rendered = f"NotRequired[{rendered}]"
        line = f"    {info.alias or field_name}: {rendered}"
        if info.description:
            line += f"  # {info.description}"
        body.append(line)
    definitions[index] = "\n".join([header, *(body or ["    pass"])])


__all__ = [
    "SUBMIT_FUNCTION_NAMES",
    "SUBMIT_INSTRUCTIONS",
    "MissingOutputCorrections",
    "turn_corrections",
    "SubmittedFields",
    "SubmittedOutputsInterrupted",
    "python_type_text",
    "request_submissions",
    "submission_record",
]
