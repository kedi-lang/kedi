"""Helpers for Python-facing Kedi type introspection."""

from __future__ import annotations

import copy
import inspect
import linecache
import sys
import types
import weakref
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from .ast import TypeDef
from .procedure_introspection import build_introspection_signature
from .type_render import type_expr_to_python


@dataclass(frozen=True)
class TypeInitMetadata:
    name: str
    fields: tuple[str, ...]
    field_types: tuple[str, ...]
    default_sources: tuple[str | None, ...]
    default_values: tuple[Any | None, ...]

    @property
    def self_name(self) -> str:
        name = "self"
        while name in self.fields:
            name += "_"
        return name

    def display_source(self) -> str:
        return (
            f"{self._signature()}\n"
            '    """This stub is generated for Python introspection."""\n'
            f"    {self._init_call()}\n"
        )

    def display_class_source(self) -> str:
        lines = [
            f"class {self.name}:",
            '    """This stub is generated for Python introspection."""',
        ]
        field_lines = self._class_field_lines()
        if field_lines:
            lines.extend(field_lines)
            lines.append("")
        lines.extend(
            [
                f"    {self._signature()}",
                '        """This stub is generated for Python introspection."""',
                f"        {self._init_call()}",
            ]
        )
        return "\n".join(lines) + "\n"

    def executable_source(self) -> str:
        """The constructor's code; its annotations are the resolved field types."""
        lines = [self._executable_signature()]
        for index, (field, default_source) in enumerate(
            zip(self.fields, self.default_sources, strict=False)
        ):
            if default_source is not None:
                lines.append(f"    if {field} is __kedi_default_{index}:")
                lines.append(f"        {field} = __kedi_default_{index}.value()")
        lines.append(f"    {self._init_call()}")
        return "\n".join(lines) + "\n"

    def default_namespace(self) -> dict[str, Any]:
        namespace: dict[str, Any] = {}
        for index, (source, value) in enumerate(
            zip(self.default_sources, self.default_values, strict=False)
        ):
            if source is None:
                continue
            default_value = _DefaultValue(source, value)
            namespace[f"__kedi_default_{index}"] = default_value
        return namespace

    def introspection_signature(self) -> inspect.Signature:
        return build_introspection_signature(
            self.fields,
            self.field_types,
            self.default_sources,
            self.default_values,
            "None",
            include_self=True,
            self_name=self.self_name,
        )

    def _signature(self) -> str:
        params = ", ".join(
            self._param_signature(field, typ, default)
            for field, typ, default in zip(
                self.fields, self.field_types, self.default_sources, strict=False
            )
        )
        if not params:
            return f"def __init__({self.self_name}) -> None:"
        return f"def __init__({self.self_name}, {params}) -> None:"

    def _executable_signature(self) -> str:
        params = "".join(
            f", {field}" if default is None else f", {field}=__kedi_default_{index}"
            for index, (field, default) in enumerate(
                zip(self.fields, self.default_sources, strict=False)
            )
        )
        return f"def __init__({self.self_name}{params}):"

    def _param_signature(self, field: str, typ: str, default_source: str | None) -> str:
        piece = f"{field}: {typ}"
        if default_source is not None:
            piece += f" = {default_source}"
        return piece

    def _keyword_args(self) -> str:
        return ", ".join(f"{field}={field}" for field in self.fields)

    def _init_call(self) -> str:
        kwargs = self._keyword_args()
        if not kwargs:
            return f"__kedi_model_init__({self.self_name})"
        return f"__kedi_model_init__({self.self_name}, {kwargs})"

    def _class_field_lines(self) -> list[str]:
        lines: list[str] = []
        for field, typ, default in zip(
            self.fields, self.field_types, self.default_sources, strict=False
        ):
            line = f"    {field}: {typ}"
            if default is not None:
                line += f" = {default}"
            lines.append(line)
        return lines


class _DefaultValue:
    def __init__(self, source: str, value: Any) -> None:
        self._source = source
        self._value = copy.deepcopy(value)

    def value(self) -> Any:
        return copy.deepcopy(self._value)

    def __repr__(self) -> str:
        return self._source


def make_type_init(
    typedef: TypeDef,
    model_class: type[BaseModel],
    *,
    default_values: dict[str, Any],
    field_types: list[Any],
):
    metadata = TypeInitMetadata(
        name=typedef.name,
        fields=tuple(field.name for field in typedef.fields),
        field_types=tuple(
            type_expr_to_python(field.type_expr, field.type_annotation, default="str")
            for field in typedef.fields
        ),
        default_sources=tuple(field.default_expr for field in typedef.fields),
        default_values=tuple(default_values.get(field.name) for field in typedef.fields),
    )
    class_source = metadata.display_class_source()
    init_source = metadata.display_source()
    class_filename = f"<kedi-type-class:{typedef.name}:{id(model_class)}>"
    init_filename = f"<kedi-type-init:{typedef.name}:{id(model_class)}>"
    _cache_source(class_filename, class_source)
    _cache_source(init_filename, init_source)

    def init_model(instance: BaseModel, /, **kwargs: Any) -> None:
        super(model_class, instance).__init__(**kwargs)

    # The type's own name resolves the fields that refer to it.
    init_namespace: dict[str, Any] = {
        typedef.name: model_class,
        **metadata.default_namespace(),
        "__kedi_model_init__": init_model,
    }
    exec(
        compile(metadata.executable_source(), init_filename, "exec", dont_inherit=True),
        init_namespace,
        init_namespace,
    )

    module_name = f"_kedi_type_introspection_{typedef.name}_{id(model_class)}"
    module = types.ModuleType(module_name)
    module.__file__ = class_filename
    model_ref = weakref.ref(model_class)

    def resolve_type(name: str) -> type[BaseModel]:
        model = model_ref()
        if name != metadata.name or model is None:
            raise AttributeError(name)
        return model

    module.__getattr__ = resolve_type
    sys.modules[module_name] = module
    weakref.finalize(model_class, _release_source, module_name, class_filename, init_filename)

    init = init_namespace["__init__"]
    init.__qualname__ = f"{typedef.name}.__init__"
    init.__module__ = module_name
    init.__doc__ = "This stub is generated for Python introspection."
    init.__signature__ = metadata.introspection_signature()
    init.__annotations__ = {
        **dict(zip(metadata.fields, field_types, strict=True)),
        "return": None,
    }
    model_class.__module__ = module_name
    model_class.__qualname__ = typedef.name
    # An empty docstring, not the stub's: Pydantic turns a class docstring into the schema
    # description a model reads, and an empty one keeps BaseModel's docstring from showing.
    model_class.__doc__ = ""
    # Python 3.13+ requires an own ``__firstlineno__`` entry when locating
    # class source. The dynamic Pydantic model has no compiled class body, so
    # point inspect at the first line of our registered display stub.
    setattr(model_class, "__firstlineno__", 1)
    return init


def _release_source(module_name: str, *filenames: str) -> None:
    sys.modules.pop(module_name, None)
    for filename in filenames:
        linecache.cache.pop(filename, None)


def _cache_source(filename: str, source: str) -> None:
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(True),
        filename,
    )
