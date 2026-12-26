"""Types are resolved once, by the program's executor, wherever they stand and however written."""

from __future__ import annotations

import inspect
import typing
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

import kedi
from kedi.errors import KediExecutionError
from kedi.executors import DefaultExecutor
from kedi.lang import compile_program, parse_program
from kedi.lang.compiler.type_system import KediType

from .mock_adapter import MockAdapter

_inside = False
_seen: list[bool] = []


def note() -> type[int]:
    """Called by the programs' type text; records whether the executor is what runs it."""
    _seen.append(_inside)
    return int


NOTE = f"__import__('sys').modules['{__name__}'].note()"


class ElsewhereExecutor:
    """Stands for an executor that runs the program's Python in another process."""

    def __init__(self) -> None:
        self._python = DefaultExecutor()

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._python, name)

        def run(*args: Any, **kwargs: Any) -> Any:
            global _inside
            before, _inside = _inside, name != "create_dynamic_function"
            try:
                return method(*args, **kwargs)
            finally:
                _inside = before

        return run


@pytest.fixture(autouse=True)
def forget_notes() -> Generator[None, None, None]:
    _seen.clear()
    yield
    _seen.clear()


def _run(source: str, *, executor: Any = None, source_path: str | None = None) -> Any:
    program = parse_program(source, source_path=source_path)
    return compile_program(program, adapter=MockAdapter(), executor=executor).run_main()


PLACES = {
    "binding": "[x: {type}] = `{value}`\n= `x`\n",
    "parameter": "@f(x: {type}) -> Any:\n  = `x`\n\n= `f({value})`\n",
    "return": "@f() -> {type}:\n  = `{value}`\n\n= `f()`\n",
    "field": "~P(x: {type})\n= `P(x={value}).x`\n",
    "nested procedure": "@o() -> Any:\n  @f(x: {type}) -> Any:\n    = `x`\n  = `f({value})`\n\n= `o()`\n",
}
TYPES = {
    "backtick": (f"`{NOTE}`", "1"),
    "metadata": (f"Annotated[int, `{NOTE}`]", "1"),
    "text in list": (f'list["{NOTE}"]', "[1]"),
    "text in Optional": (f'Optional["{NOTE}"]', "1"),
    "text in Union": (f'Union[str, "{NOTE}"]', "1"),
    "text in dict": (f'dict[str, "{NOTE}"]', "{'a': 1}"),
    "text in Annotated": (f'Annotated["{NOTE}", "A number"]', "1"),
    "text in a nested type": (f'list[dict[str, Optional["{NOTE}"]]]', "[{'a': 1}]"),
}


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("kind", TYPES)
def test_only_the_executor_runs_a_types_text(place: str, kind: str) -> None:
    text, value = TYPES[kind]
    source = PLACES[place].replace("{type}", text).replace("{value}", value)

    result = _run(source, executor=ElsewhereExecutor())

    assert result == eval(value)
    assert _seen and all(_seen)


@pytest.mark.parametrize(
    "annotation",
    ["T", "list[T]", "Optional[int] | T", "T | Optional[int]", "Annotated[T, 1]"],
)
def test_a_name_bound_to_text_reaches_the_executor(annotation: str) -> None:
    value = "[1]" if annotation.startswith("list") else "1"
    source = f"[T: Any] = `{NOTE!r}`\n[x: {annotation}] = `{value}`\n= `x`\n"

    assert _run(source, executor=ElsewhereExecutor()) == eval(value)
    assert _seen and all(_seen)


def test_a_callables_parameter_list_reaches_the_executor() -> None:
    source = f"[T: Any] = `[{NOTE!r}]`\n[x: Callable[T, int]] = `len`\n= `x([1, 2])`\n"

    assert _run(source, executor=ElsewhereExecutor()) == 2
    assert _seen and all(_seen)


def test_an_imported_modules_type_text_reaches_the_executor(tmp_path: Path) -> None:
    (tmp_path / "numbers_module.kedi").write_text(
        f'@f(x: list["{NOTE}"]) -> `{NOTE}`:\n  = `x[0]`\n\n> export: *\n'
    )
    source = "> import: numbers_module:\n  f\n\n= `f([3])`\n"

    result = _run(source, executor=ElsewhereExecutor(), source_path=str(tmp_path / "main.kedi"))

    assert result == 3
    assert _seen and all(_seen)


def test_wrappers_have_real_annotations_where_python_runs_here() -> None:
    source = (
        "~Person(name: str, friends: list[Person] = `[]`)\n"
        "@greet(person: Person, note: Optional[str] = `None`) -> list[str]:\n"
        "  = `[person.name]`\n\n"
        "= `(greet, Person)`\n"
    )

    greet, person = _run(source)

    assert typing.get_type_hints(greet) == {
        "person": person,
        "note": typing.Optional[str],
        "return": list[str],
    }
    assert typing.get_type_hints(person.__init__) == {
        "name": str,
        "friends": list[person],
        "return": type(None),
    }


def test_wrappers_keep_their_signature_where_python_runs_elsewhere() -> None:
    source = (
        '@greet(name: Annotated[str, "A name"], times: int = `2`) -> list[str]:\n'
        "  = `[name] * times`\n\n"
        "= `(greet, greet('hi'), greet('hi', times=1))`\n"
    )

    greet, twice, once = _run(source, executor=ElsewhereExecutor())

    assert (twice, once) == (["hi", "hi"], ["hi"])
    assert greet.__annotations__ == {}
    assert (
        str(inspect.signature(greet))
        == '(name: Annotated[str, "A name"], times: int = 2) -> list[str]'
    )


def test_text_names_a_type_ahead_of_its_definition() -> None:
    source = (
        '~Node(name: str, children: list["Node"] = `[]`)\n'
        '[nodes: list["Node"]] = `[Node("a", [Node("b")])]`\n'
        "= `nodes[0].children[0].name`\n"
    )

    assert _run(source) == "b"


@pytest.mark.parametrize(
    ("annotation", "message"),
    [
        ('list["Missing"]', 'Unknown type annotation list["Missing"]'),
        ('list["tuple"]', 'Unknown type annotation list["tuple"]'),
        ('Optional["not a type"]', "Invalid type expression 'not a type'"),
        ('Optional[int] | list["Missing"]', "Unknown type annotation"),
    ],
)
def test_text_that_names_no_type_is_refused(annotation: str, message: str) -> None:
    with pytest.raises(KediExecutionError, match=message.replace("[", r"\[")):
        _run(f"[x: {annotation}] = `None`\n= `x`\n")


@pytest.mark.parametrize(
    ("setup", "annotation"),
    [
        ("[T: Any] = `'T'`\n", "T"),
        ("[T: Any] = `'T'`\n", "list[T]"),
        ("[T: Any] = `['T']`\n", "Callable[T, int]"),
    ],
)
def test_a_name_bound_to_its_own_name_ends(setup: str, annotation: str) -> None:
    with pytest.raises(KediExecutionError, match="Unknown type annotation"):
        _run(f"{setup}[x: {annotation}] = `1`\n= `x`\n")


TYPES_OF_ITS_OWN = """\
```
import typing
from pydantic import BaseModel, StringConstraints

T = typing.TypeVar("T")

class Shaped:
    def __class_getitem__(cls, dimensions):
        if dimensions == "refused":
            raise ValueError(dimensions)
        return type("Shaped", (list,), {"dimensions": dimensions})

class Regex:
    def __class_getitem__(cls, pattern):
        return typing.Annotated[str, StringConstraints(pattern=pattern)]

class Choice:
    def __getitem__(self, name):
        return typing.Literal[name]

class Maybe:
    def __class_getitem__(cls, item):
        return typing.Optional[item]

class Box(BaseModel, typing.Generic[T]):
    item: T

def boxed(item):
    # In a function: at the top level Pydantic would add the class to the module, `builtins` here.
    return Box[type(item)](item=item)

one_of = Choice()
```
"""


@pytest.mark.parametrize(
    ("annotation", "good", "bad"),
    [
        ('Regex["[0-9]+"]', "'12'", "'twelve'"),
        ('list[Regex["[0-9]+"]]', "['12']", "['twelve']"),
        ('one_of["left"]', "'left'", "'right'"),
        ('Literal["left"]', "'left'", "'right'"),
        ('Maybe["Person"]', "Person(name='Ada')", "'Ada'"),
        ('Annotated[int, "Person"]', "1", "'Ada'"),
        ('Box["Person"]', "boxed(Person(name='Ada'))", "'Ada'"),
    ],
)
def test_text_that_a_type_reads_itself_stays_text(annotation: str, good: str, bad: str) -> None:
    def bind(value: str) -> Any:
        return _run(
            f"{TYPES_OF_ITS_OWN}\n~Person(name: str)\n[x: {annotation}] = `{value}`\n= `x`\n"
        )

    assert bind(good) is not None
    with pytest.raises(KediExecutionError, match="annotated type|Annotation type mismatch"):
        bind(bad)


def test_a_type_with_dimensions_in_its_brackets() -> None:
    rt = compile_program(parse_program(TYPES_OF_ITS_OWN + "\n= `1`\n"), adapter=MockAdapter())
    rt.run_main()

    def resolve(annotation: str) -> Any:
        field = parse_program(f"~P(x: {annotation})\n").type_defs[0].fields[0]
        return KediType.from_node(field.type_expr, field.type_annotation).resolve(rt)

    assert resolve('Shaped["rows columns"]').dimensions == "rows columns"
    assert resolve('Shaped["refused"]') is None


def test_a_generic_models_text_reaches_the_executor() -> None:
    source = TYPES_OF_ITS_OWN + f'\n[x: Box["{NOTE}"]] = `boxed(1)`\n= `x.item`\n'

    assert _run(source, executor=ElsewhereExecutor()) == 1
    assert _seen and all(_seen)


@pytest.mark.parametrize("annotation", [repr(NOTE), f"`{NOTE!r}`"])
def test_a_legacy_annotation_that_is_text_reaches_the_executor(annotation: str) -> None:
    rt = compile_program(
        parse_program("= `1`\n"), adapter=MockAdapter(), executor=ElsewhereExecutor()
    )

    assert KediType(annotation).resolve(rt) is int
    assert _seen == [True]


def test_a_legacy_annotation_that_names_no_type_stays_unresolved() -> None:
    rt = compile_program(parse_program("= `1`\n"), adapter=MockAdapter())

    assert KediType("'Missing'").resolve(rt) is None


def test_a_session_keeps_type_text_in_the_executor() -> None:
    session = kedi.interactive(adapter=MockAdapter(), executor=ElsewhereExecutor())
    session.execute(f'@f(x: list["{NOTE}"]) -> `{NOTE}`:\n  = `x[0]`\n')
    session.execute("[y: int] = `f([5])`\n")

    assert session._env["y"] == 5
    assert _seen and all(_seen)
