from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

import kedi
from kedi._interactive import persistence as persistence_module
from kedi.agent_adapter import ConversationState
from kedi.errors import KediExecutionError
from kedi.executors.base import Executor
from kedi.lang.compiler.program_compiler import ProgramCompiler
from kedi.lang.parser import parse_program
from tests.interactive_helpers import inspect_fragment
from tests.mock_adapter import MockAdapter


def test_interactive_session_persists_native_values_without_replay() -> None:
    calls: list[str] = []

    def record(value: str) -> None:
        calls.append(value)

    with kedi.interactive(env={"record": record}) as session:
        assert session.execute("`record('first')`\n[value: int] = `40`") is None
        assert inspect_fragment(session, "[inspection_value: Any] = `value + 2`") == 42

    assert calls == ["first"]


def test_interactive_session_persists_map_aggregate_without_iteration_locals() -> None:
    with kedi.interactive() as session:
        session.execute("[results: list] = `[]`")
        session.execute(
            "> loop [item]: `[1, 2, 3]`:\n"
            "  [scaled: int] = `item * 11`\n"
            "> map:\n"
            "  `results.append((item, scaled))`\n"
        )

        assert inspect_fragment(session, "[inspection_value: Any] = `sorted(results)`") == [
            (1, 11),
            (2, 22),
            (3, 33),
        ]
        with pytest.raises(KediExecutionError, match="item"):
            inspect_fragment(session, "[inspection_value: Any] = `item`")
        with pytest.raises(KediExecutionError, match="scaled"):
            inspect_fragment(session, "[inspection_value: Any] = `scaled`")


def test_interactive_session_procedure_reads_latest_global_value() -> None:
    with kedi.interactive() as session:
        session.execute(
            """
[value: int] = `1`

@read_value() -> int:
  = `value`
""".strip()
        )
        session.execute("[value: int] = `2`")

        assert inspect_fragment(session, "[inspection_value: Any] = `read_value()`") == 2


def test_interactive_session_preludes_share_live_python_globals() -> None:
    with kedi.interactive() as session:
        session.execute(
            """
```
value = 1

def read_value():
    return value
```
""".strip()
        )
        session.execute("```\nvalue = 2\n```")

        assert inspect_fragment(session, "[inspection_value: Any] = `read_value()`") == 2


def test_interactive_session_preserves_types_across_fragments() -> None:
    with kedi.interactive() as session:
        session.execute("~Person(name: str, age: int)")
        person = cast(
            Any, inspect_fragment(session, '[inspection_value: Any] = `Person(name="Ada", age=42)`')
        )

    assert person.name == "Ada"
    assert person.age == 42


def test_interactive_session_preserves_profile_selection_across_fragments() -> None:
    adapter = MockAdapter()
    with kedi.interactive(agent=adapter) as session:
        session.execute(
            """
> profile: retained:
    > model: retained-model
""".strip()
        )
        session.execute("> use: retained")

        assert (
            inspect_fragment(
                session, ">> The result is [answer].\n[inspection_value: str] = `answer`"
            )
            == "answer-value"
        )

    assert adapter.model_calls == ["retained-model"]


def test_interactive_session_preserves_direct_model_selection_across_fragments() -> None:
    adapter = MockAdapter()
    with kedi.interactive(agent=adapter) as session:
        session.execute("> model: retained-model")

        assert (
            inspect_fragment(
                session, ">> The result is [answer].\n[inspection_value: str] = `answer`"
            )
            == "answer-value"
        )

    assert adapter.model_calls == ["retained-model"]


def test_interactive_session_keeps_prior_state_after_failure() -> None:
    with kedi.interactive() as session:
        with pytest.raises(KediExecutionError, match="division by zero"):
            inspect_fragment(session, "[saved: int] = `7`\n[inspection_value: Any] = `1 / 0`")

        assert inspect_fragment(session, "[inspection_value: Any] = `saved`") == 7


def test_interactive_session_traceback_retains_defining_fragment() -> None:
    with kedi.interactive() as session:
        session.execute(
            """
@explode() -> int:
  = `1 / 0`
""".strip()
        )

        with pytest.raises(KediExecutionError) as info:
            inspect_fragment(session, "[inspection_value: Any] = `explode()`")

    rendered = str(info.value)
    assert 'File "<interactive:1>", line 2' in rendered
    assert 'File "<interactive:2>", line 1' in rendered


def test_interactive_session_resolves_relative_import_once(tmp_path: Path) -> None:
    calls = 0

    def mark() -> int:
        nonlocal calls
        calls += 1
        return calls

    (tmp_path / "helper.kedi").write_text(
        "[imported_value: int] = `mark()`\n\n> export:\n  imported_value\n",
        encoding="utf-8",
    )

    with kedi.interactive(cwd=tmp_path, env={"mark": mark}) as session:
        assert (
            inspect_fragment(
                session, "> import: helper\n[inspection_value: Any] = `imported_value`"
            )
            == 1
        )
        assert (
            inspect_fragment(
                session, "> import: helper\n[inspection_value: Any] = `imported_value`"
            )
            == 1
        )

    assert calls == 1


def test_interactive_session_resolves_import_relative_to_explicit_source_name(
    tmp_path: Path,
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "helper.kedi").write_text(
        "[answer: int] = `42`\n\n> export:\n  answer\n",
        encoding="utf-8",
    )

    with kedi.interactive(cwd=tmp_path / "elsewhere") as session:
        result = inspect_fragment(
            session,
            "> import: helper\n[inspection_value: Any] = `answer`",
            source_name=str(package / "cell.kedi"),
        )

    assert result == 42


def test_interactive_session_uses_active_python_api_context() -> None:
    with kedi.context(env={"base": 40}):
        with kedi.interactive(env={"increment": 2}) as session:
            assert inspect_fragment(session, "[inspection_value: Any] = `base + increment`") == 42


def test_interactive_session_accepts_supplied_conversation_and_parallel_engine() -> None:
    conversation = ConversationState()
    session = kedi.interactive(
        conversation=conversation,
        parallel=True,
        max_workers=1,
    )
    try:
        assert inspect_fragment(session, "[inspection_value: Any] = `42`") == 42
        assert session._compiler.rt._engine.parallel is True
    finally:
        session.close()
        conversation.close()


def test_interactive_sessions_are_isolated() -> None:
    first = kedi.interactive()
    second = kedi.interactive()
    try:
        first.execute("[value: int] = `1`")
        second.execute("[value: int] = `2`")

        assert inspect_fragment(first, "[inspection_value: Any] = `value`") == 1
        assert inspect_fragment(second, "[inspection_value: Any] = `value`") == 2
    finally:
        first.close()
        second.close()


def test_interactive_session_rejects_reentry_and_execution_after_close() -> None:
    session: kedi.InteractiveSession

    def reenter() -> Any:
        return inspect_fragment(session, "[inspection_value: Any] = `1`")

    session = kedi.interactive(env={"reenter": reenter})
    with pytest.raises(KediExecutionError, match="already executing"):
        session.execute("`reenter()`")

    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        inspect_fragment(session, "[inspection_value: Any] = `1`")
    with pytest.raises(RuntimeError, match="closed"):
        session.__enter__()


def test_interactive_session_reuses_source_name_after_parse_error() -> None:
    # 5.14: a parse error must not burn the source_name; the same name can
    # be used again for a valid fragment.
    from kedi.lang.parser import KediParseError

    with kedi.interactive() as session:
        with pytest.raises(KediParseError):
            session.execute("@f(:\n", source_name="cell-1")
        session.execute("[v: int] = `1`", source_name="cell-1")
        assert inspect_fragment(session, "[inspection_value: int] = `v`", source_name="cell-2") == 1


def test_interactive_session_rejects_duplicate_sources_and_close_while_executing() -> None:
    session = kedi.interactive()
    try:
        assert (
            inspect_fragment(session, "[inspection_value: Any] = `1`", source_name="cell.kedi") == 1
        )
        with pytest.raises(ValueError, match="already used"):
            inspect_fragment(session, "[inspection_value: Any] = `2`", source_name="cell.kedi")

        session._execute_lock.acquire()
        try:
            with pytest.raises(RuntimeError, match="while it is executing"):
                session.close()
        finally:
            session._execute_lock.release()
    finally:
        session.close()


def test_interactive_session_rejects_executor_without_incremental_prelude_support() -> None:
    class NonIncrementalExecutor:
        def set_debug_exporter(self, _exporter: object) -> None:
            pass

    with kedi.interactive(executor=cast(Executor, NonIncrementalExecutor())) as session:
        with pytest.raises(TypeError, match="does not support incremental preludes"):
            session.execute("```\nvalue = 1\n```")


def test_fragment_preparation_tolerates_missing_source_map(tmp_path: Path) -> None:
    compiler = ProgramCompiler(None)
    compiler.initialize_fragments()

    prepared = compiler.prepare_fragment(
        parse_program("> show: `42`"),
        import_source_path=tmp_path / "cell.kedi",
    )

    assert prepared.program.source_map is None


@pytest.mark.parametrize(
    "source, expected",
    [
        ("> export:\n  value", "export directives"),
        ("@test: target:\n  > case: basic:\n    `assert True`", "validation suites"),
    ],
)
def test_interactive_session_rejects_non_incremental_constructs(
    source: str,
    expected: str,
) -> None:
    with kedi.interactive() as session:
        with pytest.raises(ValueError, match=expected):
            session.execute(source)


def test_interactive_session_rejects_package_metadata_after_parsing() -> None:
    with kedi.interactive() as session:
        with pytest.raises(ValueError, match="package metadata"):
            session.execute(
                "> package: demo:\n  version: 1.0",
                source_name="package.kedi",
            )


def test_validation_error_leaves_session_dumpable(tmp_path: Path) -> None:
    snapshot = tmp_path / "session.kedi"
    with kedi.interactive() as session:
        session.execute("[x] = one")
        with pytest.raises(ValueError, match="Interactive root returns"):
            session.execute("= <x>", source_name="cell")
        session.execute("[y] = two", source_name="cell")
        session.dump(snapshot)
    with kedi.load_session(snapshot) as restored:
        assert (restored.value("x"), restored.value("y")) == ("one", "two")


def test_partial_fragment_preparation_still_blocks_dump(tmp_path: Path) -> None:
    with kedi.interactive(cwd=tmp_path) as session:
        with pytest.raises(KediExecutionError, match="missing_module"):
            session.execute("> import: missing_module")
        with pytest.raises(kedi.SessionDumpError, match="failed during preparation"):
            session.dump(tmp_path / "session.kedi")


def test_interactive_session_dump_load_restores_values_types_and_procedures_without_replay(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "marker.txt"
    snapshot = tmp_path / "session.kedi-state"
    source = f"""
`with open({str(marker)!r}, "a") as stream: stream.write("executed\\n"); del stream`
~Person(name: str, age: int)

@double(value: int) -> int:
  = `value * 2`

[value: int] = `20`
[person: Person] = `Person(name="Ada", age=2)`
[data: dict[str, list[int]]] = `{{"items": [1, 2, 3]}}`
""".strip()

    with kedi.interactive() as session:
        session.execute(source, source_name="setup.kedi")
        assert session.dump(snapshot) == snapshot

    with kedi.InteractiveSession.load(snapshot) as restored:
        assert (
            inspect_fragment(restored, "[inspection_value: Any] = `double(value) + person.age`")
            == 42
        )
        assert inspect_fragment(restored, '[inspection_value: Any] = `data["items"]`') == [1, 2, 3]

    assert marker.read_text(encoding="utf-8") == "executed\n"


def test_interactive_session_dump_load_preserves_active_profile(tmp_path: Path) -> None:
    snapshot = tmp_path / "profile.kedi-state"
    with kedi.interactive(agent=MockAdapter()) as session:
        session.execute("> model: retained-model")
        session.dump(snapshot)

    adapter = MockAdapter()
    with kedi.InteractiveSession.load(snapshot, adapter=adapter) as restored:
        assert (
            inspect_fragment(
                restored, ">> The result is [answer].\n[inspection_value: str] = `answer`"
            )
            == "answer-value"
        )

    assert adapter.model_calls == ["retained-model"]


def test_public_session_factories_round_trip_with_custom_session_type(
    tmp_path: Path,
) -> None:
    class CustomInteractiveSession(kedi.InteractiveSession):
        pass

    snapshot = tmp_path / "public-api.kedi-state"
    with kedi.interactive() as session:
        session.execute("[value: int] = `42`")
        assert kedi.dump_session(session, snapshot) == snapshot

    with kedi.load_session(
        snapshot,
        session_type=CustomInteractiveSession,
    ) as restored:
        assert type(restored) is CustomInteractiveSession
        assert inspect_fragment(restored, "[inspection_value: Any] = `value`") == 42

    load = cast(Any, kedi.load_session)
    with pytest.raises(TypeError, match="positional"):
        load(snapshot, CustomInteractiveSession)


def test_interactive_session_dump_preserves_state_committed_before_execution_failure(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "failed-fragment.kedi-state"
    with kedi.interactive() as session:
        with pytest.raises(KediExecutionError, match="division by zero"):
            inspect_fragment(session, "[saved: int] = `7`\n[inspection_value: Any] = `1 / 0`")
        session.dump(snapshot)

    with kedi.InteractiveSession.load(snapshot) as restored:
        assert inspect_fragment(restored, "[inspection_value: Any] = `saved`") == 7


def test_interactive_session_dump_rejects_all_unsupported_state_atomically(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "existing.kedi-state"
    snapshot.write_text("previous", encoding="utf-8")
    shared: list[int] = []

    with kedi.interactive(
        env={"callback": lambda: None, "left": shared, "right": shared}
    ) as session:
        assert session._conversation_state is not None
        session._conversation_state.record_exchange("hello", "world")
        # Turns are portable; a native lane of an adapter without durable history is not.
        session._conversation_state._adapter_states["codex"] = {"thread_id": "t-1"}
        with pytest.raises(kedi.SessionDumpError) as info:
            session.dump(snapshot)

    rendered = str(info.value)
    assert "environment['callback']" in rendered
    assert "shared or cyclic object" in rendered
    assert "adapter-native continuation state for 'codex'" in rendered
    assert snapshot.read_text(encoding="utf-8") == "previous"
    assert not tuple(tmp_path.glob(".existing.kedi-state.*.tmp"))


@pytest.mark.parametrize(
    "source, expected",
    [
        ("```\nvalue = 1\n```", "inline Python prelude"),
        ("> import: helper", "imports modules"),
        ("~Value(count: int = `1`)", "executable defaults"),
    ],
)
def test_interactive_session_dump_rejects_fragments_that_require_reexecution(
    tmp_path: Path,
    source: str,
    expected: str,
) -> None:
    if source.startswith("> import"):
        (tmp_path / "helper.kedi").write_text(
            "[answer: int] = `42`\n\n> export:\n  answer\n",
            encoding="utf-8",
        )
    with kedi.interactive(cwd=tmp_path) as session:
        session.execute(source)
        with pytest.raises(kedi.SessionDumpError, match=expected):
            session.dump(tmp_path / "rejected.kedi-state")


@pytest.mark.parametrize(
    ("source", "restored"),
    [
        ("> import: filesystem", {"read_text_file", "filesystem", "readonlyfs"}),
        ("> import: filesystem:\n  read_text_file", {"read_text_file"}),
        ("> import: media", {"image", "Image"}),
    ],
)
def test_interactive_session_snapshot_replays_bundled_module_imports(
    tmp_path: Path, source: str, restored: set[str]
) -> None:
    snapshot = tmp_path / "session.kedi-state"
    with kedi.interactive(cwd=tmp_path) as session:
        session.execute(source)
        session.execute("[value: int] = `42`")
        session.dump(snapshot)

    with kedi.InteractiveSession.load(snapshot) as loaded:
        runtime = loaded._compiler.rt
        names = {
            *runtime._procedures,
            *runtime._profile_registry,
            *runtime._type_env_stack[0],
            *loaded._env,
        }
        assert restored <= names
        assert loaded._env["value"] == 42
        loaded.dump(tmp_path / "again.kedi-state")


def test_interactive_session_snapshot_keeps_a_rebound_bundled_import_name(tmp_path: Path) -> None:
    snapshot = tmp_path / "session.kedi-state"
    with kedi.interactive(cwd=tmp_path) as session:
        session.execute("> import: media")
        session.execute('[Video: str] = `"not the type"`')
        session.dump(snapshot)

    with kedi.InteractiveSession.load(snapshot) as loaded:
        assert loaded._env["Video"] == "not the type"
        assert loaded._env["Image"] is loaded._compiler.rt._import_env["Image"]


def test_interactive_session_load_rejects_modified_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "session.kedi-state"
    with kedi.interactive() as session:
        session.execute("[value: int] = `42`")
        session.dump(snapshot)

    document = json.loads(snapshot.read_text(encoding="utf-8"))
    document["payload"]["cell_number"] = 999
    snapshot.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(kedi.SessionLoadError, match="integrity check"):
        kedi.InteractiveSession.load(snapshot)


def test_interactive_session_dump_publish_is_atomic_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "session.kedi-state"
    snapshot.write_text("previous", encoding="utf-8")

    def fail_replace(_source: Path, _destination: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(persistence_module.os, "replace", fail_replace)
    with kedi.interactive() as session:
        session.execute("[value: int] = `42`")
        with pytest.raises(OSError, match="replace failed"):
            session.dump(snapshot)

    assert snapshot.read_text(encoding="utf-8") == "previous"
    assert not tuple(tmp_path.glob(".session.kedi-state.*.tmp"))


def test_interactive_session_dump_rejects_execution_and_closed_session(tmp_path: Path) -> None:
    session = kedi.interactive()
    session._execute_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match="while it is executing"):
            session.dump(tmp_path / "busy.kedi-state")
    finally:
        session._execute_lock.release()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.dump(tmp_path / "closed.kedi-state")


def test_interactive_session_value_reads_a_top_level_binding() -> None:
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter.adapters import PydanticAdapter

    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"total": 80})])

    with kedi.interactive(agent=PydanticAdapter(FunctionModel(respond))) as session:
        session.execute(">> The total is [total: int].")
        session.execute("[double: int] = `total * 2`")
        # A capture is resolved, not returned as a promise.
        assert session.value("total") == 80
        assert type(session.value("total")) is int
        assert session.value("double") == 160
        with pytest.raises(KeyError):
            session.value("missing")
        # A fragment still executing on another thread holds the session.
        session._execute_lock.acquire()
        try:
            with pytest.raises(RuntimeError, match="while it is executing"):
                session.value("total")
        finally:
            session._execute_lock.release()
    with pytest.raises(RuntimeError, match="closed"):
        session.value("total")


def _tools_given_to(fragments: list[str], *, dump: str | None, tmp_path: Path) -> list[str]:
    """The tool names the model gets for `ask('hi')` after ``fragments``, as separate cells."""
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    from kedi.agent_adapter.adapters import PydanticAdapter

    seen: list[list[str]] = []

    def respond(_messages: Any, info: Any) -> ModelResponse:
        seen.append(sorted(tool.name for tool in info.function_tools))
        return ModelResponse(parts=[TextPart("ok")])

    def adapter() -> PydanticAdapter:
        return PydanticAdapter(FunctionModel(respond))

    with kedi.InteractiveSession(agent=adapter()) as session:
        for fragment in fragments:
            session.execute(fragment)
        if dump is None:
            session.execute("[reply: str] = `ask('hi')`")
            assert session.value("reply") == "ok"
        else:
            path = session.dump(tmp_path / "session.state", format=dump)
    if dump is not None:
        with kedi.load_session(path, trusted=True, agent=adapter()) as restored:
            restored.execute("[reply: str] = `ask('hi')`")
            assert restored.value("reply") == "ok"
    return seen[0]


_DIRECTIVES = "> artifacts:\n    enabled: false\n> codemode: enabled\n"
_ASK = "@ask(prompt: str) -> str:\n  [answer] << <prompt>\n  = <answer>\n"
_CODEMODE_TOOLS = ["execute_code", "get_tool_schema", "search_tools"]


@pytest.mark.parametrize("dump", [None, "portable", "python"])
def test_a_procedure_of_a_later_cell_is_defined_under_the_earlier_cells_directives(
    tmp_path: Path, dump: str | None
) -> None:
    """As at that point of a file (#345), and still after the session is restored."""
    later_cell = _tools_given_to([_DIRECTIVES, _ASK], dump=dump, tmp_path=tmp_path)
    same_cell = _tools_given_to([_DIRECTIVES + "\n" + _ASK], dump=dump, tmp_path=tmp_path)
    assert later_cell == same_cell == _CODEMODE_TOOLS


def test_a_procedure_is_not_defined_under_directives_of_later_cells(tmp_path: Path) -> None:
    tools = _tools_given_to([_ASK, _DIRECTIVES], dump=None, tmp_path=tmp_path)
    assert "execute_code" not in tools
    # The default profile: artifacts are on, so the model gets the artifact tools.
    assert "read_artifact" in tools


def test_a_cell_adds_its_own_directives_to_the_earlier_cells(tmp_path: Path) -> None:
    fragments = ["> artifacts:\n    enabled: false\n", "> codemode: enabled\n\n" + _ASK]
    assert _tools_given_to(fragments, dump="portable", tmp_path=tmp_path) == _CODEMODE_TOOLS
