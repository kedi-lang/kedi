"""Text sessions: ``> session``, ``> send``, ``> interrupt``, ``> loop`` and ``> close`` (#248)."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter.adapters import PydanticAdapter
from kedi.agent_adapter.cancellation import RunCancellation, use_run_cancellation
from kedi.engine import SequentialEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.lang.parser.diagnostics import KediParseError

PROFILE = "> profile: helper:\n  > instructions: Be brief.\n"
DEADLINE = 10


class Model:
    """Replies to each turn with the number of user turns it sees and the turn's text. A turn
    that says "wait" blocks until it is cut short; one that says "boom" fails."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.prompts: list[list[str]] = []

    async def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        users = [
            str(part.content)
            for message in messages
            for part in message.parts
            if getattr(part, "part_kind", "") == "user-prompt"
        ]
        self.prompts.append(users)
        if "wait" in users[-1]:
            self.entered.set()
            await asyncio.sleep(DEADLINE)
        if "boom" in users[-1]:
            raise ValueError("the model failed")
        return ModelResponse(parts=[TextPart(f"reply {len(users)} to {users[-1]}")])

    def adapter(self) -> PydanticAdapter:
        return PydanticAdapter(FunctionModel(self.respond))


def _run(source: str, model: Model, **options: Any) -> Any:
    seen: list[str] = options.pop("seen", [])
    globals_ = {"seen": seen, "model": model, **options.pop("globals", {})}
    return compile_program(
        parse_program(PROFILE + source), agent=model.adapter(), runtime_globals=globals_, **options
    ).run_main()


CONVERSATION = """> session [chat]: helper:
  >> Greet the user.
> loop [event]: `chat`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete" and len(seen) < 4`:
    > send: chat:
      >> Say more.
  > if: `event.kind == "turn_complete" and len(seen) >= 4`:
    > close: chat
> close [result]: chat
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""


@pytest.mark.parametrize("sequential", [False, True], ids=["parallel", "sequential"])
def test_a_session_takes_turns_in_its_own_conversation(sequential: bool) -> None:
    model, seen = Model(), []
    options = {"engine": SequentialEngine()} if sequential else {}
    result = _run(CONVERSATION, model, seen=seen, **options)
    assert result == [
        ("user", "Greet the user."),
        ("model", "reply 1 to Greet the user."),
        ("user", "Say more."),
        ("model", "reply 2 to Say more."),
    ]
    assert seen == [
        "text: reply 1 to Greet the user.",
        "turn_complete",
        "text: reply 2 to Say more.",
        "turn_complete",
    ]
    # The second turn saw the first: the session is a conversation.
    assert model.prompts[-1] == ["Greet the user.", "Say more."]


def test_a_session_keeps_out_of_the_programs_conversation() -> None:
    """With history enabled, a call in the loop body neither waits for the session nor sees
    its turns."""

    model, seen = Model(), []
    source = "> history: enabled\n" + CONVERSATION.replace(
        "    > close: chat\n", "    > close: chat\n    [aside] << Reply to this aside.\n"
    )
    _run(source, model, seen=seen)
    assert model.prompts[-1] == ["Reply to this aside."]


def test_interrupt_cuts_the_running_turn_and_drops_waiting_input() -> None:
    model, seen = Model(), []
    source = """> session [chat]: helper:
  >> Please wait.
`model.entered.wait(10)`
> send: chat:
  >> This waits behind the first turn.
> interrupt: chat:
  >> Answer this instead.
> loop [event]: `chat`:
  `seen.append(str(event))`
  > if: `event.kind == "turn_complete"`:
    > close: chat
> close [result]: chat
= `[turn.text for turn in result.transcript]`
"""
    result = _run(source, model, seen=seen)
    # A turn cut short never enters the session's conversation: the model sees one turn.
    assert seen == ["interrupted", "text: reply 1 to Answer this instead.", "turn_complete"]
    # The transcript keeps what was said, the input cut short included.
    assert result == ["Please wait.", "Answer this instead.", "reply 1 to Answer this instead."]


def test_close_cuts_a_running_turn_short() -> None:
    model, seen = Model(), []
    source = """> session [chat]: helper:
  >> Please wait.
`model.entered.wait(10)`
> close [result]: chat
> loop [event]: `chat`:
  `seen.append(str(event))`
= `[turn.text for turn in result.transcript]`
"""
    assert _run(source, model, seen=seen) == ["Please wait."]
    assert seen == ["interrupted"]


def test_a_failing_turn_is_an_event_and_the_session_stays_open() -> None:
    model, seen = Model(), []
    source = """> session [chat]: helper:
  >> boom
> loop [event]: `chat`:
  `seen.append(str(event))`
  > if: `event.kind == "error"`:
    > send: chat:
      >> Try again.
  > if: `event.kind == "turn_complete"`:
    > close: chat
> close [result]: chat
= `result.text`
"""
    # A failed turn never enters the session's conversation either.
    assert _run(source, model, seen=seen) == "reply 1 to Try again."
    assert seen[0] == "error: ValueError: the model failed"
    assert seen[1:] == ["text: reply 1 to Try again.", "turn_complete"]


def test_a_session_the_program_never_closed_fails_the_program() -> None:
    model = Model()
    with pytest.raises(KediExecutionError, match="Session 'chat' was not closed"):
        _run("> session [chat]: helper:\n  >> Hello.\n= done\n", model)


def test_input_after_close_is_refused() -> None:
    source = (
        "> session [chat]: helper:\n  >> Hello.\n> close: chat\n> send: chat:\n  >> Hi.\n= done\n"
    )
    with pytest.raises(KediExecutionError, match="Session 'chat' is closed"):
        _run(source, Model())


def test_closing_again_gives_the_result_and_a_later_loop_ends_at_once() -> None:
    seen: list[str] = []
    source = """> session [chat]: helper:
  >> Hello.
> loop [event]: `chat`:
  `seen.append(event.kind)`
  > if: `event.kind == "turn_complete"`:
    > close: chat
> loop [event]: `chat`:
  `seen.append("again")`
> close [result]: chat
= `result.text`
"""
    assert _run(source, Model(), seen=seen) == "reply 1 to Hello."
    assert seen == ["text", "turn_complete"]


@pytest.mark.parametrize("running", [True, False], ids=["turn-running", "idle"])
def test_an_interrupted_program_ends_its_session(running: bool) -> None:
    """The program is interrupted while a turn runs, or while its loop waits on an idle
    session: the run ends, and the session with it."""

    model = Model()
    opening = "Please wait." if running else "Hello."
    source = f"""> session [chat]: helper:
  >> {opening}
> loop [event]: `chat`:
  `seen.append(event.kind)`
> close: chat
= done
"""
    cancellation = RunCancellation()
    seen: list[str] = []
    outcome: dict[str, BaseException] = {}

    def run() -> None:
        with use_run_cancellation(cancellation):
            try:
                _run(source, model, seen=seen)
            except BaseException as exc:  # noqa: BLE001 - the test inspects it.
                outcome["error"] = exc

    worker = threading.Thread(target=run)
    worker.start()
    if running:
        assert model.entered.wait(DEADLINE)
    else:
        deadline = threading.Event()
        for _ in range(200):
            if seen == ["text", "turn_complete"]:
                break
            deadline.wait(0.05)
        assert seen == ["text", "turn_complete"]
        # The loop waits on the idle session for a while before the interruption.
        deadline.wait(0.3)
    cancellation.cancel()
    worker.join(DEADLINE)
    assert not worker.is_alive()
    assert "interrupted" in str(outcome["error"])


def test_session_input_takes_references_but_no_captures() -> None:
    parse_program("[x] = a\n> session [chat]: helper:\n  >> Hi <<x>>.\n> close: chat\n")
    with pytest.raises(KediParseError, match="cannot declare output captures"):
        parse_program("[x] = a\n> session [chat]: helper:\n  >> Hi [name].\n= done\n")


def test_session_and_close_stay_usable_as_names() -> None:
    source = "[session] = live\n[close] = soon\n= <session> <close>\n"
    assert compile_program(parse_program(source)).run_main() == "live soon"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("> session [chat]: nobody:\n  >> Hi.\n= done\n", "> session names no profile 'nobody'"),
        ("[chat] = text\n> close: chat\n= done\n", "> close expects a session, got str"),
        ("[chat] = text\n> send: chat:\n  >> Hi.\n= done\n", "a subagent task or a session"),
    ],
)
def test_session_statements_name_a_session(source: str, message: str) -> None:
    with pytest.raises(KediExecutionError, match=message):
        _run(source, Model())


def test_a_session_runs_in_an_interactive_fragment() -> None:
    import contextlib
    import io

    import kedi

    model = Model()
    session = kedi.interactive(agent=model.adapter())
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            session.execute(
                PROFILE
                + "> session [chat]: helper:\n  >> Hello.\n"
                + "> loop [event]: `chat`:\n  > show: <`event.kind`>\n"
                + '  > if: `event.kind == "turn_complete"`:\n    > close: chat\n'
                + "> close [result]: chat\n> show: <`result.text`>\n"
            )
    finally:
        session.close()
    assert out.getvalue() == "text\nturn_complete\nreply 1 to Hello.\n"


def test_interrupt_in_the_sequential_engine_is_the_next_turn() -> None:
    """Each turn has ended where its input was given, so there is nothing to cut short."""

    seen: list[str] = []
    source = """> session [chat]: helper:
  >> Hello.
> interrupt: chat:
  >> Answer this instead.
> loop [event]: `chat`:
  `seen.append(str(event))`
  > if: `len(seen) == 4`:
    > close: chat
> close [result]: chat
= `result.text`
"""
    result = _run(source, Model(), seen=seen, engine=SequentialEngine())
    assert result == "reply 2 to Answer this instead."
    assert seen == [
        "text: reply 1 to Hello.",
        "turn_complete",
        "text: reply 2 to Answer this instead.",
        "turn_complete",
    ]


def test_a_procedure_opens_and_closes_its_own_session() -> None:
    source = """@talk() -> str:
  > session [chat]: helper:
    >> Hello.
  > loop [event]: `chat`:
    > if: `event.kind == "turn_complete"`:
      > close: chat
  > close [result]: chat
  = `result.text`
= <talk()>
"""
    assert _run(source, Model()) == "reply 1 to Hello."


# ---------------------------------------------------------------- the editor

EDITOR = (
    PROFILE
    + "@talk() -> str:\n"
    + "  > session [chat]: helper:\n    >> Hello.\n"
    + "  > loop [event]: `chat`:\n    `print(event.kind)`\n    > close: chat\n"
    + "  > close [result]: chat\n  = `result.text`\n"
    + "> session [talk_now]: helper:\n  >> Hi.\n> close [ended]: talk_now\n= <talk()>\n"
)


def test_python_reads_a_session_its_events_and_its_result() -> None:
    from kedi.lsp.python_virtual.document import compute_python_virtual_document

    document = compute_python_virtual_document(EDITOR, "session.kedi")
    text = document["text"] if isinstance(document, dict) else document.text
    assert "chat: __kedi_Session = cast(__kedi_Session, _kedi_placeholder())" in text
    assert "cast(Iterable[__kedi_SessionEvent], (" in text
    assert "result: __kedi_SessionResult = __kedi_close(chat)" in text
    assert "    __kedi_close(chat)" in text
    assert "talk_now: __kedi_Session" in text
    assert "ended: __kedi_SessionResult = __kedi_close(talk_now)" in text


def test_the_editor_resolves_a_sessions_names() -> None:
    from lsprotocol import types as lsp

    from kedi.lsp.features import diagnostics as lsp_diagnostics
    from kedi.lsp.features.navigation import compute_definition
    from tests.lsp_helpers import position_of, references_at

    assert lsp_diagnostics.compute_diagnostics(EDITOR, "session.kedi") == []
    uri = "file:///session.kedi"
    # The profile a session names and the sessions `> close` names; names inside backticks
    # are Python's, which pyright resolves.
    for needle, occurrence, line in (("helper", 2, 0), ("chat", 3, 3), ("talk_now", 2, 10)):
        location = compute_definition(
            EDITOR, uri, "session.kedi", position_of(EDITOR, needle, occurrence=occurrence)
        )
        assert isinstance(location, lsp.Location)
        assert location.range.start.line == line, needle
    # The profile's references include the sessions that name it.
    lines = {
        ref.range.start.line for ref in references_at(EDITOR, uri, "session.kedi", "helper", True)
    }
    assert lines == {0, 3, 10}


def test_the_editor_completes_and_checks_sessions() -> None:
    from kedi.lsp.features import diagnostics as lsp_diagnostics
    from kedi.lsp.features.completion import compute_completion
    from tests.lsp_helpers import position_of

    def labels(source: str, needle: str) -> set[str]:
        position = position_of(source, needle)
        position.character += len(needle)
        items = compute_completion(source, "s.kedi", position, explicit=True)
        return {item.label for item in items}

    head = PROFILE + "> profile: other:\n  > instructions: Be terse.\n"
    head += "> task [job]: helper:\n  >> Work.\n> session [chat]: helper:\n  >> Hi.\n"
    assert labels(head + "> session [b]: oth\n", "> session [b]: oth") == {"helper", "other"}
    assert labels(head + "> close: c\n", "> close: c") == {"chat"}
    assert labels(head + "> await: j\n", "> await: j") == {"job"}
    assert labels(head + "> send: c\n", "> send: c") == {"chat", "job"}
    assert labels(head + "> interrupt: c\n", "> interrupt: c") == {"chat", "job"}
    assert {"session", "close"} <= labels(head + "> s\n", "> s")
    assert {"chat", "job"} <= labels(head + "= <ch\n", "= <ch")
    assert "res" in labels(head + "> close [res]: chat\n= <re\n", "= <re")

    diagnostics = lsp_diagnostics.compute_diagnostics(
        "> session [chat]: nobody:\n  >> Hi.\n> close: chat\n= done\n", "s.kedi"
    )
    assert [(d.code, d.message) for d in diagnostics] == [
        ("K-SESSION-PROFILE", "Unknown profile 'nobody'.")
    ]


def test_a_session_opens_with_an_imported_profile(tmp_path: Any) -> None:
    from kedi.lsp.features import diagnostics as lsp_diagnostics

    (tmp_path / "helper.kedi").write_text(PROFILE + "> export:\n  helper\n", encoding="utf-8")
    main = tmp_path / "main.kedi"
    source = "> import: helper\n> session [chat]: helper:\n  >> Hello.\n"
    source += '> loop [event]: `chat`:\n  > if: `event.kind == "turn_complete"`:\n'
    source += "    > close: chat\n> close [result]: chat\n= `result.text`\n"
    main.write_text(source, encoding="utf-8")
    assert lsp_diagnostics.compute_diagnostics(source, str(main)) == []
    program = compile_program(parse_program(source, source_path=str(main)), agent=Model().adapter())
    assert program.run_main() == "reply 1 to Hello."


def test_a_session_runs_on_langchain() -> None:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    from kedi.agent_adapter.adapters import LangChainAdapter

    seen_turns: list[int] = []

    class ChatModel(FakeMessagesListChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            seen_turns.append(sum(message.type == "human" for message in messages))
            return super()._generate(messages, *args, **kwargs)

    model = ChatModel(responses=[AIMessage("first"), AIMessage("second")])
    program = compile_program(
        parse_program(PROFILE + CONVERSATION),
        agent=LangChainAdapter(model),
        runtime_globals={"seen": []},
    )
    assert program.run_main() == [
        ("user", "Greet the user."),
        ("model", "first"),
        ("user", "Say more."),
        ("model", "second"),
    ]
    # The second turn carried the first.
    assert seen_turns == [1, 2]


def test_an_adapter_without_conversations_cannot_hold_a_session() -> None:
    import dataclasses

    from kedi.lsp.features import diagnostics as lsp_diagnostics

    class Stateless(PydanticAdapter):
        capabilities = dataclasses.replace(
            PydanticAdapter.capabilities, supports_stateful_history=False
        )

    source = PROFILE + "> session [chat]: helper:\n  >> Hi.\n> close: chat\n= done\n"
    program = compile_program(
        parse_program(source), agent=Stateless(FunctionModel(Model().respond))
    )
    with pytest.raises(KediExecutionError, match="cannot hold a session"):
        program.run_main()

    remote = "> profile: remote:\n  > agent: acp\n> session [chat]: remote:\n  >> Hi.\n"
    remote += "> close: chat\n= done\n"
    codes = [d.code for d in lsp_diagnostics.compute_diagnostics(remote, "s.kedi")]
    assert "K-ADAPTER-CAPABILITY" in codes


def test_a_text_session_attaches_referenced_media_to_its_turn() -> None:
    from pydantic_ai.messages import BinaryContent, UserPromptPart

    from kedi.media import Image

    attached: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for message in messages:
            for part in message.parts:
                if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
                    attached.extend(
                        item.media_type for item in part.content if isinstance(item, BinaryContent)
                    )
        return ModelResponse(parts=[TextPart("A small square.")])

    photo = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")
    source = (
        PROFILE
        + """> session [chat]: helper:
  >> Describe <<photo>>.
> loop [event]: `chat`:
  > if: `event.kind == "turn_complete"`:
    > close: chat
> close [result]: chat
= `[(turn.speaker, turn.text) for turn in result.transcript]`
"""
    )
    program = compile_program(
        parse_program(source),
        agent=PydanticAdapter(FunctionModel(respond)),
        runtime_globals={"photo": photo},
    )
    assert program.run_main() == [("user", "Describe <<photo>>."), ("model", "A small square.")]
    assert attached == ["image/png"]


def test_a_subagent_tasks_send_takes_no_references() -> None:
    source = "[x] = a\n[job] = text\n> send: job:\n  >> Look at <<x>>.\n= done\n"
    with pytest.raises(KediExecutionError, match="subagent task takes text"):
        _run(source, Model())


def test_a_text_session_attaches_a_streams_value() -> None:
    from concurrent.futures import Future

    from kedi.media import Image
    from kedi.realtime.streams import KediStream, StreamBuffer

    buffer = StreamBuffer()
    buffer.end()
    ended: Future[Any] = Future()
    ended.set_result({"picture": Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")})
    picture = KediStream(ended, "picture", buffer, "audio")
    source = PROFILE + "> session [chat]: helper:\n  >> See <<picture>>.\n"
    source += "> loop [event]: `chat`:\n  > close: chat\n"
    source += "> close [result]: chat\n= `[turn.text for turn in result.transcript]`\n"
    program = compile_program(
        parse_program(source), agent=Model().adapter(), runtime_globals={"picture": picture}
    )
    said, answer = program.run_main()
    assert said == "See <<picture>>."
    # The stream's value went to the model as an attachment.
    assert "BinaryImage" in answer and "See picture." in answer


def test_renaming_a_session_reaches_its_close() -> None:
    from tests.lsp_helpers import references_at

    lines = {
        ref.range.start.line
        for ref in references_at(EDITOR, "file:///s.kedi", "s.kedi", "chat", True)
    }
    assert lines == {3, 5, 7, 8}


def test_a_text_sessions_failed_stream_is_an_error_event() -> None:
    from concurrent.futures import Future

    from kedi.realtime.streams import KediStream, StreamBuffer

    buffer = StreamBuffer()
    buffer.end()
    ended: Future[Any] = Future()
    ended.set_exception(OSError("recording failed"))
    picture = KediStream(ended, "picture", buffer, "audio")
    seen: list[str] = []
    source = PROFILE + "> session [chat]: helper:\n  >> See <<picture>>.\n"
    source += "> loop [event]: `chat`:\n  `seen.append(str(event))`\n  > close: chat\n= done\n"
    program = compile_program(
        parse_program(source),
        agent=Model().adapter(),
        runtime_globals={"picture": picture, "seen": seen},
    )
    assert program.run_main() == "done"
    assert seen[0].startswith("error:") and "recording failed" in seen[0]
