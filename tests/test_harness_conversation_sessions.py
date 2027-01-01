"""Every turn of a conversation continues one harness session (#462).

A Claude session has one system prompt, and a Codex thread one set of developer instructions.
A typed turn carried Kedi's template instructions there and a text turn did not, so each switch
between them started a new session that had seen nothing, and the program went on with wrong
values. Code mode's submit instructions did the same.
"""

from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from kedi.agent_adapter import ClaudeAdapter, CodexAdapter
from kedi.agent_adapter.adapters.claude.messages import (
    _claude_query_cost,
    _claude_session_cost_before,
    _claude_session_state,
)
from kedi.agent_adapter.adapters.codex.app_server import CodexAppServerClient, CodexTurnResult
from kedi.agent_adapter.codemode.submissions import SUBMIT_INSTRUCTIONS
from kedi.agent_adapter.invocation import InvocationUsage, observe_invocations
from kedi.agent_adapter.request import (
    AgentRunRequest,
    ConversationCoordinates,
    InstructionPart,
    PromptDraft,
    RunMetadata,
)
from kedi.agent_adapter.request.lowering import lower_request_sync
from kedi.engine import SequentialEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program

MIXED_TURNS = """> history: enabled
[ack] << The codeword is HERON. Reply with the single word: noted
>> The colour is teal. The number of facts so far is [count: int].
[word] << What is the codeword? Reply with the word only.
>> The codeword from the first turn is [codeword: str].
= <codeword>
"""
TEMPLATE = InstructionPart(identity="template.instructions", source="runtime", content="<T/>")
PROFILE = InstructionPart(identity="profile.instructions", source="profile", content="Be brief.")


@pytest.fixture
def queries(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """A stand-in for the Claude Agent SDK: each query's options, prompt and session."""

    seen: list[dict[str, Any]] = []

    class Options:
        resume = cwd = system_prompt = None
        env: dict[str, str] = {}

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            vars(self).update(kwargs)

    class HookMatcher:
        def __init__(self, *, matcher: str | None = None, hooks: list[Any] | None = None) -> None:
            self.matcher = matcher
            self.hooks = hooks or []

    @dataclass
    class ResultMessage:
        session_id: str
        structured_output: Any = None
        result: str = "noted"
        is_error: bool = False
        num_turns: int = 1
        usage: Any = None
        # As Claude Code reports it: the session's cost so far, not this query's.
        total_cost_usd: float | None = None

    @dataclass
    class Block:
        text: str = ""

    @dataclass
    class SystemMessage:
        subtype: str

    def value(schema: dict[str, Any]) -> Any:
        if schema.get("type") == "object":
            return {name: value(sub) for name, sub in schema.get("properties", {}).items()}
        return 1 if schema.get("type") == "integer" else "noted"

    async def query(*, prompt: str, options: Options) -> Any:
        resumed = options.kwargs.get("resume")
        session = resumed or f"session-{sum(item['resume'] is None for item in seen) + 1}"
        seen.append(
            {
                "prompt": prompt,
                "resume": resumed,
                "session": session,
                "system": options.kwargs.get("system_prompt"),
                "effort": options.kwargs.get("effort"),
                "tools": options.kwargs.get("allowed_tools", []),
            }
        )
        fmt = options.kwargs.get("output_format")
        if "Compact" in prompt:
            yield SystemMessage("compact_boundary")
        yield ResultMessage(
            session_id=session,
            structured_output=None if fmt is None else value(fmt["schema"]),
            usage={"input_tokens": 10, "output_tokens": 2},
            total_cost_usd=0.25 * sum(item["session"] == session for item in seen),
        )

    def tool(*, name: str, description: str, input_schema: dict[str, Any]) -> Any:
        return lambda fn: fn

    sdk = ModuleType("claude_agent_sdk")
    for name, item in {
        "ClaudeAgentOptions": Options,
        "HookMatcher": HookMatcher,
        "ResultMessage": ResultMessage,
        "SystemMessage": SystemMessage,
        "TextBlock": Block,
        "ToolUseBlock": Block,
        "AssistantMessage": Block,
        "UserMessage": Block,
        "query": query,
        "tool": tool,
        "create_sdk_mcp_server": lambda *, name, tools: {"name": name, "tools": tools},
    }.items():
        setattr(sdk, name, item)
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    return seen


def _run(source: str) -> Any:
    runtime = compile_program(
        parse_program(source), agent=ClaudeAdapter(model="claude"), engine=SequentialEngine()
    )
    return runtime.run_main()


def test_text_and_typed_turns_of_a_conversation_share_one_session(
    queries: list[dict[str, Any]],
) -> None:
    _run(MIXED_TURNS)

    assert [item["resume"] for item in queries] == [None, "session-1", "session-1", "session-1"]
    assert {item["session"] for item in queries} == {"session-1"}
    # One system prompt for the session: the template's instructions come with its prompt.
    assert len({str(item["system"]) for item in queries}) == 1
    assert "<TemplateInstructions>" not in str(queries[0]["system"])
    text, typed, _, _ = (item["prompt"] for item in queries)
    assert not text.startswith("<TemplateInstructions>")
    assert typed.startswith("<TemplateInstructions>")
    assert "The template string:" in typed


def test_each_turn_costs_what_its_session_grew_by(queries: list[dict[str, Any]]) -> None:
    # One session over four turns reports 0.25, 0.50, 0.75, 1.00: each turn cost 0.25, and
    # the conversation 1.00, not the 2.50 the four figures add up to.
    turns: list[InvocationUsage] = []
    with observe_invocations(turns.append):
        _run(MIXED_TURNS)

    assert [item["session"] for item in queries] == ["session-1"] * 4
    assert [item.cost_usd for item in turns] == [Decimal("0.25")] * 4


def test_a_querys_cost_is_read_against_its_sessions_last_figure() -> None:
    result = SimpleNamespace(session_id="session-1", total_cost_usd=0.25)
    resumed = {"claude_session_id": "session-1", "claude_session_cost": 0.1}

    def before(result_state: dict[str, Any], resume_state: dict[str, Any]) -> Decimal:
        conversation = SimpleNamespace(result_state=result_state, resume_state=resume_state)
        return _claude_session_cost_before(conversation, result)

    assert before({}, resumed) == Decimal("0.1")
    # A second query of the same turn is read against the first one's figure.
    assert before({**resumed, "claude_session_cost": 0.2}, resumed) == Decimal("0.2")
    # Another session, a session without a figure, and no conversation: nothing before.
    assert before({}, {"claude_session_id": "session-0", "claude_session_cost": 9.0}) == 0
    assert before({}, {"claude_session_id": "session-1", "claude_session_cost": None}) == 0
    assert _claude_session_cost_before(None, result) == 0

    assert _claude_query_cost(result, Decimal("0.1")) == Decimal("0.15")
    # A figure below the last one is a count Claude Code started anew.
    assert _claude_query_cost(result, Decimal("0.4")) == Decimal("0.25")
    assert _claude_query_cost(SimpleNamespace(total_cost_usd=None), Decimal(0)) is None
    options = SimpleNamespace(cwd=None, env={}, system_prompt="Be brief.")
    state = _claude_session_state(result, options, compacted=False)
    assert (state["claude_session_id"], state["claude_session_cost"]) == ("session-1", 0.25)


def test_a_turn_that_submits_its_fields_continues_the_session_too(
    queries: list[dict[str, Any]],
) -> None:
    source = MIXED_TURNS.replace(
        "> history: enabled", "> history: enabled\n> codemode:\n    submit_outputs: enabled"
    )
    # The stand-in submits nothing, so the first typed turn ends the program: its query is read.
    with pytest.raises(Exception, match="missing outputs"):
        _run(source)

    text, submitting = queries
    assert submitting["resume"] == "session-1"
    assert str(submitting["system"]) == str(text["system"])
    assert submitting["prompt"].startswith(SUBMIT_INSTRUCTIONS)
    assert SUBMIT_INSTRUCTIONS not in str(submitting["system"])


def _codex_turns(source: str) -> list[dict[str, Any]]:
    """Run ``source`` on Codex; each turn's thread, developer instructions and prompt."""

    turns: list[dict[str, Any]] = []

    class Client:
        def run_conversation_turn_sync(self, **kwargs: Any) -> CodexTurnResult:
            schema = kwargs["turn_params"].get("outputSchema")
            turns.append(
                {
                    "thread": kwargs["thread_id"],
                    "fork": kwargs["fork"],
                    "effort": kwargs["turn_params"].get("effort"),
                    "personality": kwargs["turn_params"].get("personality"),
                    "settings": kwargs["thread_params"],
                    "instructions": kwargs["thread_params"].get("developerInstructions"),
                    "prompt": kwargs["turn_params"]["input"][0]["text"],
                }
            )
            answer = (
                "noted" if schema is None else json.dumps(dict.fromkeys(schema["properties"], 1))
            )
            threads = 1 + sum(turn["thread"] is None or turn["fork"] for turn in turns[:-1])
            new = kwargs["thread_id"] is None or kwargs["fork"]
            return CodexTurnResult(
                text=answer,
                turn={},
                thread_id=f"thread-{threads}" if new else kwargs["thread_id"],
                compacted="Compact" in kwargs["turn_params"]["input"][0]["text"],
            )

        async def run_conversation_turn(self, **kwargs: Any) -> CodexTurnResult:
            # Code mode runs its turns on the event loop.
            return self.run_conversation_turn_sync(**kwargs)

        def delete_thread(self, thread_id: str) -> None:
            pass

        def close(self) -> None:
            pass

        async def aclose(self) -> None:
            pass

    adapter = CodexAdapter(client=cast(CodexAppServerClient, Client()))
    try:
        compile_program(parse_program(source), agent=adapter, engine=SequentialEngine()).run_main()
    except KediExecutionError as error:
        # The stand-in submits nothing, so a turn that must submit its fields ends the program.
        assert "missing outputs" in str(error)
    return turns


def test_text_and_typed_turns_of_a_conversation_share_one_codex_thread() -> None:
    turns = _codex_turns(MIXED_TURNS.replace("[codeword: str]", "[codeword: int]"))

    assert [turn["thread"] for turn in turns] == [None, "thread-1", "thread-1", "thread-1"]
    assert len({turn["instructions"] for turn in turns}) == 1
    assert turns[1]["prompt"].startswith("<TemplateInstructions>")
    assert not turns[0]["prompt"].startswith("<TemplateInstructions>")


def test_a_codex_turn_that_submits_its_fields_continues_the_thread_too() -> None:
    text, submitting = _codex_turns(
        MIXED_TURNS.replace(
            "> history: enabled", "> history: enabled\n> codemode:\n    submit_outputs: enabled"
        )
    )

    assert submitting["thread"] == "thread-1"
    assert submitting["instructions"] == text["instructions"]
    assert submitting["prompt"].startswith(SUBMIT_INSTRUCTIONS)
    assert SUBMIT_INSTRUCTIONS not in submitting["instructions"]


def test_a_typed_turn_outside_a_conversation_keeps_its_instructions_in_the_system_prompt(
    queries: list[dict[str, Any]],
) -> None:
    _run("[count: int] << How many facts are there?\n= `count`\n")
    _run(">> The number of facts is [count: int].\n= `count`\n")

    plain, template = queries
    assert plain["resume"] is None and template["resume"] is None
    assert "<TemplateInstructions>" in str(template["system"])
    assert not template["prompt"].startswith("<TemplateInstructions>")


def _request(*parts: InstructionPart, conversation: bool = True) -> AgentRunRequest:
    return AgentRunRequest(
        prompt=PromptDraft(content="The colour is [colour].", kind="template"),
        instructions=parts,
        conversation=(
            ConversationCoordinates(
                session_id="s", lane_identity="l", cache_epoch=0, cache_key="k", history_count=0
            )
            if conversation
            else None
        ),
        metadata=RunMetadata(
            run_id="run", turn_sequence=0, prompt_kind="template", call_kind="invoke"
        ),
    )


def test_a_calls_own_instructions_move_to_the_head_of_its_prompt() -> None:
    moved = _request(TEMPLATE, PROFILE).with_call_instructions_in_prompt()

    assert moved.prompt.content == "<T/>\n\nThe colour is [colour]."
    assert moved.instructions == (PROFILE,)
    # A request with nothing of its own is left as it is.
    plain = _request(PROFILE)
    assert plain.with_call_instructions_in_prompt() is plain


def test_only_a_conversation_on_a_session_backend_lowers_its_calls_this_way() -> None:
    class Backend:
        session_system_prompt = False

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def invoke_sync(self, *, prompt: str, **kwargs: Any) -> str:
            self.calls.append({"prompt": prompt, **kwargs})
            return "ok"

    class SessionBackend(Backend):
        session_system_prompt = True

    def lowered(backend: Backend, *, conversation: bool) -> dict[str, Any]:
        lower_request_sync(backend, _request(TEMPLATE, PROFILE, conversation=conversation))
        return backend.calls[-1]

    in_prompt = lowered(SessionBackend(), conversation=True)
    assert in_prompt == {"prompt": "<T/>\n\nThe colour is [colour].", "instructions": "Be brief."}
    for call in (
        lowered(SessionBackend(), conversation=False),
        lowered(Backend(), conversation=True),
    ):
        assert call == {"prompt": "The colour is [colour].", "instructions": "<T/>\n\nBe brief."}


CHANGED_CALL = """> history: enabled
> approval: allow
@stock() -> str:
  = seven
@price() -> str:
  = nine
@one() -> str:
{first}  [x] << My name is Deniz.
  = <x>
@two() -> str:
{second}  [x] << What is my name?
  = <x>
[a] = `one()`
[b] = `two()`
[c] = `one()`
= <c>
"""
BRIEF = "  > instructions: Be brief.\n"
KIND = "  > instructions: Be kind.\n"


@pytest.fixture
def no_warning() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        yield


@pytest.mark.usefixtures("no_warning")
def test_a_claude_session_goes_on_under_another_effort_tool_and_setting(
    queries: list[dict[str, Any]],
) -> None:
    second = "  > effort: high\n  > use: stock\n  > settings:\n      max_turns: 3\n"
    _run(CHANGED_CALL.format(first="  > effort: low\n", second=second))

    assert [query["session"] for query in queries] == ["session-1"] * 3
    assert [query["effort"] for query in queries] == ["low", "high", "low"]
    assert ["mcp__kedi__stock" in query["tools"] for query in queries] == [False, True, False]


@pytest.mark.usefixtures("no_warning")
def test_changed_instructions_go_to_a_claude_session_with_the_request(
    queries: list[dict[str, Any]],
) -> None:
    # Claude Code keeps the system prompt its session started with.
    _run(CHANGED_CALL.format(first=BRIEF, second=KIND))

    first, second, third = queries
    assert [query["session"] for query in queries] == ["session-1"] * 3
    assert first["prompt"] == "My name is Deniz."
    assert second["prompt"].startswith("<Instructions>") and "Be kind." in second["prompt"]
    assert "Be brief." in third["prompt"]


def test_a_claude_session_gets_its_instructions_again_after_a_compaction(
    queries: list[dict[str, Any]],
) -> None:
    _run(
        f"{BRIEF.strip()}\n> history: enabled\n[a] << Compact.\n[b] << Go on.\n[c] << End.\n= <c>\n"
    )

    assert [query["session"] for query in queries] == ["session-1"] * 3
    assert ["Be brief." in query["prompt"] for query in queries] == [False, True, False]


def test_a_claude_session_stays_in_its_directory(
    queries: list[dict[str, Any]], tmp_path: Path
) -> None:
    with pytest.warns(UserWarning, match="Claude Code keeps a session in the directory"):
        _run(CHANGED_CALL.format(first="", second=f"  > settings:\n      cwd: {tmp_path}\n"))

    assert [query["resume"] for query in queries] == [None, None, None]


@pytest.mark.usefixtures("no_warning")
def test_changed_settings_take_a_codex_conversation_to_a_fork_of_its_thread() -> None:
    second = "  > settings:\n      sandbox: read-only\n      personality: friendly\n"
    first, changed, back = _codex_turns(CHANGED_CALL.format(first="", second=second))

    assert (first["thread"], first["fork"]) == (None, False)
    assert (changed["thread"], changed["fork"]) == ("thread-1", True)
    assert (changed["settings"]["sandbox"], changed["personality"]) == ("read-only", "friendly")
    assert (back["thread"], back["fork"]) == ("thread-2", True)
    assert back["settings"]["sandbox"] == first["settings"]["sandbox"] != "read-only"


@pytest.mark.usefixtures("no_warning")
def test_a_codex_turns_own_effort_does_not_stay_for_the_turns_after_it() -> None:
    # Codex keeps the effort of a turn for the next ones: a turn that names one overrides it,
    # and a turn that names none goes to a fork, which has the effort of the configuration.
    turns = _codex_turns(
        CHANGED_CALL.format(first="  > effort: low\n", second="  > effort: high\n")
    )
    assert [(turn["effort"], turn["fork"]) for turn in turns] == [
        ("low", False),
        ("high", False),
        ("low", False),
    ]

    turns = _codex_turns(CHANGED_CALL.format(first="", second="  > effort: high\n"))
    assert [(turn["effort"], turn["fork"]) for turn in turns] == [
        (None, False),
        ("high", True),
        (None, True),
    ]


@pytest.mark.usefixtures("no_warning")
def test_changed_instructions_go_to_a_codex_thread_with_the_request() -> None:
    first, second, third = _codex_turns(CHANGED_CALL.format(first=BRIEF, second=KIND))

    assert [turn["thread"] for turn in (first, second, third)] == [None, "thread-1", "thread-1"]
    assert first["prompt"] == "My name is Deniz."
    assert second["prompt"].startswith("<Instructions>") and "Be kind." in second["prompt"]
    assert "Be brief." in third["prompt"]


def test_changed_tools_start_a_codex_conversation_over_with_a_warning() -> None:
    with pytest.warns(UserWarning, match="Codex fixes the tools of a thread when it starts"):
        turns = _codex_turns(CHANGED_CALL.format(first="", second="  > use: stock\n"))

    assert [turn["thread"] for turn in turns] == [None, None, None]


@pytest.mark.usefixtures("no_warning")
def test_code_mode_keeps_a_codex_thread_when_its_tools_change() -> None:
    # The thread's tools are code mode's own; the program's are reached through them.
    mode = "  > codemode: enabled\n  > use: "
    turns = _codex_turns(CHANGED_CALL.format(first=f"{mode}stock\n", second=f"{mode}price\n"))

    assert [turn["thread"] for turn in turns] == [None, "thread-1", "thread-1"]
