"""``submit_outputs`` on LangChain, Claude Agent SDK and Codex App Server, and the history
records of submitted fields (#330)."""

from __future__ import annotations

import asyncio
import json
import sys
from contextvars import copy_context
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import Field
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kedi.agent_adapter.adapters import (
    ClaudeAdapter,
    CodexAdapter,
    LangChainAdapter,
    PydanticAdapter,
)
from kedi.agent_adapter.adapters.claude.tools import _claude_sdk_mcp_server
from kedi.agent_adapter.adapters.codex.app_server import (
    CodexAppServerClient,
    CodexAppServerProtocolError,
    CodexTurnResult,
)
from kedi.agent_adapter.codemode import CodeModeLimits, CodeModeSession
from kedi.agent_adapter.codemode.submissions import (
    MissingOutputCorrections,
    SubmittedFields,
    request_submissions,
    submission_record,
)
from kedi.agent_adapter.codemode.tool_specs import CodeModeToolSpecBridge, codemode_projection
from kedi.agent_adapter.conversation import ConversationState
from kedi.agent_adapter.request import (
    RawPromptBuilder,
    RunRequestAssembler,
    SubmittedOutput,
    agent_run_request_scope,
)
from kedi.agent_adapter.request.context import subagent_entry_scope
from kedi.agent_adapter.tools.conversion import python_callable_tool_spec
from kedi.artifacts.errors import ArtifactError, ArtifactNotFoundError
from kedi.engine import SequentialEngine
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.media import Image
from tests.test_agent_adapters import _install_fake_claude_sdk
from tests.test_codex_adapter import FAKE_APP_SERVER, _messages, _method

SUBMIT = "> codemode:\n    submit_outputs: enabled\n"
TWO = SUBMIT + ">> Count the orders as [a: int] and the lines as [b: int].\n= `(a, b)`\n"
FIRST = "await submit_output_field('a', 1)"
SECOND = "await submit_output_field('b', 2)\nawait finalize()"


def _run(source: str, adapter: Any, **options: Any) -> Any:
    return compile_program(parse_program(source), agent=adapter, **options).run_main()


def _submitted_request(fields: SubmittedFields) -> Any:
    return RunRequestAssembler().assemble(
        prompt=RawPromptBuilder(content="hi").build(),
        instructions=(),
        conversation=None,
        tool_specs=(),
        output=SubmittedOutput(fields=fields),
        run_id="r",
        turn_sequence=0,
        call_kind="produce",
    )


def _missing_b() -> str:
    fields = SubmittedFields({"a": int, "b": int})
    fields.submit("a", 1)
    return fields.missing_message()


# ------------------------------------------------------------------ shared


def test_request_submissions_belong_to_kedis_own_request() -> None:
    fields = SubmittedFields({"x": int})

    assert request_submissions() is None
    with agent_run_request_scope(_submitted_request(fields)):
        assert request_submissions() is fields
        # A subagent child's request is its parent's.
        with subagent_entry_scope():
            assert request_submissions() is None


def test_missing_output_corrections_are_bounded() -> None:
    fields = SubmittedFields({"a": int, "b": int})
    fields.submit("a", 1)
    corrections = MissingOutputCorrections(fields, retries=1)

    assert corrections.next() == _missing_b()
    assert corrections.next() is None

    fields.submit("b", 2)
    assert MissingOutputCorrections(fields, retries=3).next() is None


def test_a_projection_without_codemode_refuses_submissions() -> None:
    with pytest.raises(ValueError, match="submit_outputs requires CodeMode to be enabled"):
        codemode_projection(
            (),
            limits=None,
            policies=(),
            adapter_shortname="test",
            submissions=SubmittedFields({"x": int}),
        )


@pytest.mark.parametrize(
    ("value", "size"),
    [
        ("abc", "3 chars"),
        ("a", "1 char"),
        ([1, 2], "2 items"),
        ({"k": 1}, "1 key"),
        (7, "1 byte"),
        (123, "3 bytes"),
    ],
)
def test_a_record_names_the_field_type_and_size(value: Any, size: str) -> None:
    record = {"field": "f", "type": "T", "size": size}
    assert submission_record("f", "T", value) == {**record, "value": value}
    # A value that came from a `sensitive` tool is not shown.
    assert submission_record("f", "T", value, sensitive=True) == record


def test_a_media_value_is_recorded_without_a_copy() -> None:
    image = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 16, media_type="image/png")

    assert submission_record("f", "Image", image) == {
        "field": "f",
        "type": "Image",
        "size": "media",
    }


def test_an_artifact_failure_leaves_the_record_without_a_copy() -> None:
    def artifactize(*_args: Any, **_kwargs: Any) -> Any:
        raise ArtifactError("the store is unavailable")

    record = submission_record(
        "f",
        "str",
        "text",
        manager=SimpleNamespace(artifactize=artifactize),
        policy=SimpleNamespace(resolved=lambda: SimpleNamespace(enabled=True)),
    )

    assert record == {
        "field": "f",
        "type": "str",
        "size": "4 chars",
        "artifact_error": "the store is unavailable",
    }


# ------------------------------------------------------------------ finalize() ends the run


def test_pydantic_ends_the_run_at_finalize_without_another_request() -> None:
    seen: list[Any] = []
    script = "await submit_output_field('n', 7)\nawait finalize()"

    assert (
        _run(
            SUBMIT + "[n: int] << Count the orders.\n= `n`\n",
            PydanticAdapter(_submitting(script, seen)),
        )
        == 7
    )
    assert len(seen) == 1


def test_without_finalize_the_model_ends_its_own_turn() -> None:
    seen: list[Any] = []
    script = "await submit_output_field('n', 7)"

    assert (
        _run(
            SUBMIT + "[n: int] << Count the orders.\n= `n`\n",
            PydanticAdapter(_submitting(script, seen)),
        )
        == 7
    )
    assert len(seen) == 2


def test_a_cell_that_fails_after_finalize_still_ends_the_run() -> None:
    seen: list[Any] = []
    script = "await submit_output_field('n', 7)\nawait finalize()\n1 / 0"

    assert (
        _run(
            SUBMIT + "[n: int] << Count the orders.\n= `n`\n",
            PydanticAdapter(_submitting(script, seen)),
        )
        == 7
    )
    assert len(seen) == 1


# ------------------------------------------------------------------ history


def _cells(messages: list[ModelMessage]) -> list[Any]:
    return [
        part.content
        for message in messages
        for part in getattr(message, "parts", [])
        if isinstance(part, ToolReturnPart) and part.tool_name == "execute_code"
    ]


def _submitting(script: str, seen: list[Any]) -> FunctionModel:
    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        if str(messages[-1].parts[-1].content).startswith("And"):  # type: ignore[union-attr]
            return ModelResponse(parts=[TextPart("it was recorded")])
        if not _cells(messages):
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": script})])
        return ModelResponse(parts=[TextPart("")])

    return FunctionModel(respond)


# No finalize(): the model ends its own turn, so the request after the cell shows its result.
ROWS = "await submit_output_field('rows', list(range(400)))\nawait submit_output_field('n', 7)"
ROWS_SOURCE = SUBMIT + ">> Give [rows: list[int]] and [n: int].\n= `(len(rows), n)`\n"


def test_without_history_a_cell_result_keeps_its_shape() -> None:
    seen: list[Any] = []

    assert _run(ROWS_SOURCE, PydanticAdapter(_submitting(ROWS, seen))) == (400, 7)
    assert _cells(seen[-1]) == ["n accepted"]


def test_with_history_each_field_is_recorded_inline_under_the_threshold() -> None:
    seen: list[Any] = []
    state = ConversationState()
    source = (
        "> history: enabled\n"
        + SUBMIT
        + "[n: int] << Count the orders.\n[again] << And what was it?\n= `(n, again)`\n"
    )
    script = "await submit_output_field('n', 7)\nawait finalize()"

    adapter = PydanticAdapter(_submitting(script, seen))
    result = _run(source, adapter, engine=SequentialEngine(), conversation_state=state)

    assert result == (7, "it was recorded")
    record = {"field": "n", "type": "int", "size": "1 byte", "value": 7}
    # The later turn sees the record in the submit turn's cell result.
    assert _cells(seen[-1]) == [{"result": True, "submitted": [record]}]
    # The portable turn holds the same records, not the bare values.
    assert json.loads(state.snapshot()[1].content) == [record]


def test_with_history_a_large_field_is_recorded_as_an_artifact_reference() -> None:
    seen: list[Any] = []
    state = ConversationState()
    source = "> history: enabled\n> artifacts:\n    threshold: 1kb\n" + ROWS_SOURCE

    adapter = PydanticAdapter(_submitting(ROWS, seen))
    result = _run(source, adapter, conversation_state=state)

    # The capture holds the native value; only the history's copy is an artifact.
    assert result == (400, 7)
    rows, n = _cells(seen[-1])[0]["submitted"]
    assert {key: rows[key] for key in ("field", "type", "size")} == {
        "field": "rows",
        "type": "list[int]",
        "size": "400 items",
    }
    assert state.artifacts.get_value(rows["artifact"]["ref_id"]) == list(range(400))
    assert n == {"field": "n", "type": "int", "size": "1 byte", "value": 7}
    assert (
        json.loads(state.snapshot()[1].content)[0]["artifact"]["ref_id"]
        == rows["artifact"]["ref_id"]
    )


def test_with_artifacts_disabled_a_record_holds_a_short_value() -> None:
    seen: list[Any] = []
    source = "> history: enabled\n> artifacts:\n    enabled: false\n" + ROWS_SOURCE

    adapter = PydanticAdapter(_submitting(ROWS, seen))
    assert _run(source, adapter, conversation_state=ConversationState()) == (400, 7)
    assert _cells(seen[-1])[0]["submitted"] == [
        {"field": "rows", "type": "list[int]", "size": "400 items"},
        {"field": "n", "type": "int", "size": "1 byte", "value": 7},
    ]


@pytest.mark.parametrize("threshold", ["enabled: false", "threshold: 4kb"])
@pytest.mark.parametrize("risk", ["sensitive", "read_only"])
def test_a_field_submitted_after_a_sensitive_call_does_not_show_its_value(
    risk: str, threshold: str
) -> None:
    seen: list[Any] = []
    code = (
        "pin = await read_pin()\nawait submit_output_field('pin', pin)\n"
        "await submit_output_field('pages', [pin] * 400)"
    )
    source = f"""> history: enabled
> artifacts:
    {threshold}
@read_pin() -> str:
  > tool:
      risk: {risk}
  = pin-4711
> approval: allow
> codemode:
    preload_tools: read_pin
    submit_outputs: enabled
> use: read_pin
>> Read [pin: str] and [pages: list[str]].
= `len(pages)`
"""
    state = ConversationState()
    assert _run(source, PydanticAdapter(_submitting(code, seen)), conversation_state=state) == 400
    pin, pages = _cells(seen[-1])[0]["submitted"]
    shown = risk == "read_only"
    assert ("value" in pin) is shown and ("pin-4711" in json.dumps([pin, pages])) is shown
    assert pages["size"] == "400 items"
    if "artifact" in pages:
        assert pages["artifact"]["sensitive"] is not shown


# ------------------------------------------------------------------ LangChain


class _Chat(FakeMessagesListChatModel):
    seen: list[Any] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> _Chat:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any):
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _call(code: str, call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": "execute_code", "args": {"code": code}, "id": call_id}]
    )


def test_langchain_fills_fields_from_code_and_corrects_a_turn_that_left_one_missing() -> None:
    chat = _Chat(
        responses=[_call(FIRST, "c1"), AIMessage("done"), _call(SECOND, "c2"), AIMessage("")]
    )

    assert _run(TWO, LangChainAdapter(chat)) == (1, 2)
    first = chat.seen[0]
    assert "submit_output_field" in str(first[0].content)
    assert "Output fields." in str(first[-1].content)
    corrections = [m for m in chat.seen[2] if isinstance(m, HumanMessage)]
    assert corrections[-1].content == _missing_b()


def test_langchain_asks_for_a_missing_field_after_a_reply_that_was_cut_off() -> None:
    """OpenAI ended the reply after a hundred items without a call; the fields decide."""
    cut = {"status": "incomplete", "incomplete_details": {"reason": "max_messages"}}
    chat = _Chat(
        responses=[
            _call(FIRST, "c1"),
            AIMessage("", response_metadata=cut),
            _call(SECOND, "c2"),
            AIMessage("done", response_metadata=cut),
        ]
    )

    assert _run(TWO, LangChainAdapter(chat)) == (1, 2)
    assert [m.content for m in chat.seen[2] if isinstance(m, HumanMessage)][-1] == _missing_b()


def test_langchain_fails_with_missing_outputs_past_its_retries() -> None:
    chat = _Chat(responses=[_call(FIRST, "c1"), AIMessage("done")])

    with pytest.raises(KediExecutionError, match="missing outputs: b: int"):
        _run(TWO, LangChainAdapter(chat, output_retries=0))


def test_langchain_plain_codemode_runs_carry_no_submit_rules() -> None:
    chat = _Chat(responses=[AIMessage("hello")])

    assert (
        _run(
            "> codemode:\n    enabled: true\n[reply] << Say hi.\n= `reply`\n",
            LangChainAdapter(chat),
        )
        == "hello"
    )
    assert "submit_output_field" not in str(chat.seen[0][0].content)


# ------------------------------------------------------------------ Claude Agent SDK


def _claude(monkeypatch: pytest.MonkeyPatch, *scripts: str) -> dict[str, Any]:
    """A Claude run that executes each script, asking the Stop hooks after each one."""

    events = _install_fake_claude_sdk(monkeypatch)
    sdk = sys.modules["claude_agent_sdk"]
    events["reasons"] = []
    events["cells"] = 0
    events["stopped"] = False

    async def query(*, prompt: Any, options: Any) -> Any:
        events["prompts"].append({"prompt": prompt, "options": options})
        tools = {tool.name: tool for tool in options.kwargs["mcp_servers"]["kedi"]["tools"]}
        hooks = options.kwargs["hooks"]
        stops = [hook for matcher in hooks.get("Stop", []) for hook in matcher.hooks]
        after_cell = [
            hook
            for matcher in hooks.get("PostToolUse", [])
            if matcher.matcher == "mcp__kedi__execute_code"
            for hook in matcher.hooks
        ]
        for script in scripts:
            await tools["execute_code"]({"code": script})
            events["cells"] += 1
            outputs = [
                await hook({"hook_event_name": "PostToolUse"}, None, None) for hook in after_cell
            ]
            if any(output.get("continue_") is False for output in outputs):
                events["stopped"] = True
                break
            decisions = [await hook({"hook_event_name": "Stop"}, None, None) for hook in stops]
            reasons = [d["reason"] for d in decisions if d.get("decision") == "block"]
            if not reasons:
                break
            events["reasons"].extend(reasons)
        yield sdk.ResultMessage(result=None)

    setattr(sdk, "query", query)
    return events


def test_claude_fills_fields_from_code_and_its_stop_hook_names_the_missing_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _claude(monkeypatch, FIRST, SECOND)

    assert _run(TWO, ClaudeAdapter()) == (1, 2)
    assert events["reasons"] == [_missing_b()]
    options = events["prompts"][0]["options"].kwargs
    assert "submit_output_field" in json.dumps(options["system_prompt"], default=str)


def test_claude_fails_with_missing_outputs_past_its_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _claude(monkeypatch, FIRST)

    with pytest.raises(KediExecutionError, match="missing outputs: b: int"):
        _run(TWO, ClaudeAdapter(output_retries=0))
    assert events["reasons"] == []


def test_claude_plain_runs_have_no_stop_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    events = _install_fake_claude_sdk(monkeypatch)

    assert ClaudeAdapter().invoke_sync(prompt="hi") == "plain claude text"
    assert "Stop" not in events["options"][-1]["hooks"]


@pytest.mark.parametrize("retries", [-1, True, "1"])
def test_harness_adapters_validate_output_retries(retries: Any) -> None:
    for adapter in (ClaudeAdapter, CodexAdapter):
        with pytest.raises(ValueError, match="output_retries must be a non-negative integer"):
            adapter(output_retries=retries)


# ------------------------------------------------------------------ Codex App Server


def _codex_cell(code: str) -> str:
    return "tool:execute_code:" + json.dumps({"code": code})


def test_codex_follow_up_turns_continue_the_same_thread_and_sandbox(tmp_path: Path) -> None:
    log_path = tmp_path / "app-server.jsonl"
    fields = SubmittedFields({"a": int, "b": int})
    bridge = CodeModeToolSpecBridge(
        (), limits=CodeModeLimits(), policies=(), adapter_shortname="codex", submissions=fields
    )
    client = CodexAppServerClient(
        (sys.executable, str(FAKE_APP_SERVER)),
        env={"KEDI_CODEX_FAKE_LOG": str(log_path)},
        request_timeout=5,
    )
    follow_ups = iter([_codex_cell("await submit_output_field('b', x + 1)")])
    try:
        result = client.run_stateless_turn_sync(
            thread_params={},
            turn_params={
                "input": [
                    {
                        "type": "text",
                        "text": _codex_cell("x = 41\nawait submit_output_field('a', x)"),
                    }
                ]
            },
            tools={"execute_code": bridge.execute_code},
            tool_context=copy_context(),
            turn_timeout=5,
            follow_up=lambda answer: next(follow_ups, None),
            final_message_optional=True,
        )
    finally:
        client.close()
        asyncio.run(bridge.close())

    # The second turn's script reads the first one's variable: the same sandbox.
    assert fields.values() == {"a": 41, "b": 42}
    starts = _method(_messages(log_path), "turn/start")
    assert len(starts) == 2
    assert starts[0]["params"]["threadId"] == starts[1]["params"]["threadId"]
    assert result.turn["toolCalls"] == 2


def test_codex_turn_without_a_final_message_is_accepted_when_optional(tmp_path: Path) -> None:
    client = CodexAppServerClient(
        (sys.executable, str(FAKE_APP_SERVER)),
        env={"KEDI_CODEX_FAKE_LOG": str(tmp_path / "log.jsonl")},
        request_timeout=5,
    )
    params: dict[str, Any] = {
        "thread_params": {},
        "turn_params": {"input": [{"type": "text", "text": "no-message"}]},
        "tools": {},
        "tool_context": copy_context(),
        "turn_timeout": 5,
    }
    try:
        assert client.run_stateless_turn_sync(**params, final_message_optional=True).text == ""
        with pytest.raises(CodexAppServerProtocolError, match="without a final agent message"):
            client.run_stateless_turn_sync(**params)
    finally:
        client.close()


class _CodexClient:
    """Runs the scripts through the turn's tools, asking ``follow_up`` after each one."""

    def __init__(self, *scripts: str) -> None:
        self.scripts = scripts
        self.seen: dict[str, Any] = {}
        self.corrections: list[str] = []

    async def run_stateless_turn(self, **kwargs: Any) -> CodexTurnResult:
        self.seen.update(kwargs)
        for script in self.scripts:
            await kwargs["tools"]["execute_code"](code=script)
            follow_up = kwargs["follow_up"]
            correction = None if follow_up is None else follow_up("")
            if correction is None:
                break
            self.corrections.append(correction)
        return CodexTurnResult(text="", turn={})

    def close(self) -> None:
        pass

    async def aclose(self) -> None:
        pass


def _codex(client: _CodexClient, **options: Any) -> CodexAdapter:
    return CodexAdapter(model="gpt-test", client=cast(CodexAppServerClient, client), **options)


def test_codex_fills_fields_from_code_and_follows_up_on_missing_ones() -> None:
    client = _CodexClient(FIRST, SECOND)

    assert _run(TWO, _codex(client)) == (1, 2)
    assert client.corrections == [_missing_b()]
    assert client.seen["final_message_optional"] is True
    assert "submit_output_field" in client.seen["thread_params"]["developerInstructions"]


def test_codex_fails_with_missing_outputs_past_its_retries() -> None:
    client = _CodexClient(FIRST)

    with pytest.raises(KediExecutionError, match="missing outputs: b: int"):
        _run(TWO, _codex(client, output_retries=0))
    assert client.corrections == []


def test_codex_plain_runs_have_no_follow_up() -> None:
    client = _CodexClient()

    assert asyncio.run(_codex(client).invoke(prompt="hi")) == ""
    assert client.seen["follow_up"] is None
    assert client.seen["final_message_optional"] is False


# ------------------------------------------------------------------ without CodeMode


@pytest.mark.parametrize("kind", ["langchain", "claude", "codex"])
def test_submit_outputs_needs_codemode_on_each_adapter(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_claude_sdk(monkeypatch)
    adapter: Any = {
        "langchain": lambda: LangChainAdapter(_Chat(responses=[AIMessage("x")])),
        "claude": ClaudeAdapter,
        "codex": lambda: _codex(_CodexClient()),
    }[kind]()

    with agent_run_request_scope(_submitted_request(SubmittedFields({"x": int}))):
        with pytest.raises(ValueError, match="submit_outputs requires CodeMode to be enabled"):
            asyncio.run(adapter.invoke(prompt="hi"))


# ------------------------------------------------------------------ tool schemas


def _list_tickets(page: int = 1) -> dict[str, Any]:
    return {"page": page}


def test_codemode_shows_the_parameters_of_a_python_tool() -> None:
    # A Python tool's ToolSpec carries no schema; the shared bridge builds it from the signature.
    spec = python_callable_tool_spec("list_tickets", _list_tickets)
    bridge = CodeModeToolSpecBridge(
        [spec], limits=CodeModeLimits(), policies=(), adapter_shortname="codex"
    )

    tool = bridge.get_tool_schema(tool_names=["list_tickets"])["tools"][0]
    assert tool["parameters_json_schema"]["properties"] == {
        "page": {"default": 1, "title": "Page", "type": "integer"}
    }


def test_claude_mcp_tools_show_the_parameters_of_a_python_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _install_fake_claude_sdk(monkeypatch)

    _claude_sdk_mcp_server(
        sys.modules["claude_agent_sdk"], [python_callable_tool_spec("list_tickets", _list_tickets)]
    )

    assert events["tools"][0].input_schema["properties"] == {
        "page": {"default": 1, "title": "Page", "type": "integer"}
    }


# ------------------------------------------------------------------ finalize() on each adapter

BOTH = "await submit_output_field('a', 1)\nawait submit_output_field('b', 2)\nawait finalize()"


def test_langchain_ends_the_run_at_finalize_without_another_request() -> None:
    chat = _Chat(responses=[_call(BOTH, "c1"), AIMessage("unused")])

    assert _run(TWO, LangChainAdapter(chat)) == (1, 2)
    assert len(chat.seen) == 1


def test_claude_stops_after_the_finalize_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    events = _claude(monkeypatch, BOTH, "await submit_output_field('a', 9)")

    assert _run(TWO, ClaudeAdapter()) == (1, 2)
    assert events["stopped"] is True
    assert events["cells"] == 1
    assert events["reasons"] == []


def test_codex_client_ends_the_turn_after_the_finalize_cell(tmp_path: Path) -> None:
    log_path = tmp_path / "app-server.jsonl"
    fields = SubmittedFields({"a": int})
    bridge = CodeModeToolSpecBridge(
        (), limits=CodeModeLimits(), policies=(), adapter_shortname="codex", submissions=fields
    )
    client = CodexAppServerClient(
        (sys.executable, str(FAKE_APP_SERVER)),
        env={"KEDI_CODEX_FAKE_LOG": str(log_path), "KEDI_CODEX_FAKE_HOLD_AFTER_TOOL": "1"},
        request_timeout=5,
    )
    try:
        result = client.run_stateless_turn_sync(
            thread_params={},
            turn_params={
                "input": [
                    {
                        "type": "text",
                        "text": _codex_cell("await submit_output_field('a', 1)\nawait finalize()"),
                    }
                ]
            },
            tools={"execute_code": bridge.execute_code},
            tool_context=copy_context(),
            turn_timeout=5,
            follow_up=lambda answer: "never sent",
            final_message_optional=True,
            finish_when=lambda: fields.finalized,
        )
    finally:
        client.close()
        asyncio.run(bridge.close())

    assert result.finished is True
    assert result.text == ""
    messages = _messages(log_path)
    # The tool's result went back before the interrupt, so the thread stays whole.
    assert len(_method(messages, "turn/start")) == 1
    assert len(_method(messages, "turn/interrupt")) == 1


def test_codex_adapter_asks_the_client_to_finish_at_finalize() -> None:
    class Finishing(_CodexClient):
        async def run_stateless_turn(self, **kwargs: Any) -> CodexTurnResult:
            self.seen.update(kwargs)
            await kwargs["tools"]["execute_code"](code=BOTH)
            return CodexTurnResult(text="", turn={}, finished=kwargs["finish_when"]())

    client = Finishing()
    assert _run(TWO, _codex(client)) == (1, 2)
    assert client.seen["finish_when"]() is True


# ------------------------------------------------------------------ fields bound to artifacts


class _Artifacts:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values

    def metadata(self, ref_id: str) -> dict[str, Any]:
        if ref_id not in self.values:
            raise ArtifactNotFoundError(ref_id)
        return {"ref_id": ref_id, "summary": "rows", "status": "active", "source": "tool:x"}

    def get_value(self, ref_id: str) -> Any:
        return self.values[ref_id]


def test_a_field_is_bound_to_an_artifact_without_reading_it_in_the_sandbox() -> None:
    records: list[Any] = []

    def record(
        name: str, type_text: str, value: Any, artifact: Any, sensitive: bool
    ) -> dict[str, Any]:
        records.append(artifact)
        return submission_record(name, type_text, value, artifact, sensitive)

    fields = SubmittedFields(
        {"rows": list[int]}, record=record, artifacts=_Artifacts({"artifact_7": [1, 2, 3]})
    )

    assert (
        fields.submit_artifact("rows", {"ref_id": "artifact_7", "preview": "..."})
        == "rows accepted"
    )
    assert fields.values() == {"rows": [1, 2, 3]}
    # The history keeps the reference it was given: no second copy.
    assert records == [{"ref_id": "artifact_7", "summary": "rows"}]
    assert fields.take_records() == [
        {"field": "rows", "type": "list[int]", "size": "3 items", "artifact": records[0]}
    ]


def test_an_artifact_is_validated_as_the_field_type() -> None:
    fields = SubmittedFields({"rows": list[int]}, artifacts=_Artifacts({"a": ["x"]}))

    with pytest.raises(ValueError, match="rows rejected:"):
        fields.submit_artifact("rows", "a")


@pytest.mark.parametrize(
    ("artifacts", "artifact", "error"),
    [
        (None, "a", "artifacts are not enabled here"),
        (_Artifacts({}), "missing", "artifact 'missing' cannot be read"),
        (_Artifacts({}), 7, "artifact takes an artifact's ref_id"),
        (_Artifacts({}), {"preview": "x"}, "artifact takes an artifact's ref_id"),
    ],
)
def test_artifact_binding_errors_raise_in_the_script(
    artifacts: Any, artifact: Any, error: str
) -> None:
    fields = SubmittedFields({"rows": list[int]}, artifacts=artifacts)

    with pytest.raises(ValueError, match=error):
        fields.submit_artifact("rows", artifact)


def test_an_unknown_field_is_refused_before_its_artifact_is_read() -> None:
    fields = SubmittedFields({"rows": list[int]}, artifacts=_Artifacts({}))

    with pytest.raises(ValueError, match="unknown output field 'other'"):
        fields.submit_artifact("other", "never read")


def test_the_artifact_hint_shows_only_where_artifacts_are_enabled() -> None:
    hint = "`await submit_output_field(name, artifact=ref_id)`"

    assert hint not in SubmittedFields({"n": int}).prompt_section()
    assert hint in SubmittedFields({"n": int}, artifacts=_Artifacts({})).prompt_section()


@pytest.mark.parametrize(
    "call", ["submit_output_field('n')", "submit_output_field('n', 1, artifact='a')"]
)
def test_the_sandbox_function_takes_a_value_or_an_artifact(call: str) -> None:
    session = CodeModeSession(CodeModeLimits(), submissions=SubmittedFields({"n": int}))

    async def invoke(_name: str, _args: dict[str, Any]) -> Any:
        raise AssertionError

    result = asyncio.run(session.execute_code(code=f"await {call}", invoke=invoke))
    assert "takes a value or artifact=ref_id, exactly one" in result["error"]


def test_a_later_turn_binds_a_field_to_an_earlier_turns_artifact() -> None:
    seen: list[Any] = []

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        cells = _cells(messages)
        prompt = str(messages[-1].parts[-1].content)  # type: ignore[union-attr]
        if prompt.startswith("Count the rows") and len(cells) == 0:
            code = "await submit_output_field('rows', list(range(400)))\nawait finalize()"
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        if prompt.startswith("Keep the rows"):
            ref_id = cells[0]["submitted"][0]["artifact"]["ref_id"]
            code = f"await submit_output_field('kept', artifact={ref_id!r})\nawait finalize()"
            return ModelResponse(parts=[ToolCallPart("execute_code", {"code": code})])
        return ModelResponse(parts=[TextPart("")])

    source = (
        "> history: enabled\n> artifacts:\n    threshold: 1kb\n"
        + SUBMIT
        + "[rows: list[int]] << Count the rows.\n[kept: list[int]] << Keep the rows.\n"
        + "= `(len(kept), kept == rows)`\n"
    )
    state = ConversationState()

    assert _run(
        source,
        PydanticAdapter(FunctionModel(respond)),
        engine=SequentialEngine(),
        conversation_state=state,
    ) == (400, True)
    first, second = (json.loads(turn.content) for turn in state.snapshot()[1::2])
    assert second[0]["artifact"]["ref_id"] == first[0]["artifact"]["ref_id"]
