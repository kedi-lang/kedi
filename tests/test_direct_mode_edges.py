"""Direct mode (#172): output modes, answer reading, LangChain requests and the runtime edges."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from kedi.agent_adapter import PydanticAdapter
from kedi.agent_adapter.direct import (
    TOOL_CALLS_KEY,
    DirectAnswerError,
    DirectCall,
    agent_only_settings,
    answer_text,
    direct_output,
    read_answer,
)
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import AgentProfile, HookSettings
from kedi.agent_profile.compaction import CompactionSettings
from kedi.agent_profile.history import HistoryProcessingSettings
from kedi.core.runtime import KediRuntime
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program


def _run(source: str, adapter: Any, **kwargs: Any) -> Any:
    return compile_program(parse_program(source), adapter=adapter, **kwargs).run_main()


@pytest.mark.parametrize(
    ("profile", "mode", "reply"),
    [
        (
            {"default_structured_output_mode": "native", "supports_json_schema_output": True},
            "native",
            '```json\n{"count": 3}\n```',
        ),
        ({"default_structured_output_mode": "prompted"}, "prompted", '{"count": 3}'),
    ],
)
def test_native_and_prompted_models_answer_in_json_text(
    profile: dict[str, Any], mode: str, reply: str
) -> None:
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.model_request_parameters.output_mode)
        return ModelResponse(parts=[TextPart(reply)])

    adapter = PydanticAdapter(FunctionModel(respond, profile=profile))
    assert _run(">> Count them: [count: int].\n= `count`\n", adapter) == 3
    assert seen == [mode]


def _output(output_type: Any, tools: tuple[ToolSpec, ...] = ()) -> Any:
    return direct_output(output_type, tools)


class Item(BaseModel):
    name: str


def note(text: str) -> None:
    """Keep a note."""


def order(items: list[Item]) -> None:
    """Order items."""


TOOLS = (
    ToolSpec(fn=note, name="note", description="Keep a note."),
    ToolSpec(fn=order, name="order"),
)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ("not json", "The answer is not JSON"),
        ("[1, 2]", "not a JSON object"),
        ({"other": 1}, "has no 'response' field"),
        ({"response": "many"}, "valid integer"),
        ({"response": 1, TOOL_CALLS_KEY: {"tool": "note"}}, "must be a list of calls"),
        ({"response": 1, TOOL_CALLS_KEY: [{"tool": "note", "args": 3}]}, "has no 'args' object"),
        ({"response": 1, TOOL_CALLS_KEY: ["note"]}, "names no available tool"),
    ],
)
def test_an_invalid_answer_says_what_is_wrong(data: Any, message: str) -> None:
    output = _output(int, TOOLS)
    with pytest.raises(DirectAnswerError, match=message) as error:
        read_answer(output, data, answer="the answer")
    assert error.value.answer == "the answer"


def test_tool_arguments_are_validated_with_the_tools_own_validator() -> None:
    def refuse(arguments: Any) -> dict[str, Any]:
        raise ValueError("text must be short")

    tool = ToolSpec(fn=note, name="note", argument_validator=refuse)
    output = _output(int, (tool,))
    with pytest.raises(DirectAnswerError, match="Invalid arguments for 'note': text must be"):
        read_answer(
            output, {"response": 1, TOOL_CALLS_KEY: [{"tool": "note", "args": {}}]}, answer=""
        )
    accepting = ToolSpec(fn=note, name="note", argument_validator=lambda arguments: {"text": "ok"})
    value, calls = read_answer(
        _output(int, (accepting,)),
        json.dumps({"response": 1, TOOL_CALLS_KEY: [{"tool": "note", "args": {"text": "x"}}]}),
        answer="",
    )
    # The validator's arguments run the call; history keeps the call as the model wrote it.
    written = {"tool": "note", "args": {"text": "x"}}
    assert value == 1 and calls == [DirectCall(accepting, {"text": "ok"}, written=written)]
    plain = ToolSpec(fn=note, name="note")
    _, calls = read_answer(
        _output(int, (plain,)),
        {"response": 1, TOOL_CALLS_KEY: [{"tool": "note", "args": {"text": "x"}}]},
        answer="",
    )
    assert calls == [DirectCall(plain, {"text": "x"}, written=written)]


def test_several_tools_are_a_union_with_their_nested_types() -> None:
    schema = _output(Item, TOOLS).json_schema
    calls = schema["properties"][TOOL_CALLS_KEY]
    variants = calls["anyOf"][0]["items"]["anyOf"]
    assert [variant["properties"]["tool"] for variant in variants] == [
        {"type": "string", "const": "note"},
        {"type": "string", "const": "order"},
    ]
    items = variants[1]["properties"]["args"]["properties"]["items"]["items"]
    assert items == {"$ref": "#/$defs/order__Item"}
    assert "order__Item" in schema["$defs"]
    assert "Tools: note: Keep a note.; order" in calls["description"]


def test_an_answer_is_kept_in_history_as_text() -> None:
    assert answer_text("plain") == "plain"
    assert answer_text(Item(name="bell")) == '{"name":"bell"}'
    assert answer_text([1, 2]) == "[1, 2]"
    marker = object()
    assert answer_text(marker) == str(marker)


def test_agent_only_settings_name_each_agent_feature() -> None:
    profile = AgentProfile(
        hooks=HookSettings(pre_tool_use=(lambda event: None,)),
        mcp_servers=(),
        subagents=("worker",),
        max_agents=2,
        workflow_mode="dynamic",
        skills=True,
        codemode=True,
        compaction=CompactionSettings(),
        history_processing=HistoryProcessingSettings(processor=lambda messages: messages),
    )
    assert agent_only_settings(profile) == [
        "> hooks:",
        "> subagent:",
        "> max_agents:",
        "> workflow:",
        "> skills:",
        "> codemode:",
        "> history: compaction",
        "> history: processor",
    ]
    assert agent_only_settings(AgentProfile(compaction=CompactionSettings(mode="disabled"))) == []
    from kedi.agent_profile import McpServerSpec
    from kedi.agent_profile.capabilities import AppliedCapability
    from kedi.artifacts import ArtifactPolicy

    capability = AppliedCapability(
        identity="c", name="c", description=None, profile=AgentProfile.empty()
    )
    profile = AgentProfile(
        mcp_servers=(McpServerSpec(command="server"),),
        capabilities=(capability,),
        artifacts=ArtifactPolicy.patch({"threshold_bytes": 10}),
    )
    assert agent_only_settings(profile) == ["> mcp:", "> capability:", "> artifacts:"]
    assert (
        agent_only_settings(AgentProfile(artifacts=ArtifactPolicy.patch({"enabled": False}))) == []
    )


def test_a_runtime_takes_one_mode_and_a_profile_validates_its_retries() -> None:
    adapter = PydanticAdapter(FunctionModel(lambda messages, info: ModelResponse(parts=[])))
    with pytest.raises(ValueError, match="mutually exclusive"):
        KediRuntime(adapter=adapter, agent=adapter)
    for bad in (-1, True, "2"):
        with pytest.raises(ValueError, match="non-negative integer"):
            AgentProfile(retries=bad)  # type: ignore[arg-type]
    assert AgentProfile(retries=2).merge(AgentProfile(retries=0)).retries == 0
    assert AgentProfile(retries=2).merge(AgentProfile()).retries == 2


# ------------------------------------------------------------------------------------- LangChain


def _chat(replies: list[Any], *, structured_output: bool = False) -> Any:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class Scripted(BaseChatModel):
        received: list[Any] = []

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self.bind(**{key: value for key, value in kwargs.items() if key == "stream"})

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any):
            self.received.append(list(messages))
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            message = (
                reply
                if isinstance(reply, AIMessage)
                else AIMessage(content=reply)
                if isinstance(reply, (str, list))
                else AIMessage(
                    content="", tool_calls=[{"name": "final_result", "args": reply, "id": "c1"}]
                )
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

    chat = Scripted()
    if structured_output:
        chat.profile = {"structured_output": True}
    return chat


def _langchain(chat: Any) -> Any:
    from kedi.agent_adapter.adapters import LangChainAdapter

    return LangChainAdapter(chat)


def test_langchain_retry_replies_to_every_output_call() -> None:
    from langchain_core.messages import AIMessage

    invalid = AIMessage(
        content="",
        tool_calls=[
            {"name": "final_result", "args": {"count": "many"}, "id": key}
            for key in ("first", "second")
        ],
    )
    chat = _chat([invalid, {"count": 3}])
    source = ">> Count them: [count: int].\n= `count`\n"
    assert _run(source, _langchain(chat), default_agent_profile=AgentProfile(retries=1)) == 3
    assert [reply.tool_call_id for reply in chat.received[1][-2:]] == ["first", "second"]


def test_langchain_answers_through_its_output_call_and_retries_with_the_error() -> None:
    chat = _chat([{"count": "many"}, {"count": 3}])
    source = ">> Count them: [count: int].\n= `count`\n"
    assert _run(source, _langchain(chat), default_agent_profile=AgentProfile(retries=1)) == 3
    correction = chat.received[1][-1]
    assert type(correction).__name__ == "ToolMessage" and "did not validate" in correction.content


def test_langchain_reads_a_json_text_answer_and_runs_its_tool_calls() -> None:
    noted: list[str] = []

    def keep(text: str) -> None:
        noted.append(text)

    answer = json.dumps({"summary": "x", TOOL_CALLS_KEY: [{"tool": "keep", "args": {"text": "n"}}]})
    chat = _chat([answer], structured_output=True)
    source = "> approval: allow\n> use: keep\n>> Summarize: [summary].\n= <summary>\n"
    assert _run(source, _langchain(chat), runtime_globals={"keep": keep}) == "x"
    assert noted == ["n"]


def test_langchain_text_calls_join_content_blocks_and_fail_without_retries() -> None:
    blocks = [{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}]
    assert _run("[greeting] << Say hello.\n= <greeting>\n", _langchain(_chat([blocks]))) == "Hello"
    with pytest.raises(KediExecutionError, match="did not validate after 1 attempt"):
        _run(">> Count them: [count: int].\n= `count`\n", _langchain(_chat(["not json"])))


def test_langchain_history_keeps_the_answer_text() -> None:
    chat = _chat([{"name": "Kedi"}, {"tagline": "Typed prompts."}])
    source = (
        "> history: enabled\n>> Remember the name [name].\n"
        ">> Using the name, write [tagline].\n= <tagline>\n"
    )
    assert _run(source, _langchain(chat)) == "Typed prompts."
    replayed = chat.received[1]
    assert json.loads(replayed[-2].content) == {"name": "Kedi"}


# --------------------------------------------------------------------- fallback and request retries


class _Throttled(Exception):
    """A provider's 429 that asks to retry at once."""

    status_code = 429

    def __init__(self) -> None:
        super().__init__("throttled")
        self.response = SimpleNamespace(headers={"retry-after": "0"})


class _Refused(Exception):
    status_code = 400


def _typed(count: int) -> Any:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"count": count})])

    return respond


def test_a_transient_failure_is_retried_then_moves_to_the_fallback_model() -> None:
    sent: list[str] = []

    def throttled(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append("primary")
        raise _Throttled

    adapter = PydanticAdapter(
        FunctionModel(throttled), fallback_models=[FunctionModel(_typed(3))], request_retries=1
    )
    assert _run(">> Count them: [count: int].\n= `count`\n", adapter) == 3
    assert sent == ["primary", "primary"]


def test_a_profile_model_moves_to_its_fallback_model() -> None:
    # `> model:` puts another model in force; the fallback is still the one `> fallback:` names.
    from kedi.agent_adapter.model_resolution import pydantic_model_resolution

    sent: list[str] = []

    def throttled(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append("primary")
        raise _Throttled

    models = {"custom:primary": FunctionModel(throttled), "custom:backup": FunctionModel(_typed(3))}
    source = (
        "> model: custom/primary\n> fallback: custom/backup\n"
        ">> Count them: [count: int].\n= `count`\n"
    )
    with pydantic_model_resolution(models.__getitem__):
        assert _run(source, PydanticAdapter(TestModel(), request_retries=1)) == 3
    assert sent == ["primary", "primary"]


def test_a_refused_request_is_not_sent_to_the_fallback_model() -> None:
    fallback: list[str] = []

    def refused(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise _Refused("bad request")

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        fallback.append("sent")
        return _typed(3)(messages, info)

    adapter = PydanticAdapter(FunctionModel(refused), fallback_models=[FunctionModel(answer)])
    with pytest.raises(KediExecutionError, match="bad request"):
        _run(">> Count them: [count: int].\n= `count`\n", adapter)
    assert fallback == []


def test_a_fallback_cannot_take_the_primary_providers_settings() -> None:
    from pydantic_ai.models.test import TestModel

    adapter = PydanticAdapter(
        FunctionModel(lambda messages, info: (_ for _ in ()).throw(_Throttled())),
        fallback_models=[TestModel()],
        request_retries=0,
        model_settings={"function_flag": True},
    )
    with pytest.raises(
        KediExecutionError, match="cannot preserve provider settings: function_flag"
    ):
        _run("[answer] << Say hi.\n= <answer>\n", adapter)


def test_send_with_fallback_tries_each_model_and_stops_once_a_stream_published() -> None:
    import asyncio

    from kedi.agent_adapter.direct import send_with_fallback
    from kedi.realtime.streams import StreamBuffer

    calls: list[str] = []

    def candidate(name: str) -> Any:
        async def send() -> str:
            calls.append(name)
            raise _Throttled

        return send

    with pytest.raises(_Throttled):
        asyncio.run(send_with_fallback([candidate("a"), candidate("b")], retries=0, stream=None))
    assert calls == ["a", "b"]

    calls.clear()
    stream = StreamBuffer()
    stream.publish("Hel")
    with pytest.raises(_Throttled):
        asyncio.run(send_with_fallback([candidate("a"), candidate("b")], retries=2, stream=stream))
    assert calls == ["a"]


def test_langchain_moves_to_its_fallback_model_after_a_transient_failure() -> None:
    from kedi.agent_adapter.adapters import LangChainAdapter

    primary = _chat([_Throttled()])
    adapter = LangChainAdapter(primary, fallback_models=[_chat([{"count": 3}])], request_retries=0)
    assert _run(">> Count them: [count: int].\n= `count`\n", adapter) == 3
