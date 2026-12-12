"""Direct mode (#172) prepares a request as an agent run does, short of the loop (#359).

A direct request goes through ``Model.request`` itself, so everything an agent run does before
its requests must happen here too: the adapter's own instructions and system prompts, the
instruction parts a prompted model reads, the retry history a model can render, and Kedi's own
guards (Jev claims, hidden provider retries under a request budget).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from kedi.agent_adapter import PydanticAdapter
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program

COUNT = ">> Count them: [count: int].\n= `count`\n"


def _run(source: str, adapter: PydanticAdapter) -> Any:
    return compile_program(parse_program(source), adapter=adapter).run_main()


def _answer(info: AgentInfo, value: dict[str, Any]) -> ModelResponse:
    if info.output_tools:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, value)])
    return ModelResponse(parts=[TextPart(json.dumps(value))])


def test_a_prompted_model_reads_the_instructions_and_the_schema() -> None:
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.instructions or "")
        return ModelResponse(parts=[TextPart('{"count": 3}')])

    profile = ModelProfile(supports_tools=False, default_structured_output_mode="prompted")
    model = FunctionModel(respond, profile=profile)
    assert _run("> instructions: BE-TERSE\n" + COUNT, PydanticAdapter(model)) == 3
    assert "BE-TERSE" in seen[0]
    assert "Fill each" in seen[0]  # Kedi's template instructions
    assert '"count"' in seen[0]  # the schema a prompted model answers with


def test_the_adapters_own_instructions_and_system_prompt_reach_a_direct_request() -> None:
    seen: list[tuple[str, list[str]]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts = [
            str(part.content)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, SystemPromptPart)
        ]
        seen.append((info.instructions or "", prompts))
        return _answer(info, {"count": 3})

    adapter = PydanticAdapter(
        FunctionModel(respond), instructions="CTOR-INSTRUCTIONS", system_prompt="CTOR-SYSTEM"
    )
    assert _run("> instructions: BE-TERSE\n" + COUNT, adapter) == 3
    instructions, prompts = seen[0]
    assert "CTOR-INSTRUCTIONS" in instructions and "BE-TERSE" in instructions
    assert prompts == ["CTOR-SYSTEM"]


@pytest.mark.parametrize("mode", ["tool", "native", "prompted"])
def test_retries_send_a_text_answers_error_back_in_every_output_mode(mode: str) -> None:
    corrections: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[TextPart("three")])
        corrections.append(str(messages[-1]))
        return _answer(info, {"count": 3})

    profile = ModelProfile(
        supports_tools=mode == "tool",
        supports_json_schema_output=mode == "native",
        default_structured_output_mode=mode,
    )
    model = FunctionModel(respond, profile=profile)
    assert _run("> retries: 1\n" + COUNT, PydanticAdapter(model)) == 3
    assert len(corrections) == 1
    assert "three" in corrections[0] or "JSON" in corrections[0]


def test_a_claim_on_an_upstream_typesafe_model_holds_at_kedis_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai.models.typesafe import TypeSafeModel as UpstreamModel
    from typesafe_sdk import AsyncTypeSafeClient, NoulAnswer, SystemOneResponse, Usage

    async def system_one(self: Any, state: Any, questions: Any, **kwargs: Any) -> Any:
        answers = {key: NoulAnswer(noul=0.8) for key in questions}
        return SystemOneResponse(
            model="jev-latest", answers=answers, usage=Usage(input_tokens=1, output_tokens=1)
        )

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setattr(AsyncTypeSafeClient, "system_one", system_one)
    # A yes 0.8 likely is under Kedi's 0.85 threshold, though over the model's own 0.5.
    source = "> if: A claim\n  = yes\n> else:\n  = no\n"
    assert _run(source, PydanticAdapter(UpstreamModel("jev-latest"))) == "no"


def test_a_request_budget_refuses_hidden_provider_retries() -> None:
    calls: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(1)
        return _answer(info, {"count": 3})

    model = FunctionModel(respond)
    model.max_retries = 2  # type: ignore[attr-defined]  # an SDK that retries on its own
    source = "> budget:\n    request_limit: 5\n" + COUNT
    with pytest.raises(KediExecutionError, match="max_retries=0"):
        _run(source, PydanticAdapter(model))
    assert calls == []


def test_a_request_budget_refuses_hidden_retries_of_a_langchain_model() -> None:
    from langchain_openai import ChatOpenAI

    from kedi.agent_adapter import LangChainAdapter

    # Never reached: the budget refuses the SDK's own retries before any request.
    chat = ChatOpenAI(
        model="gpt-test", api_key="offline", base_url="http://127.0.0.1:9", max_retries=2
    )
    source = "> budget:\n    request_limit: 5\n" + COUNT
    with pytest.raises(KediExecutionError, match="max_retries=0"):
        compile_program(parse_program(source), adapter=LangChainAdapter(chat)).run_main()


def test_a_bound_program_runs_its_calls_as_an_agent(tmp_path: Any) -> None:
    # "Served and bound agents ... keep running the agent loop" (#172 decisions, 2026-12-06).
    import kedi

    names: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names.extend(tool.name for tool in info.function_tools)
        return _answer(info, {"count": 3})

    path = tmp_path / "tally.kedi"
    path.write_text(COUNT)
    kedi.configure(adapter=PydanticAdapter(FunctionModel(respond)), model=None)

    @kedi.bind(file=path)
    def tally() -> int: ...

    assert tally() == 3
    assert "read_artifact" in names  # an agent run's tools; one direct request has none


def _lookup(city: str) -> str:
    return city


def _computed() -> str:
    return "COMPUTED"


@pytest.mark.parametrize(
    ("options", "feature"),
    [
        ({"tools": [_lookup]}, "the adapter's own tools"),
        ({"instructions": _computed}, "instructions or system prompts computed by functions"),
        ({"codemode": True}, "the adapter's codemode"),
        (
            {"history_processor": lambda ctx: ctx.keep_recent_groups(1)},
            "the adapter's history_processor",
        ),
    ],
    ids=["tools", "computed-instructions", "codemode", "history-processor"],
)
def test_what_only_an_agent_run_uses_is_refused_in_direct_mode(
    options: dict[str, Any], feature: str
) -> None:
    # Nothing the adapter was built with is dropped silently by one request (K-AGENT-ONLY).
    adapter = PydanticAdapter(FunctionModel(lambda messages, info: _answer(info, {})), **options)
    with pytest.raises(KediExecutionError, match=f"{feature} is an agent-mode feature"):
        _run(COUNT, adapter)
    agent = compile_program(
        parse_program(COUNT),
        agent=PydanticAdapter(
            FunctionModel(lambda messages, info: _answer(info, {"count": 3})), **options
        ),
    )
    assert agent.run_main() == 3


def test_a_langchain_adapters_codemode_is_refused_in_direct_mode() -> None:
    from langchain_openai import ChatOpenAI

    from kedi.agent_adapter import LangChainAdapter

    chat = ChatOpenAI(model="gpt-test", api_key="offline", base_url="http://127.0.0.1:9")
    with pytest.raises(KediExecutionError, match="the adapter's codemode is an agent-mode feature"):
        compile_program(
            parse_program(COUNT), adapter=LangChainAdapter(chat, codemode=True)
        ).run_main()


@pytest.mark.parametrize(
    "selection",
    [
        "> agent: pydantic\n> adapter: pydantic\n",
        "> adapter: pydantic\n> agent: pydantic\n",
        # A definition between them makes no call: both still select for the same calls.
        "> agent: pydantic\n~Note(text: str)\n> adapter: pydantic\n",
    ],
    ids=["agent-first", "adapter-first", "definition-between"],
)
@pytest.mark.parametrize("scope", ["top", "procedure"])
def test_agent_wins_over_adapter_in_one_scope(selection: str, scope: str) -> None:
    # "Both in one scope: > agent: wins, because it decides the mode" (#172).
    names: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names.extend(tool.name for tool in info.function_tools)
        return _answer(info, {"count": 3})

    if scope == "top":
        source = selection + COUNT
    else:
        body = "".join(f"  {line}\n" for line in (selection + COUNT).splitlines())
        source = f"@tally() -> int:\n{body}\n= `tally()`\n"
    adapter = PydanticAdapter(FunctionModel(respond))
    assert compile_program(parse_program(source), adapter=adapter).run_main() == 3
    assert "read_artifact" in names  # an agent run


def test_an_output_type_from_a_profile_is_refused_in_direct_mode() -> None:
    # The editor reports > output: as K-AGENT-ONLY; the runtime refuses it too (#359).
    source = "> profile: p:\n    > output: int\n> use: p\n" + COUNT
    adapter = PydanticAdapter(FunctionModel(lambda messages, info: _answer(info, {"count": 3})))
    with pytest.raises(KediExecutionError, match="> output: is an agent-mode feature"):
        _run(source, adapter)


@pytest.mark.parametrize("first", ["direct", "agent"])
def test_one_history_lane_mixes_direct_and_agent_turns(first: str) -> None:
    # "A lane can mix direct and agent turns" (#172): agent mode's artifact tools do not start
    # another conversation (#359).
    seen: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(len(messages))
        fields = {"a": "one"} if len(seen) == 1 else {"b": "two"}
        return _answer(info, fields)

    # The first turn runs at top level, the second in a procedure of the other mode.
    second = "agent" if first == "direct" else "adapter"
    top = "" if first == "direct" else "> agent: pydantic\n"
    source = (
        f"> history: enabled\n@second() -> str:\n  > {second}: pydantic\n  >> Then [b].\n"
        f"  = `b`\n\n{top}>> First [a].\n= `second()`\n"
    )
    assert _run(source, PydanticAdapter(FunctionModel(respond))) == "two"
    assert seen[0] == 1 and seen[1] > 1  # the second request carries the first exchange


def _write_note(content: str) -> str:
    """Write a note."""
    return f"noted {content}"


def test_tool_reason_reaches_approval_in_direct_mode() -> None:
    import kedi
    from kedi.agent_adapter.approvals.policy import ApprovalDecision

    seen: list[tuple[bool, str | None]] = []
    schemas: list[dict[str, Any]] = []

    def approve(request: Any) -> ApprovalDecision:
        seen.append((request.tool_reason_enabled, request.reason))
        return ApprovalDecision.allow()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        schemas.append(info.output_tools[0].parameters_json_schema)
        call = {"tool": "write_note", "args": {"content": "x", "reason": "the user asked"}}
        return _answer(info, {"result": "ok", "kedi_tool_calls": [call]})

    def ask() -> str:
        """kedi
        > settings:
            tool_reason: enabled
        > approval: `approve`
        > use: write_note
        >> Write a note and report the [result].
        = <result>
        """

    query = kedi.query(
        adapter=PydanticAdapter(FunctionModel(respond)),
        env={"approve": approve, "write_note": _write_note},
    )(ask)
    assert query() == "ok"
    assert seen == [(True, "the user asked")]
    assert "reason" in json.dumps(schemas[0]["properties"]["kedi_tool_calls"])


def test_direct_mode_approves_every_call_before_running_any() -> None:
    # Part 2 of #172: every call is approved before any runs, so a denied call leaves the
    # others unrun (Q2).
    import kedi
    from kedi.agent_adapter.approvals.policy import ApprovalDecision

    ran: list[str] = []

    def logit(content: str) -> str:
        ran.append("logit")
        return content

    def danger(content: str) -> str:
        ran.append("danger")
        return content

    def approve(request: Any) -> ApprovalDecision:
        if request.tool_name == "danger":
            return ApprovalDecision.deny(reason="not today")
        return ApprovalDecision.allow()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _answer(info, {"a": {"content": "log"}, "b": {"content": "wipe"}})

    def ask() -> str:
        """kedi
        > approval: `approve`
        > use: logit
        > use: danger
        >> Do [a @logit] then [b @danger].
        = `a`
        """

    query = kedi.query(
        adapter=PydanticAdapter(FunctionModel(respond)),
        env={"approve": approve, "logit": logit, "danger": danger},
    )(ask)
    with pytest.raises(KediExecutionError, match="not today"):
        query()
    assert ran == []


def test_media_output_in_direct_mode_retries_only_what_retries_asks_for() -> None:
    # One request, as for any direct call: no hidden output retry (Q5).
    requests: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(1)
        return ModelResponse(parts=[TextPart("I cannot draw today.")])

    profile = ModelProfile(supports_image_output=True)
    adapter = PydanticAdapter(FunctionModel(respond, profile=profile))
    with pytest.raises(KediExecutionError):
        _run("> import: media\n[img: Image] << Draw a cat.\n= `img`\n", adapter)
    assert requests == [1]


def test_a_reason_that_is_not_text_is_an_answer_that_does_not_validate() -> None:
    from kedi.agent_adapter.direct import DirectAnswerError, direct_output, read_answer
    from kedi.agent_adapter.tools.specs import ToolSpec

    tool = ToolSpec(fn=_write_note, name="write_note", risk="mutating")
    output = direct_output(int, (tool,), tool_reason=True)
    call = {"tool": "write_note", "args": {"content": "x", "reason": 5}}
    with pytest.raises(DirectAnswerError, match="Tool reason must be a string"):
        read_answer(output, {"response": 1, "kedi_tool_calls": [call]}, answer="")


@pytest.mark.parametrize("second", ["direct", "agent"])
def test_the_adapters_system_prompt_stays_in_a_history_lane(second: str) -> None:
    prompts: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts.append(
            [
                str(part.content)
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, SystemPromptPart)
            ]
        )
        return _answer(info, {"a": "one"} if len(prompts) == 1 else {"b": "two"})

    selection = "> agent: pydantic\n  " if second == "agent" else ""
    source = (
        f"> history: enabled\n@later() -> str:\n  {selection}>> Then [b].\n  = `b`\n\n"
        ">> First [a].\n= `later()`\n"
    )
    adapter = PydanticAdapter(FunctionModel(respond), system_prompt="CTOR-SYSTEM")
    assert _run(source, adapter) == "two"
    assert prompts == [["CTOR-SYSTEM"], ["CTOR-SYSTEM"]]


@pytest.mark.parametrize("configured", ["env", "configure"])
def test_a_configured_model_leaves_an_adapter_instance_its_own_model(
    configured: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # KEDI_ADAPTER_MODEL and kedi.configure(model=) are for the adapters Kedi builds; an
    # adapter instance keeps its model unless the same call names one (Q1).
    import kedi

    def ask() -> int:
        """kedi
        [n: int] << Count them.
        = `n`
        """

    instance = PydanticAdapter(FunctionModel(lambda messages, info: _answer(info, {"response": 3})))
    if configured == "env":
        monkeypatch.setenv("KEDI_ADAPTER_MODEL", "test")
        kedi.configure(adapter=instance)
        assert kedi.query(ask)() == 3
    else:
        kedi.configure(model="test")
        assert kedi.query(adapter=instance)(ask)() == 3
    # Named in the same call, the model applies to the instance too.
    assert kedi.query(adapter=instance, model="test")(ask)() == 0


def test_a_configured_adapters_codemode_is_refused_in_direct_mode() -> None:
    # Constructor settings usually come through kedi.configure, behind a lazy adapter.
    import kedi

    def ask() -> int:
        """kedi
        [n: int] << Count them.
        = `n`
        """

    kedi.configure(adapter="pydantic", model="test", codemode=True)
    with pytest.raises(KediExecutionError, match="the adapter's codemode is an agent-mode feature"):
        kedi.query(ask)()
