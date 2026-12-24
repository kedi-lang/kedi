from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

import httpx
import pytest
from langchain_openai import ChatOpenAI

from kedi import RunBudget
from kedi.agent_adapter import LangChainAdapter
from kedi.agent_adapter.execution import use_async_owner_loop
from kedi.agent_adapter.invocation import InvocationUsage, observe_invocations
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program

TEMPLATE = ">> The code is [code: str].\n= `code`\n"
DELEGATION = """
> profile: analyst:
  > instructions: Return the requested field.
> profile: coordinator:
  > subagent: analyst
  > max_agents: 2
> use: coordinator
> task [job]: analyst:
  >> The investigation status is [investigation: str].
> await [result]: job
= `result.output.investigation`
"""
GOOD = {"task_summary": "Read evidence", "final_result": {"investigation": "checked"}}
MISNESTED = {"final_result": {"investigation": "checked", "task_summary": "Read evidence"}}
OVER_LIMIT = {**GOOD, "task_summary": "a" * 1001}


Api = Literal["chat", "responses"]
APIS = pytest.mark.parametrize("api", ["chat", "responses"])
"""Kedi asks for a typed answer through the text format on Chat Completions, and through the
output tool on the Responses API. Corrections work the same on both."""


def _output_tool(body: dict[str, Any]) -> str | None:
    """The output tool the request makes the model call; ``None`` when it asks for text."""
    if body.get("tool_choice") is None:
        return None
    return body["tools"][-1]["name"]


def _chat_reply(text: str, index: int, status: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl_{index}",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-5.2",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "length" if status == "incomplete" else "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def _responses_reply(tool: str | None, text: str, index: int, status: str) -> dict[str, Any]:
    output: dict[str, Any] = (
        {
            "type": "message",
            "id": f"msg_{index}",
            "role": "assistant",
            "status": status,
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
        if tool is None
        else {
            "type": "function_call",
            "id": f"fc_{index}",
            "call_id": f"call_{index}",
            "name": tool,
            "arguments": text,
            "status": status,
        }
    )
    return {
        "id": f"resp_{index}",
        "object": "response",
        "created_at": 0,
        "status": status,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "model": "gpt-5.2",
        "output": [output],
        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    }


def _respond(
    outputs: list[Any], requests: list[dict[str, Any]], *, status: str = "completed"
) -> Any:
    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        index = len(requests)
        output = outputs[min(index, len(outputs)) - 1]
        text = output if isinstance(output, str) else json.dumps(output)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json=_chat_reply(text, index, status))
        return httpx.Response(200, json=_responses_reply(_output_tool(body), text, index, status))

    return respond


async def _run(
    source: str,
    outputs: list[Any],
    requests: list[dict[str, Any]],
    usage: list[InvocationUsage],
    *,
    api: Api = "chat",
    output_retries: int = 1,
    status: str = "completed",
    run_budget: RunBudget | None = None,
    mode: str = "agent",
) -> Any:
    transport = httpx.MockTransport(_respond(outputs, requests, status=status))
    async with httpx.AsyncClient(transport=transport) as http:
        model = ChatOpenAI(
            model="gpt-5.2",
            api_key="offline-fixture",
            use_responses_api=api == "responses",
            max_retries=0,
            http_async_client=http,
        )
        with use_async_owner_loop(), observe_invocations(usage.append):
            runtime = compile_program(
                parse_program(source),
                **{
                    "adapter" if mode == "direct" else "agent": LangChainAdapter(
                        model, output_retries=output_retries
                    )
                },
                subagent_max_depth=1,
                subagent_max_concurrency=2,
                run_budget=run_budget,
            )
            try:
                return await asyncio.to_thread(runtime.run_main)
            finally:
                await runtime.aclose()


def _correction(request: dict[str, Any], failed_output: Any) -> str:
    """Check that a corrected request carries the failed output, and return its feedback."""
    failed_text = failed_output if isinstance(failed_output, str) else json.dumps(failed_output)
    if "messages" in request:
        failed, feedback = request["messages"][-2:]
        assert (failed["role"], failed["content"]) == ("assistant", failed_text)
    else:
        *earlier, reply, feedback = request["input"]
        # OpenAI refuses a request that leaves a call without a reply.
        assert (reply["type"], reply["call_id"]) == ("function_call_output", "call_1")
        if request.get("previous_response_id") is not None:
            # Responses continuation: the failed call is in the stored previous response.
            assert request["previous_response_id"] == "resp_1"
        else:
            failed = earlier[-1]
            assert (failed["type"], failed["call_id"]) == ("function_call", "call_1")
            assert failed["arguments"] == failed_text
    assert feedback["role"] == "user"
    return feedback["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial", "feedback"),
    [({"wrong": "x"}, "code: Field required"), ("The code is X7.", "Expecting value")],
    ids=["missing-field", "not-json"],
)
@APIS
async def test_typed_output_gets_one_counted_correction_turn(
    api: Api, initial: Any, feedback: str
) -> None:
    requests: list[dict[str, Any]] = []
    usage: list[InvocationUsage] = []

    assert await _run(TEMPLATE, [initial, {"code": "X7"}], requests, usage, api=api) == "X7"

    if api == "chat":
        assert requests[0]["response_format"]["type"] == "json_schema"
    else:
        assert requests[0]["tool_choice"] == "required"
        assert "format" not in requests[0].get("text", {})
    assert len(requests) == 2
    assert sum(item.requests for item in usage) == 2
    assert sum(item.input_tokens for item in usage) == 6
    assert feedback in _correction(requests[1], initial)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial", [GOOD, MISNESTED, OVER_LIMIT], ids=["good", "misnested", "over-limit"]
)
@APIS
async def test_subagent_output_is_corrected_against_its_json_schema(
    api: Api, initial: dict[str, Any]
) -> None:
    requests: list[dict[str, Any]] = []
    usage: list[InvocationUsage] = []

    assert await _run(DELEGATION, [initial, GOOD], requests, usage, api=api) == "checked"

    assert len(requests) == (1 if initial is GOOD else 2)
    assert sum(item.requests for item in usage) == len(requests)
    if initial is GOOD:
        return
    feedback = _correction(requests[1], initial)
    assert feedback.startswith("Subagent output does not match its JSON Schema:")
    if initial is MISNESTED:
        assert "'task_summary' is a required property" in feedback
        assert "'task_summary' was unexpected" in feedback
    else:
        assert "length 1001 exceeds maxLength 1000" in feedback


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "outputs", "output_retries", "error"),
    [
        (TEMPLATE, [{"wrong": "x"}, {"wrong": "y"}], 1, "validation error for _OutputModel"),
        (TEMPLATE, [{"wrong": "x"}, {"code": "X7"}], 0, "validation error for _OutputModel"),
        (TEMPLATE, ["not json", "still not json"], 1, "Failed to parse structured output"),
        (DELEGATION, [MISNESTED], 1, "'task_summary' was unexpected"),
        (DELEGATION, [MISNESTED, GOOD], 0, "'task_summary' was unexpected"),
    ],
    ids=[
        "typed-invalid-twice",
        "typed-uncorrected",
        "typed-unparsable-twice",
        "subagent-invalid-twice",
        "subagent-uncorrected",
    ],
)
@APIS
async def test_exhausted_corrections_report_the_original_validation_error(
    api: Api, source: str, outputs: list[Any], output_retries: int, error: str
) -> None:
    requests: list[dict[str, Any]] = []

    with pytest.raises(KediExecutionError, match=error):
        await _run(source, outputs, requests, [], api=api, output_retries=output_retries)

    assert len(requests) == output_retries + 1


@pytest.mark.asyncio
@APIS
async def test_correction_is_a_request_the_run_budget_admits(api: Api) -> None:
    requests: list[dict[str, Any]] = []

    with pytest.raises(KediExecutionError, match="Run request budget exhausted"):
        await _run(
            TEMPLATE,
            [{"wrong": "x"}, {"code": "X7"}],
            requests,
            [],
            api=api,
            run_budget=RunBudget(request_limit=1),
        )

    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["agent", "direct"])
async def test_truncated_output_is_reported_as_incomplete_not_corrected(mode: str) -> None:
    requests: list[dict[str, Any]] = []
    truncated = ['{"code": "X']

    with pytest.raises(KediExecutionError, match=r"incomplete \(reason: max_output_tokens\)"):
        await _run(
            TEMPLATE, truncated, requests, [], api="responses", status="incomplete", mode=mode
        )

    assert len(requests) == 1


def _cut_off(*, text: str | None) -> dict[str, Any]:
    """A reply that OpenAI stopped after a hundred items, none of them a call."""

    reply = _responses_reply(None, text or "", 0, "incomplete")
    if text is None:
        reply["output"] = [
            {
                "type": "reasoning",
                "id": f"rs_{n}",
                "summary": [],
                "encrypted_content": f"sealed {n}",
            }
            for n in range(2)
        ]
    return {**reply, "incomplete_details": {"reason": "max_messages"}}


async def _run_after_a_cut_off_reply(
    source: str, requests: list[dict[str, Any]], *, text: str | None, output_retries: int = 1
) -> Any:
    answers = _respond([{"code": "X7"} if source == TEMPLATE else GOOD], requests)

    def respond(request: httpx.Request) -> httpx.Response:
        answer = answers(request)
        return httpx.Response(200, json=_cut_off(text=text)) if len(requests) == 1 else answer

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        model = ChatOpenAI(
            model="gpt-5.2",
            api_key="offline-fixture",
            use_responses_api=True,
            max_retries=0,
            http_async_client=http,
        )
        with use_async_owner_loop():
            runtime = compile_program(
                parse_program(source),
                agent=LangChainAdapter(model, output_retries=output_retries),
                subagent_max_depth=1,
                subagent_max_concurrency=2,
            )
            try:
                return await asyncio.to_thread(runtime.run_main)
            finally:
                await runtime.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [None, "The code is"], ids=["only-reasoning", "text"])
@pytest.mark.parametrize("source", [TEMPLATE, DELEGATION], ids=["template", "subagent"])
async def test_a_reply_cut_off_before_its_call_is_asked_for_again(
    source: str, text: str | None
) -> None:
    """Live, gpt-6-luna wrote a hundred reasoning items after its last tool result, and OpenAI ended
    the response (``max_messages``): the run failed, where Pydantic AI asks again."""

    requests: list[dict[str, Any]] = []
    answer = await _run_after_a_cut_off_reply(source, requests, text=text)

    assert answer == ("X7" if source == TEMPLATE else "checked")
    assert len(requests) == 2
    *_, feedback = requests[1]["input"]
    assert feedback["role"] == "user"
    assert "did not include the required structured output" in feedback["content"]


@pytest.mark.asyncio
async def test_a_reply_cut_off_before_its_call_says_so_past_the_corrections() -> None:
    requests: list[dict[str, Any]] = []
    with pytest.raises(KediExecutionError, match=r"incomplete \(reason: max_messages\)"):
        await _run_after_a_cut_off_reply(TEMPLATE, requests, text=None, output_retries=0)
    assert len(requests) == 1


@pytest.mark.parametrize("output_retries", [-1, True, 1.5])
def test_output_retries_must_be_a_non_negative_integer(output_retries: Any) -> None:
    with pytest.raises(ValueError, match="output_retries must be a non-negative integer"):
        LangChainAdapter(output_retries=output_retries)


@pytest.mark.asyncio
@APIS
async def test_a_retries_directive_replaces_the_adapters_corrections(api: Api) -> None:
    requests: list[dict[str, Any]] = []
    bad = {"wrong": "x"}
    outputs = [bad, bad, {"code": "X7"}]
    assert await _run("> retries: 2\n" + TEMPLATE, outputs, requests, [], api=api) == "X7"
    assert len(requests) == 3


@pytest.mark.asyncio
async def test_a_business_call_beside_an_unparsable_output_call_runs_first() -> None:
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        index = len(bodies)
        output_tool = _output_tool(body)
        assert output_tool is not None
        reply = _responses_reply(output_tool, "The code is X7.", index, "completed")
        if index == 1:
            lookup = _responses_reply("lookup", '{"key": "k"}', 0, "completed")["output"][0]
            reply["output"].insert(0, lookup)
        else:
            reply["output"][0]["arguments"] = '{"code": "X7"}'
        return httpx.Response(200, json=reply)

    source = (
        "@lookup(key: str) -> str:\n  > tool:\n    risk: read_only\n  = code for <key>\n"
        "> use: lookup\n" + TEMPLATE
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        model = ChatOpenAI(
            model="gpt-5.2",
            api_key="offline-fixture",
            use_responses_api=True,
            max_retries=0,
            http_async_client=http,
        )
        with use_async_owner_loop():
            runtime = compile_program(parse_program(source), agent=LangChainAdapter(model))
            try:
                assert await asyncio.to_thread(runtime.run_main) == "X7"
            finally:
                await runtime.aclose()

    [_, second] = bodies
    calls = [item["call_id"] for item in second["input"] if item.get("type") == "function_call"]
    replies = {
        item["call_id"]: item["output"]
        for item in second["input"]
        if item.get("type") == "function_call_output"
    }
    # The business call ran, and every call has its reply, the unparsable one its error.
    assert sorted(calls) == sorted(replies) == ["call_0", "call_1"]
    assert replies["call_0"] == "code for k"
    assert "Expecting value" in replies["call_1"]
    assert "Expecting value" in second["input"][-1]["content"]
