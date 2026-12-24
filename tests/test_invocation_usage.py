"""Unmeasured usage is unknown, not zero (#197, Q1)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from langchain_openai import ChatOpenAI
from pydantic_ai.usage import UsageLimits

from kedi.agent_adapter.adapters.claude.messages import _claude_invocation_usage
from kedi.agent_adapter.adapters.codex.adapter import _codex_invocation_usage
from kedi.agent_adapter.adapters.jsonrpc.adapter import _usage
from kedi.agent_adapter.adapters.langchain.messages import _langchain_invocation_usage
from kedi.agent_adapter.adapters.langchain.runtime import _require_no_token_limits
from kedi.agent_adapter.invocation import InvocationUsage
from kedi.agent_adapter.telemetry import _set_token_attributes
from kedi.errors import KediExecutionError

UNKNOWN = InvocationUsage.unmeasured()


def test_an_unmeasured_count_stays_unknown_through_sums() -> None:
    measured = InvocationUsage(requests=1, input_tokens=10, output_tokens=2, total_tokens=12)
    assert (InvocationUsage() + measured) == measured
    total = InvocationUsage() + measured + UNKNOWN
    assert total.requests == 2
    assert (total.input_tokens, total.output_tokens, total.total_tokens) == (None, None, None)
    assert UNKNOWN.uncached_input_tokens is None
    # An unknown cache count never lowers the input that was sent.
    assert InvocationUsage(input_tokens=10, cache_read_tokens=None).uncached_input_tokens == 10
    assert InvocationUsage(input_tokens=10, cache_read_tokens=4).uncached_input_tokens == 6


def test_a_bridge_count_it_left_out_is_unknown() -> None:
    assert _usage(None) == UNKNOWN
    assert _usage({"requests": 2, "inputTokens": 5, "outputTokens": 1}) == InvocationUsage(
        requests=2,
        input_tokens=5,
        cache_read_tokens=None,
        cache_write_tokens=None,
        output_tokens=1,
        total_tokens=6,
    )
    partial = _usage({"inputTokens": 5, "outputTokens": True, "totalTokens": -1})
    assert (partial.requests, partial.input_tokens) == (1, 5)
    assert (partial.output_tokens, partial.total_tokens) == (None, None)


@pytest.mark.parametrize(
    ("details", "written"),
    [
        # The aggregate alone: what langchain-anthropic gives for a streamed response.
        ({"cache_read": 0, "cache_creation": 4096}, 4096),
        # The per-TTL keys, with the aggregate zeroed: a non-streaming response.
        (
            {
                "cache_read": 0,
                "cache_creation": 0,
                "ephemeral_5m_input_tokens": 4000,
                "ephemeral_1h_input_tokens": 96,
            },
            4096,
        ),
        # No cache at all.
        ({"cache_read": 0}, 0),
    ],
)
def test_a_direct_langchain_request_reports_the_cache_it_wrote(
    details: dict[str, int], written: int
) -> None:
    """A direct request read a response's usage by hand and left the cache writes out, so it
    reported 0 written tokens after Anthropic wrote the cache (#458). It reads the usage as an
    agent request does."""
    from kedi.agent_adapter.invocation import observe_invocations
    from kedi.lang import compile_program, parse_program

    usage = {
        "input_tokens": 4100,
        "output_tokens": 2,
        "total_tokens": 4102,
        "input_token_details": details,
    }
    reported: list[InvocationUsage] = []
    with observe_invocations(reported.append):
        runtime = compile_program(
            parse_program("[answer] << Say OK.\n= <answer>\n"), adapter=_direct_langchain(usage)
        )
        assert runtime.run_main() == "OK"
    assert reported == [
        InvocationUsage(
            requests=1,
            input_tokens=4100,
            cache_read_tokens=0,
            cache_write_tokens=written,
            output_tokens=2,
            total_tokens=4102,
        )
    ]


def test_a_direct_langchain_request_without_usage_reports_unknown_counts() -> None:
    from kedi.agent_adapter.invocation import observe_invocations
    from kedi.lang import compile_program, parse_program

    reported: list[InvocationUsage] = []
    with observe_invocations(reported.append):
        runtime = compile_program(
            parse_program("[answer] << Say OK.\n= <answer>\n"), adapter=_direct_langchain(None)
        )
        assert runtime.run_main() == "OK"
    assert reported == [UNKNOWN]


def _direct_langchain(usage: dict[str, Any] | None) -> Any:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from kedi.agent_adapter.adapters import LangChainAdapter

    class Answering(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "answering"

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any):
            message = AIMessage(content="OK", usage_metadata=usage)  # type: ignore[arg-type]
            return ChatResult(generations=[ChatGeneration(message=message)])

    return LangChainAdapter(Answering())


def test_adapters_without_usage_report_unknown_counts() -> None:
    assert _langchain_invocation_usage(None) == UNKNOWN
    assert _langchain_invocation_usage({"messages": "text"}) == UNKNOWN
    no_metadata = SimpleNamespace(usage_metadata=None)
    assert _langchain_invocation_usage({"messages": [no_metadata]}) == UNKNOWN
    assert _claude_invocation_usage(SimpleNamespace(usage=None, num_turns=3)) == (
        InvocationUsage.unmeasured(requests=3)
    )
    turn: dict[str, Any] = {"toolCalls": 2}
    assert _codex_invocation_usage(SimpleNamespace(turn=turn)) == InvocationUsage.unmeasured(  # pyright: ignore[reportArgumentType]
        tool_calls=2
    )


def test_langchain_refuses_a_token_limit_it_cannot_count() -> None:
    _require_no_token_limits(UsageLimits(request_limit=3))
    with pytest.raises(KediExecutionError, match="total_tokens_limit cannot be enforced"):
        _require_no_token_limits(UsageLimits(total_tokens_limit=100))


def test_telemetry_leaves_unmeasured_counts_off_the_span() -> None:
    attributes: dict[str, Any] = {}
    span = SimpleNamespace(set_attribute=attributes.__setitem__)
    _set_token_attributes(span, UNKNOWN)  # pyright: ignore[reportArgumentType]
    assert attributes == {}
    _set_token_attributes(span, InvocationUsage(input_tokens=3, output_tokens=1))  # pyright: ignore[reportArgumentType]
    assert attributes["gen_ai.usage.input_tokens"] == 3
    assert attributes["kedi.usage.uncached_input_tokens"] == 3


def test_langchain_counts_anthropic_cache_writes_reported_per_ttl() -> None:
    # langchain-anthropic zeroes cache_creation and reports the writes under their TTL.
    message = SimpleNamespace(
        usage_metadata={
            "input_tokens": 11316,
            "output_tokens": 15,
            "total_tokens": 11331,
            "input_token_details": {
                "cache_read": 0,
                "cache_creation": 0,
                "ephemeral_5m_input_tokens": 11312,
                "ephemeral_1h_input_tokens": 0,
            },
        }
    )
    usage = _langchain_invocation_usage({"messages": [message]})
    assert (usage.cache_read_tokens, usage.cache_write_tokens) == (0, 11312)


@pytest.mark.parametrize("tier", ["default", "flex", "priority"])
@pytest.mark.parametrize("responses", [True, False], ids=["responses", "chat"])
def test_langchain_counts_cached_tokens_of_every_openai_service_tier(
    tier: str, responses: bool
) -> None:
    """langchain-openai puts the tier that answered before the names of these counts."""
    reply = {"id": "r1", "model": "gpt-6.3-astra", "service_tier": tier}
    cached = {"cached_tokens": 900, "cache_write_tokens": 40}
    if responses:
        text = {"type": "output_text", "text": "fig", "annotations": []}
        said = {"type": "message", "id": "m1", "role": "assistant", "status": "completed"}
        reply |= {"object": "response", "created_at": 0, "output": [said | {"content": [text]}]}
        reply |= {"parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
        counts = {"input_tokens": 1000, "output_tokens": 5, "input_tokens_details": cached}
        counts["output_tokens_details"] = {"reasoning_tokens": 0}
    else:
        said = {"index": 0, "finish_reason": "stop"}
        said["message"] = {"role": "assistant", "content": "fig"}
        reply |= {"object": "chat.completion", "created": 0, "choices": [said]}
        counts = {"prompt_tokens": 1000, "completion_tokens": 5, "prompt_tokens_details": cached}
    reply["usage"] = counts | {"total_tokens": 1005}
    answers = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    with httpx.Client(transport=answers) as client:
        chat = ChatOpenAI(  # pyright: ignore[reportCallIssue]
            model="gpt-6.3-astra",
            api_key="test",  # pyright: ignore[reportArgumentType]
            http_client=client,
            use_responses_api=responses,
        )
        message = chat.invoke("Name a fruit.")

    usage = _langchain_invocation_usage({"messages": [message]})
    assert (usage.cache_read_tokens, usage.cache_write_tokens) == (900, 40)
    assert usage.uncached_input_tokens == 100
