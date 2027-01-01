"""Which of OpenAI's two APIs an ``openai/`` ID uses, the same on Pydantic AI and LangChain.

OpenAI's newer models take tools while they reason only on the Responses API, so an
``openai/<model>`` ID uses it. Another server with OpenAI's API may serve Chat Completions only.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from openai import AsyncOpenAI
from pydantic_ai.models import infer_model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.realtime.openai import OpenAIRealtimeModel

from kedi.agent_adapter.adapters import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.adapters.pydantic.compat import effective_model, model_from_id
from kedi.agent_adapter.adapters.pydantic.realtime import is_realtime_model
from kedi.agent_adapter.adapters.pydantic.speech import realtime_model
from kedi.agent_adapter.models import is_openai_endpoint, openai_api, pydantic_model_id
from kedi.agent_profile import AgentProfile
from kedi.lang import compile_program, parse_program

OPENAI = "https://api.openai.com/v1"
LOCAL = "http://127.0.0.1:9/v1"


@pytest.fixture(autouse=True)
def _openai_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)


@pytest.mark.parametrize(
    ("name", "base_url", "api"),
    [
        ("gpt-6-luna", None, "responses"),
        ("gpt-4o", OPENAI, "responses"),
        ("gpt-6-luna", "https://eu.api.openai.com/v1", "responses"),
        # Another server: vLLM, Ollama, a proxy.
        ("gpt-6-luna", LOCAL, "chat"),
        # Their audio and their web search work on Chat Completions.
        ("gpt-audio", None, "chat"),
        ("gpt-4o-search-preview", None, "chat"),
        # Takes audio on the Responses API.
        ("gpt-6.3-astra", None, "responses"),
    ],
)
def test_the_api_of_a_plain_openai_id(name: str, base_url: str | None, api: str) -> None:
    assert openai_api(name, base_url) == api


@pytest.mark.parametrize("base_url", [None, "", OPENAI, "https://eu.api.openai.com/v1", LOCAL])
def test_both_adapters_judge_the_address_their_client_calls(
    base_url: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if base_url is not None:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    on_openai = base_url != LOCAL

    model = effective_model(PydanticAdapter("openai/gpt-6-luna"))
    assert isinstance(model, OpenAIResponsesModel if on_openai else OpenAIChatModel)
    assert is_openai_endpoint(model.base_url) is on_openai

    chat = LangChainAdapter("openai/gpt-6-luna")._chat_model_for_run()
    # On another server LangChain picks the API of each request, as before.
    assert chat.use_responses_api is (True if on_openai else None)


@pytest.mark.parametrize(
    "settings", [{}, {"base_url": LOCAL}], ids=["OPENAI_API_BASE", "base_url setting"]
)
def test_langchains_own_ways_to_name_another_server_count(
    settings: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    if not settings:
        monkeypatch.setenv("OPENAI_API_BASE", LOCAL)
    chat = LangChainAdapter("openai/gpt-6-luna", model_settings=settings)._chat_model_for_run()
    assert chat.use_responses_api is None


@pytest.mark.parametrize("base_url", [None, LOCAL])
@pytest.mark.parametrize(
    ("prefix", "model_type", "responses"),
    [
        ("openai-responses", OpenAIResponsesModel, True),
        ("openai-chat", OpenAIChatModel, False),
    ],
)
@pytest.mark.parametrize("separator", ["/", ":"])
def test_an_id_can_name_the_api(
    base_url: str | None,
    prefix: str,
    model_type: type[Any],
    responses: bool,
    separator: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if base_url is not None:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    model_id = f"{prefix}{separator}gpt-6-luna"

    assert isinstance(infer_model(pydantic_model_id(model_id)), model_type)
    chat = LangChainAdapter(model_id)._chat_model_for_run()
    assert (chat.model_name, chat.use_responses_api) == ("gpt-6-luna", responses)


def test_the_embedding_hosts_own_choice_on_langchain_stands() -> None:
    adapter = LangChainAdapter("openai/gpt-6-luna", model_settings={"use_responses_api": False})
    assert adapter._chat_model_for_run().use_responses_api is False


def test_a_fallback_and_a_profile_model_follow_the_same_rule() -> None:
    adapter = PydanticAdapter("openai-chat/gpt-4o")
    fallback = model_from_id(adapter._resolve_model("openai/gpt-6-luna"))
    assert isinstance(fallback, OpenAIResponsesModel)
    with adapter.profile_override(AgentProfile(model="openai/gpt-6-luna")):
        assert isinstance(effective_model(adapter), OpenAIResponsesModel)
    assert isinstance(effective_model(adapter), OpenAIChatModel)

    langchain = LangChainAdapter("openai-chat/gpt-4o")
    with langchain.profile_override(AgentProfile(model="openai/gpt-6-luna")):
        assert langchain._chat_model_for_run().use_responses_api is True
    assert langchain._chat_model_for_run().use_responses_api is False


@pytest.mark.parametrize("prefix", ["openai/", "openai-chat/", "openai-responses:"])
def test_an_openai_realtime_model_is_openais_whatever_api_the_id_names(prefix: str) -> None:
    # A `> session` builds the realtime model from the profile's ID, a speech call from the model.
    model_id = f"{prefix}gpt-realtime"
    assert is_realtime_model(model_id)
    adapter = PydanticAdapter("openai/gpt-4o")
    for model in (adapter._resolve_model(model_id), effective_model(PydanticAdapter(model_id))):
        realtime = realtime_model(model)
        assert isinstance(realtime, OpenAIRealtimeModel)
        assert realtime.model_name == "gpt-realtime"


def _reply(body: dict[str, Any], index: int) -> dict[str, Any]:
    """A Responses API reply as OpenAI gives it: encrypted reasoning only when asked for, and a
    call when the request forces one."""
    reasoning: dict[str, Any] = {"type": "reasoning", "id": f"rs_{index}", "summary": []}
    if "reasoning.encrypted_content" in (body.get("include") or []):
        reasoning["encrypted_content"] = "sealed"
    answer: dict[str, Any] = (
        {
            "type": "function_call",
            "id": f"fc_{index}",
            "call_id": f"call_{index}",
            "name": body["tools"][-1]["name"],
            "arguments": json.dumps({"code": f"X{index}"}),
            "status": "completed",
        }
        if body.get("tool_choice") == "required"
        else {
            "type": "message",
            "id": f"msg_{index}",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": f"answer {index}", "annotations": []}],
        }
    )
    return {
        "id": f"resp_{index}",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-6-luna",
        "store": body.get("store", True),
        "output": [reasoning, answer],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


def _chat_reply(index: int) -> dict[str, Any]:
    return {
        "id": f"chatcmpl_{index}",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-6-luna",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": f"answer {index}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


TEXT_TURNS = "[a] << One.\n[b] << Two.\n= <b>\n"


def _conversation(
    backend: str,
    *,
    model: str = "openai/gpt-6-luna",
    settings: str = "",
    base_url: str = OPENAI,
    turns: str = TEXT_TURNS,
    result: str = "answer 2",
    mode: str = "agent",
    **options: Any,
) -> list[tuple[str, dict[str, Any]]]:
    """The URL and body of each request of an agent's conversation; nothing is sent."""

    seen: list[tuple[str, dict[str, Any]]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((str(request.url), body))
        chat = request.url.path.endswith("/chat/completions")
        return httpx.Response(200, json=_chat_reply(len(seen)) if chat else _reply(body, len(seen)))

    transport = httpx.MockTransport(handle)
    client = httpx.AsyncClient(transport=transport)
    build = AsyncOpenAI.__init__
    with pytest.MonkeyPatch.context() as patch:
        # The client Pydantic AI builds for an ID sends nothing either.
        patch.setattr(
            AsyncOpenAI,
            "__init__",
            lambda sdk, **given: build(sdk, **{**given, "http_client": client}),
        )
        adapter: Any = PydanticAdapter(model, **options)
        if backend == "langchain":
            adapter = LangChainAdapter(
                model,
                model_settings={"base_url": base_url},
                http_client=httpx.Client(transport=transport),
                http_async_client=client,
                **options,
            )
        runtime = compile_program(
            parse_program(f"> history: enabled\n{settings}{turns}"), **{mode: adapter}
        )
        try:
            assert runtime.run_main() == result
        finally:
            runtime.artifacts.close()
    return seen


UNSTORED = "> settings:\n  store: false\n"


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
@pytest.mark.parametrize("mode", ["agent", "adapter"])
def test_storage_is_openais_default_unless_the_program_says(backend: str, mode: str) -> None:
    for _url, body in _conversation(backend, mode=mode):
        assert "store" not in body
    for store in (True, False):
        settings = f"> settings:\n  store: {str(store).lower()}\n"
        for _url, body in _conversation(backend, mode=mode, settings=settings):
            assert body["store"] is store


def test_langchain_sends_an_openai_id_to_the_responses_api() -> None:
    [first, second] = _conversation("langchain")
    assert first[0] == second[0] == f"{OPENAI}/responses"
    # OpenAI stored the first answer, so the second turn continues from it.
    assert second[1]["previous_response_id"] == "resp_1"


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
def test_store_false_keeps_a_conversation_off_openais_storage(backend: str) -> None:
    [first, second] = _conversation(backend, settings=UNSTORED)
    assert first[1]["store"] is second[1]["store"] is False
    # Nothing is stored to continue from: the turn sends the history itself, and no item
    # that only the storage could resolve.
    assert "previous_response_id" not in second[1]
    history = json.dumps(second[1]["input"])
    assert "One." in history and "answer 1" in history
    for item in second[1]["input"]:
        assert item.get("type") != "reasoning" or item["encrypted_content"] == "sealed"
    # The model still reads its own reasoning.
    assert "reasoning" in [item.get("type") for item in second[1]["input"]]


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
def test_a_conversation_goes_on_when_store_changes(backend: str) -> None:
    unstored = "  > settings:\n    store: false\n"
    turns = f"""@one() -> str:
{unstored}  [x] << One.
  = <x>
@two() -> str:
  [x] << Two.
  [y] << Three.
  = <y>
@four() -> str:
{unstored}  [x] << Four.
  = <x>
[a] = `one()`
[b] = `two()`
= <`four()`>
"""
    bodies = [body for _, body in _conversation(backend, turns=turns, result="answer 4")]

    assert [body.get("store") for body in bodies] == [False, None, None, False]
    # OpenAI can continue only from a response it kept: the second, in the third request.
    kept = "resp_2" if backend == "langchain" else None
    assert [body.get("previous_response_id") for body in bodies] == [None, None, kept, None]
    assert all(said in json.dumps(bodies[1]["input"]) for said in ("One.", "answer 1"))
    assert all(said in json.dumps(bodies[3]["input"]) for said in ("One.", "answer 2", "Three."))


@pytest.mark.filterwarnings("ignore:History processing can change earlier messages")
@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
@pytest.mark.parametrize("settings", ["", UNSTORED], ids=["stored", "unstored"])
def test_a_finished_turn_leaves_the_history_with_its_reasoning(backend: str, settings: str) -> None:
    requests = _conversation(
        backend,
        settings=settings,
        turns="".join(f"[a{n}] << Question {n}.\n" for n in range(1, 6)) + "= <a5>\n",
        result="answer 5",
        history_processor=lambda ctx: ctx.keep_recent_groups(1),
    )
    last = requests[-1][1]
    sent = json.dumps(last["input"])
    assert [n for n in range(1, 6) if f"Question {n}." in sent] == [4, 5]
    assert [n for n in range(1, 6) if f"answer {n}" in sent] == [4]
    assert [item["id"] for item in last["input"] if item.get("type") == "reasoning"] == ["rs_4"]
    assert "previous_response_id" not in last


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
def test_a_model_without_reasoning_is_not_asked_for_it(backend: str) -> None:
    [first, _second] = _conversation(backend, model="openai/gpt-4o", settings=UNSTORED)
    assert first[1]["store"] is False
    assert not first[1].get("include")


@pytest.mark.parametrize("backend", ["pydantic", "langchain"])
@pytest.mark.parametrize("store", [True, False])
def test_a_typed_turn_leaves_no_call_without_its_output(backend: str, store: bool) -> None:
    # OpenAI refuses such a request, whether the call is in the input or in the stored response.
    [_, second] = _conversation(
        backend,
        settings=f"> settings:\n  store: {str(store).lower()}\n",
        turns=">> The code is [code: str].\n>> The code is now [code: str].\n= <code>\n",
        result="X2",
    )
    items = second[1]["input"]
    calls = [item["call_id"] for item in items if item.get("type") == "function_call"]
    outputs = [item["call_id"] for item in items if item.get("type") == "function_call_output"]
    continues = second[1].get("previous_response_id") == "resp_1"
    assert continues is (store and backend == "langchain")
    assert outputs == ["call_1"]
    assert calls == ([] if continues else ["call_1"])


@pytest.mark.parametrize("model", ["anthropic/claude-sonnet-5-5", None], ids=["by-id", "object"])
def test_store_is_left_out_for_another_provider(
    model: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    claude = ChatAnthropic(model_name="claude-sonnet-5-5", api_key="test")  # pyright: ignore[reportCallIssue]
    adapter = LangChainAdapter(model or claude)
    with adapter.profile_override(AgentProfile(settings={"store": False, "max_tokens": 64})):
        chat = adapter._chat_model_for_run()
    payload = chat._get_request_payload([("user", "hi")])
    assert payload["max_tokens"] == 64
    assert "store" not in payload


def test_a_conversation_on_another_server_stays_on_chat_completions() -> None:
    [first, second] = _conversation("langchain", model="openai/llama-4", base_url=LOCAL)
    assert first[0] == second[0] == f"{LOCAL}/chat/completions"
    assert "prompt_cache_key" not in second[1]


def test_a_conversation_on_a_named_chat_completions_model_does_not_continue_from_storage() -> None:
    [first, second] = _conversation("langchain", model="openai-chat/gpt-6-luna")
    assert first[0] == second[0] == f"{OPENAI}/chat/completions"
    assert second[1]["prompt_cache_key"] == first[1]["prompt_cache_key"]
    assert "previous_response_id" not in second[1]


def test_settings_only_chat_completions_takes() -> None:
    settings = {"seed": 7, "presence_penalty": 0.5, "temperature": 0.2}
    with pytest.warns(UserWarning, match="takes no presence_penalty, seed, so gpt-4o runs"):
        chat = LangChainAdapter("openai/gpt-4o", model_settings=settings)._chat_model_for_run()
    assert (chat.seed, chat.presence_penalty, chat.temperature) == (None, None, 0.2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        named = LangChainAdapter("openai-chat/gpt-4o", model_settings=settings)
        chat = named._chat_model_for_run()
    assert (chat.seed, chat.presence_penalty, chat.temperature) == (7, 0.5, 0.2)
