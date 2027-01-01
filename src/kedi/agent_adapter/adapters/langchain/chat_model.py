"""The chat model a model ID names on LangChain, set up as Kedi runs it."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from inspect import signature
from typing import Any

from kedi.agent_adapter.direct import NO_TOOL_DESCRIPTION, NO_TOOL_NAME
from kedi.agent_adapter.models import (
    OpenAIApi,
    is_openai_endpoint,
    keeps_encrypted_reasoning,
    openai_api,
    without_sdk_retries,
)
from kedi.agent_adapter.prefix_cache import openai_base_url

from .media import langchain_media_provider
from .structured import as_earlier_claude, with_native_output

_PARALLEL = "parallel_tool_calls"
_ENCRYPTED_REASONING = "reasoning.encrypted_content"

_OPENAI_APIS: Mapping[str, OpenAIApi] = {"openai-chat": "chat", "openai-responses": "responses"}

# What a program can set that OpenAI takes on Chat Completions alone, by ChatOpenAI's field names.
_CHAT_COMPLETIONS_SETTINGS = (
    "frequency_penalty",
    "logit_bias",
    "presence_penalty",
    "seed",
    "stop",
)


def chat_model_from_id(model_id: str, settings: Mapping[str, Any]) -> Any:
    """Build the chat model ``model_id`` names, with ``settings`` as its constructor arguments."""

    try:
        from langchain.chat_models import init_chat_model
    except ImportError as exc:
        raise ModuleNotFoundError(
            "LangChainAdapter requires langchain optional dependencies. "
            "Install with: uv add 'kedi[langchain]'"
        ) from exc
    provider, _, name = model_id.partition(":")
    api = _OPENAI_APIS.get(provider)
    given = {key: value for key, value in settings.items() if key != "store"}
    chat = as_earlier_claude(
        with_native_output(init_chat_model(model_id if api is None else f"openai:{name}", **given)),
        max_tokens_given="max_tokens" in settings,
    )
    if "store" in settings and stores_answers(chat):
        chat = chat.model_copy(update={"store": settings["store"]})
    if type(chat).__name__ == "ChatOpenAI":
        chat = _keeping_reasoning(_on_openai_api(chat, api))
    # Kedi built this model, so its request retries own the model's retries
    # (docs/MODEL_REQUEST_RETRIES.md); a `max_retries` setting keeps the SDK's own.
    return chat if "max_retries" in settings else without_sdk_retries(chat)


def tool_call_settings(chat: Any) -> tuple[Any, dict[str, Any]]:
    """``chat`` without the ``parallel_tool_calls`` setting, and the setting for its ``bind_tools``.

    The setting reaches the model with the constructor's arguments, which go into every request as
    they are: Anthropic's SDK refuses the name, and OpenAI's API refuses it without tools. A model
    class whose ``bind_tools`` takes the setting writes it as its provider spells it."""

    given = getattr(chat, "model_kwargs", None) or {}
    if _PARALLEL not in given or _PARALLEL not in signature(type(chat).bind_tools).parameters:
        return chat, {}
    others = {key: value for key, value in given.items() if key != _PARALLEL}
    return chat.model_copy(update={"model_kwargs": others}), {_PARALLEL: given[_PARALLEL]}


def closed_tool(chat: Any, messages: Sequence[Any]) -> tuple[Any, list[dict[str, Any]]]:
    """``chat`` and the tool to bind for a request that offers none.

    Claude's APIs refuse tool calls in the messages of a request without tools, so it gets one
    that is not to be called. Another model, and messages without calls, get no tool."""

    provider = langchain_media_provider(chat)
    if provider not in {"anthropic", "bedrock"} or not any(
        getattr(message, "tool_calls", None) for message in messages
    ):
        return chat, []
    if provider == "anthropic":  # Bedrock Converse has no way to say that none may be called.
        kwargs = {**chat.model_kwargs, "tool_choice": {"type": "none"}}
        chat = chat.model_copy(update={"model_kwargs": kwargs})
    tool = {
        "name": NO_TOOL_NAME,
        "description": NO_TOOL_DESCRIPTION,
        "input_schema": {"type": "object", "properties": {}},
    }
    return chat, [tool]


def stores_answers(chat: Any) -> bool:
    """Whether the ``store`` setting is this model's: OpenAI's and those with its API. Another
    provider refuses a request that names it."""
    return "store" in (getattr(type(chat), "model_fields", None) or {})


def _keeping_reasoning(chat: Any) -> Any:
    """With ``store: false`` OpenAI keeps nothing, so a model's reasoning has to come back to it
    encrypted. Pydantic AI asks for that by itself."""

    if chat.use_responses_api is not True or chat.store is not False:
        return chat
    include: list[str] = list(chat.include or ())
    if keeps_encrypted_reasoning(chat.model_name) and _ENCRYPTED_REASONING not in include:
        include.append(_ENCRYPTED_REASONING)
    return chat.model_copy(update={"include": include or None})


def _on_openai_api(chat: Any, api: OpenAIApi | None) -> Any:
    """``chat`` on the API its ID names, else on the one Kedi picks for it, as on the Pydantic AI
    adapter. On another server than OpenAI's, LangChain picks the API of each request."""

    if chat.use_responses_api is not None:
        return chat  # the embedding host picked it
    base_url = openai_base_url(chat)
    if api is None and is_openai_endpoint(base_url):
        api = openai_api(chat.model_name, base_url)
    if api != "responses":
        return chat if api is None else chat.model_copy(update={"use_responses_api": False})
    ignored = [name for name in _CHAT_COMPLETIONS_SETTINGS if getattr(chat, name) is not None]
    if ignored:
        warnings.warn(
            f"OpenAI's Responses API takes no {', '.join(ignored)}, so {chat.model_name} runs "
            f"without. `> model: openai-chat/{chat.model_name}` uses Chat Completions, which does.",
            stacklevel=2,
        )
    return chat.model_copy(update={"use_responses_api": True, **dict.fromkeys(ignored)})
