"""Tests for provider model id normalization."""

from kedi.model_normalization import (
    normalize_for_langchain,
    normalize_for_pydantic_ai,
)


def test_slash_to_colon_for_pydantic() -> None:
    assert normalize_for_pydantic_ai("acme/foo/bar-baz") == "acme:foo/bar-baz"
    assert normalize_for_pydantic_ai("groq/qwen/qwen3-32b") == "groq:qwen/qwen3-32b"
    assert normalize_for_pydantic_ai("openai/gpt-4o") == "openai-chat:gpt-4o"


def test_colon_form_unchanged_for_pydantic() -> None:
    assert normalize_for_pydantic_ai("acme:foo/bar-baz") == "acme:foo/bar-baz"
    assert normalize_for_pydantic_ai("groq:qwen/qwen3-32b") == "groq:qwen/qwen3-32b"
    assert normalize_for_pydantic_ai("openai-chat:gpt-4o") == "openai-chat:gpt-4o"
    assert normalize_for_pydantic_ai("openai-responses:gpt-4o") == ("openai-responses:gpt-4o")


def test_urls_untouched() -> None:
    u = "https://example.com/v1"
    assert normalize_for_pydantic_ai(u) == u


def test_no_slash_no_change_for_pydantic() -> None:
    assert normalize_for_pydantic_ai("gpt-4o") == "gpt-4o"
    assert normalize_for_pydantic_ai("openai:gpt-4o") == "openai-chat:gpt-4o"


def test_openai_provider_prefixes_map_to_openai_for_langchain() -> None:
    # 5.11: split on the first ":" or "/" and map openai-responses/openai-chat
    # to the canonical "openai" provider.
    assert normalize_for_langchain("openai-responses:gpt-5") == "openai:gpt-5"
    assert normalize_for_langchain("openai-responses/gpt-5") == "openai:gpt-5"
    assert normalize_for_langchain("openai-chat/gpt-5") == "openai:gpt-5"
    assert normalize_for_langchain("openai-chat:gpt-5") == "openai:gpt-5"
    assert normalize_for_langchain("openai/gpt-5") == "openai:gpt-5"
    assert normalize_for_langchain("anthropic/claude-x") == "anthropic:claude-x"
    assert normalize_for_langchain("anthropic:claude-x") == "anthropic:claude-x"
    assert normalize_for_langchain("gpt-5") == "gpt-5"


def test_slash_to_colon_for_langchain() -> None:
    assert normalize_for_langchain("openrouter/google/gemini-3-flash-preview") == (
        "openrouter:google/gemini-3-flash-preview"
    )
    assert normalize_for_langchain("groq/qwen/qwen3-32b") == "groq:qwen/qwen3-32b"
    assert normalize_for_langchain("openai-chat:gpt-4o") == "openai:gpt-4o"
    assert normalize_for_langchain("openai:gpt-4o") == "openai:gpt-4o"
    assert normalize_for_langchain("https://example.com/v1") == "https://example.com/v1"
