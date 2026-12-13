"""Normalize provider/model identifiers for Kedi runtime adapters."""

from __future__ import annotations


def normalize_for_pydantic_ai(model: str) -> str:
    """Use the first colon between provider and rest (Pydantic-style)."""
    if not model or "://" in model:
        return model
    if model.startswith("openai-chat:") or model.startswith("openai-responses:"):
        return model
    if model.startswith("openai:"):
        return "openai-chat:" + model[len("openai:") :]
    si = model.find("/")
    ci = model.find(":")
    if si == -1:
        return model
    if ci != -1 and (si == -1 or ci < si):
        return model
    provider = model[:si]
    rest = model[si + 1 :]
    if provider == "openai":
        provider = "openai-chat"
    return provider + ":" + rest


def normalize_for_langchain(model: str) -> str:
    """Use LangChain's provider-prefixed chat model id form."""
    if not model or "://" in model:
        return model
    slash = model.find("/")
    colon = model.find(":")
    if slash == -1 and colon == -1:
        return model
    if slash == -1:
        sep = colon
    elif colon == -1:
        sep = slash
    else:
        sep = min(slash, colon)
    provider = model[:sep]
    if provider in {"openai-responses", "openai-chat"}:
        provider = "openai"
    return provider + ":" + model[sep + 1 :]
