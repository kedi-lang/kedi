"""Normalize model id strings between LiteLLM (DSPy) and Pydantic AI.

The same logical id is often written two ways (any vendor, not one provider):

- **LiteLLM / DSPy**: ``<provider>/<rest>`` — first slash separates the routing
  name from the rest, e.g. ``openai/gpt-6-luna``. Additional slashes in the
  model name are preserved, as in ``openrouter/openai/gpt-6-luna``.

- **Pydantic AI** (and LangChain): ``<provider>:<rest>`` — first colon separates the
  same two parts, e.g. ``openrouter:openai/gpt-6-luna``.

Kedi normalizes at each boundary so either spelling works in CLI and env.

OpenAI has two APIs, and ``openai-responses`` and ``openai-chat`` name one of them as the
provider. A plain ``openai`` id leaves the choice to ``kedi.agent_adapter.models.openai_api``.

Strings without a first ``provider/rest`` or ``provider:rest`` split are left unchanged. URLs
containing ``://`` are never modified.
"""

from __future__ import annotations

import re

_OPENAI_APIS = frozenset({"openai-chat", "openai-responses"})


def _split(model: str) -> tuple[str, str] | None:
    """The provider and the rest, split at the first ``/`` or ``:``."""
    match = None if "://" in model else re.match(r"([^/:]*)[/:](.*)", model, re.DOTALL)
    return None if match is None else (match[1], match[2])


def provider_of(model: str) -> str | None:
    """The provider an id names: ``openai`` whichever of its APIs the id picks."""
    parts = _split(model)
    if parts is None:
        return None
    return "openai" if parts[0] in _OPENAI_APIS else parts[0]


def normalize_for_litellm(model: str) -> str:
    """Use the first slash between provider and rest (LiteLLM-style)."""
    parts = _split(model)
    # LiteLLM knows one "openai" provider and picks the API itself.
    return model if parts is None else f"{provider_of(model)}/{parts[1]}"


def normalize_for_pydantic_ai(model: str) -> str:
    """Use the first colon between provider and rest (Pydantic-style)."""
    parts = _split(model)
    return model if parts is None else f"{parts[0]}:{parts[1]}"


def normalize_for_langchain(model: str) -> str:
    """Use LangChain's provider-prefixed chat model id form, which is Pydantic AI's."""
    return normalize_for_pydantic_ai(model)
