from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from kedi.directive_values import (
    ACP_AGENT_SETTING_KEYS as ACP_AGENT_SETTING_KEYS,
)
from kedi.directive_values import ADAPTER_RULES, parse_scalar, validate_field
from kedi.directive_values import (
    CLAUDE_AGENT_SETTING_KEYS as CLAUDE_AGENT_SETTING_KEYS,
)
from kedi.directive_values import (
    CODEX_AGENT_SETTING_KEYS as CODEX_AGENT_SETTING_KEYS,
)
from kedi.directive_values import (
    KEDI_RUNTIME_SETTING_KEYS as KEDI_RUNTIME_SETTING_KEYS,
)
from kedi.directive_values import (
    LANGCHAIN_MODEL_SETTING_KEYS as LANGCHAIN_MODEL_SETTING_KEYS,
)
from kedi.directive_values import (
    MODEL_SETTING_KEYS as MODEL_SETTING_KEYS,
)
from kedi.directive_values import (
    PYDANTIC_MODEL_SETTING_KEYS as PYDANTIC_MODEL_SETTING_KEYS,
)
from kedi.directive_values import (
    is_valid_model_setting_key as is_valid_model_setting_key,
)

SettingValue = Any
SettingsMap = Mapping[str, SettingValue]


def tool_reason_enabled(settings: SettingsMap, *, default: bool = False) -> bool:
    value = settings.get("tool_reason", default)
    if not isinstance(value, bool):
        raise TypeError(
            "tool_reason must be a boolean; Python expressions must return True or False"
        )
    return value


def early_fields_enabled(settings: SettingsMap) -> bool:
    """``early_fields: enabled``: a template's fields resolve as their values close (opt-in)."""

    value = settings.get("early_fields", False)
    if not isinstance(value, bool):
        raise TypeError(
            "early_fields must be enabled or disabled; Python expressions must return True or False"
        )
    return value


def realtime_setting(settings: SettingsMap) -> bool | None:
    """``realtime: enabled``: a session with the profile is a realtime session, whatever its
    model's name; ``disabled`` makes it a text session. Unset, Kedi decides from the model."""

    value = settings.get("realtime")
    if value is not None and not isinstance(value, bool):
        raise TypeError(
            "realtime must be enabled or disabled; Python expressions must return True or False"
        )
    return value


def media_limit_bytes(settings: SettingsMap, *, default: int | None = None) -> int | None:
    """The largest media value, in bytes, a request may attach; ``None`` keeps the 20 MB cap."""
    value = settings.get("media_limit", default)
    if value is not None:
        validate_field("settings", "media_limit", value)
    return value


def context_limit_tokens(settings: SettingsMap) -> int | None:
    """The context window `context_limit` sets for Kedi's request ceiling; ``None`` leaves the
    model's known window, or 200,000."""
    value = settings.get("context_limit")
    if value is not None:
        validate_field("settings", "context_limit", value)
    return value


def speech_voice(settings: SettingsMap) -> str | None:
    """The voice a speech request asks for: ``[speech: Audio] << ...``; ``None`` keeps the model's."""
    value = settings.get("voice")
    if value is not None:
        validate_field("settings", "voice", value)
    return value


def parse_plain_setting_value(raw: str) -> SettingValue:
    return parse_scalar(raw)


def pydantic_model_settings(settings: SettingsMap, model: object = None) -> dict[str, SettingValue]:
    """The settings a Pydantic AI model takes, with those its class declares in ``kedi_settings``."""
    result = _model_settings(
        settings, PYDANTIC_MODEL_SETTING_KEYS | declared_model_settings(model), "pydantic"
    )
    if "store" in result:
        result["openai_store"] = result.pop("store")  # Pydantic AI's name for it
    return result


def langchain_model_settings(
    settings: SettingsMap, model: object = None
) -> dict[str, SettingValue]:
    """The settings a LangChain model takes, with those its class declares in ``kedi_settings``."""
    return _model_settings(
        settings, LANGCHAIN_MODEL_SETTING_KEYS | declared_model_settings(model), "langchain"
    )


def declared_model_settings(model: object) -> frozenset[str]:
    """The setting names a published model class takes beyond its framework's own."""
    return frozenset(getattr(model, "kedi_settings", ()) or ())


def claude_agent_settings(settings: SettingsMap) -> dict[str, SettingValue]:
    return _model_settings(settings, CLAUDE_AGENT_SETTING_KEYS, "claude")


def codex_agent_settings(settings: SettingsMap) -> dict[str, SettingValue]:
    return _model_settings(settings, CODEX_AGENT_SETTING_KEYS, "codex")


def acp_agent_settings(settings: SettingsMap) -> dict[str, SettingValue]:
    return _model_settings(settings, ACP_AGENT_SETTING_KEYS, "acp")


def _model_settings(
    settings: SettingsMap, keys: frozenset[str], adapter: str
) -> dict[str, SettingValue]:
    # DSL-owned types are checked during evaluation, not imposed on native SDK
    # objects. Resolve SDK option domains here against the final active adapter.
    rules = ADAPTER_RULES.get(adapter, {})
    return {
        key: (
            validate_field("settings", key, value, adapter=adapter)
            if key in rules and value is not None
            else value
        )
        for key, value in settings.items()
        if key in keys
    }
