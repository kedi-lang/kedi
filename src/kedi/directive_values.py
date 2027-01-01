"""Shared value contracts for DSL parsing, runtime evaluation, and editor options."""

from __future__ import annotations

import keyword
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias, get_args


@dataclass(frozen=True)
class ValueRule:
    description: str
    options: tuple[str, ...] = ()
    kind: str = "option"
    minimum: float | None = None
    aliases: tuple[str, ...] = ()
    exclusive_minimum: bool = False

    @property
    def completion_values(self) -> tuple[str, ...]:
        return ("true", "false", *self.options) if self.kind == "bool_or_option" else self.options

    def parse(self, raw: str) -> Any:
        if self.kind == "activation":
            if raw not in self.options:
                raise ValueError(
                    f"expected {' or '.join(self.options)} or a Python boolean expression"
                )
            return raw == "enabled"
        if self.kind == "bool":
            if raw not in {"true", "false"}:
                raise ValueError("must be 'true' or 'false' or a Python boolean expression")
            return raw == "true"
        if self.kind == "callable":
            raise ValueError("expected an inline Python callable reference")
        if self.kind == "collection":
            raise ValueError("lists and mappings require an inline Python expression")
        if self.kind == "python":
            raise ValueError("expected an inline Python expression")
        if self.kind == "size":
            value = parse_size(raw)
            self.validate(value)
            return value
        # String-like rules keep the literal: routing them through
        # parse_scalar would coerce (or reject) values that are plain text.
        if self.kind in {"option", "string", "path"}:
            value = raw
        else:
            value = parse_scalar(raw)
        self.validate(value)
        return value

    def validate(self, value: Any) -> None:
        if self.kind in {"activation", "bool"}:
            if type(value) is not bool:
                raise ValueError("expected a boolean; Python expressions must return True or False")
        elif self.kind == "callable":
            if not callable(value):
                raise ValueError("expected a callable")
        elif self.kind == "python":
            if value is None:
                raise ValueError("expected a Python object, not a reset value")
        elif self.kind == "collection":
            if not isinstance(value, (Mapping, Sequence)) or isinstance(value, (str, bytes)):
                raise ValueError("expected a list or mapping")
        elif self.kind in {"int", "number"}:
            expected = (int,) if self.kind == "int" else (int, float)
            if isinstance(value, bool) or not isinstance(value, expected):
                raise ValueError(f"expected {'an integer' if self.kind == 'int' else 'a number'}")
            if self.minimum is not None:
                valid = value > self.minimum if self.exclusive_minimum else value >= self.minimum
                if not valid:
                    operator = ">" if self.exclusive_minimum else ">="
                    raise ValueError(f"expected a value {operator} {self.minimum:g}")
        elif self.kind == "size":
            if type(value) is not int or value < 1:
                raise ValueError(
                    "expected a size such as 5MB, 512KB or a number of bytes; "
                    "Python expressions must return a positive number of bytes"
                )
        elif self.kind == "string":
            if not isinstance(value, str):
                raise ValueError("expected a string")
        elif self.kind == "path":
            if not isinstance(value, (str, Path)):
                raise ValueError("expected a path string or Path")
        elif self.kind == "tool_choice":
            # Provider-specific structured selections are checked by the adapter.
            if value is None or isinstance(value, bool):
                raise ValueError("expected none, auto, required, or a structured tool selection")
            if isinstance(value, str) and value not in self.options:
                raise ValueError(f"expected one of: {', '.join(self.options)}")
        elif self.kind == "bool_or_option":
            if type(value) is not bool and value not in self.options:
                raise ValueError(f"expected true, false, or one of: {', '.join(self.options)}")
        elif value not in self.options and value not in self.aliases:
            raise ValueError(f"expected one of: {', '.join(self.options)}")


_SIZE_UNITS = {"": 1, "b": 1, "kb": 1024, "mb": 1024 * 1024}


def parse_size(raw: str) -> int:
    """Decode a byte size: ``5MB``, ``512 KB``, ``20_000`` (KB and MB are binary, as in labels)."""
    match = re.fullmatch(r"([0-9]+(?:_[0-9]+)*)\s*([A-Za-z]*)", raw.strip())
    unit = "" if match is None else match.group(2).lower()
    if match is None or unit not in _SIZE_UNITS:
        raise ValueError("expected a size such as 5MB, 512KB or a number of bytes")
    return int(match.group(1)) * _SIZE_UNITS[unit]


def parse_scalar(raw: str) -> Any:
    """Decode only explicit DSL scalars; never infer Python containers or null."""
    value = raw.strip()
    if value == "true":
        return True
    if value == "false":
        return False
    if value.startswith(("'", '"', "[", "{")):
        raise ValueError("quoted values, lists, and mappings require an inline Python expression")
    if re.fullmatch(r"[+-]?[0-9]+(?:_[0-9]+)*", value):
        return int(value)
    if re.fullmatch(
        r"[+-]?(?:[0-9]+(?:_[0-9]+)*(?:\.(?:[0-9]+(?:_[0-9]+)*)?)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?",
        value,
    ):
        return float(value)
    return value


WORKFLOW_MODES = ("delegate", "dynamic", "blocking")
WORKFLOW_CONTROL_TOOLS = (
    "continue_subagent",
    "wait_subagent",
    "cancel_subagent",
    "subagent_status",
    "send_subagent_input",
)
WORKFLOW_BACKGROUND_TOOLS = ("cancel_subagent", "subagent_status")

BOOLEAN = ValueRule("Boolean switch", ("true", "false"), "bool")
ACTIVATION = ValueRule("Enable or disable this feature", ("enabled", "disabled"), "activation")
CALLABLE = ValueRule("Application callback", kind="callable")
COLLECTION = ValueRule("Python list or mapping", kind="collection")
PYTHON_OBJECT = ValueRule("Application-provided Python object", kind="python")
POSITIVE_INT = ValueRule("Positive integer", kind="int", minimum=1)
INTEGER = ValueRule("Integer value", kind="int")
NONNEGATIVE_INT = ValueRule("Nonnegative integer", kind="int", minimum=0)
NUMBER = ValueRule("Numeric value", kind="number")
STRING = ValueRule("Text value", kind="string")
PATH = ValueRule("Filesystem path", kind="path")

DIRECTIVE_RULES = {
    **{name: ACTIVATION for name in ("history", "skills", "codemode", "hooks")},
    "defer": BOOLEAN,
    "effort": ValueRule(
        "Model reasoning effort", ("minimal", "low", "medium", "high", "xhigh", "max")
    ),
    "approval": ValueRule("Built-in tool approval policy", ("allow", "deny")),
    "workflow": ValueRule("Subagent orchestration mode", WORKFLOW_MODES),
    # Sub-directives of a `> workflow:` block.
    "mode": ValueRule("Subagent orchestration mode", WORKFLOW_MODES),
    "tools": ValueRule(
        "Subagent control tool, or `all` for every one", (*WORKFLOW_CONTROL_TOOLS, "all")
    ),
}

# `> approval:` keeps its static policies and `edit`, which only a handler's decision is. Any
# other name is a judge's (#389).
APPROVAL_WORDS = (*DIRECTIVE_RULES["approval"].options, "edit")


def names_judge(approval: str | None) -> bool:
    """Whether a plain ``> approval:`` value names a judge rather than an approval word."""

    return (
        approval is not None
        and approval not in APPROVAL_WORDS
        and approval.isidentifier()
        and not keyword.iskeyword(approval)
    )


FIELD_RULES: dict[str, dict[str, ValueRule]] = {
    "hooks": {"enabled": BOOLEAN},
    "history": {
        "enabled": BOOLEAN,
        "compaction_mode": ValueRule("History compaction mode", ("native", "disabled")),
        "compaction_threshold": POSITIVE_INT,
        "processor": CALLABLE,
        "processor_condition": CALLABLE,
    },
    "skills": {
        "enabled": BOOLEAN,
        "include_registry": BOOLEAN,
        "include_all": BOOLEAN,
        "max_skills": POSITIVE_INT,
        "cwd": PATH,
        "exclude_paths": COLLECTION,
    },
    "codemode": {
        "enabled": BOOLEAN,
        "submit_outputs": ACTIVATION,
        "snapshots": ACTIVATION,
        **{
            name: POSITIVE_INT
            for name in (
                "default_search_limit",
                "max_search_limit",
                "max_hydrated_tools",
                "max_discovery_result_bytes",
                "max_code_chars",
                "max_nested_calls",
                "max_concurrent_calls",
                "max_tool_result_bytes",
                "max_total_tool_result_bytes",
                "max_print_bytes",
                "max_memory_bytes",
            )
        },
        "request_timeout": ValueRule(
            "Positive timeout in seconds", kind="number", minimum=0, exclusive_minimum=True
        ),
        "max_feed_seconds": ValueRule(
            "Sandbox execution time per cell in seconds",
            kind="number",
            minimum=0,
            exclusive_minimum=True,
        ),
    },
    "artifacts": {
        "enabled": BOOLEAN,
        "query_artifacts": ACTIVATION,
        "store": ValueRule("Artifact storage backend", ("memory", "file")),
        "path": PATH,
        "exclude_tools": COLLECTION,
        **{name: NONNEGATIVE_INT for name in ("preview_chars", "read_max_chars")},
        "max_artifacts": POSITIVE_INT,
    },
    "mcp": {
        "transport": ValueRule("MCP transport", ("stdio", "sse", "http", "streamable-http")),
        "command": STRING,
        "url": STRING,
        "args": COLLECTION,
        "env": COLLECTION,
        "headers": COLLECTION,
    },
    "auth": {"scheme": ValueRule("A2A authentication scheme", ("basic", "bearer", "api_key"))},
    "tool": {"risk": ValueRule("Tool side-effect risk", ("read_only", "mutating", "sensitive"))},
    "budget": {
        "request_limit": NONNEGATIVE_INT,
        "tool_attempt_limit": NONNEGATIVE_INT,
        "input_token_limit": NONNEGATIVE_INT,
    },
    "settings": {
        "tool_reason": ACTIVATION,
        "early_fields": ACTIVATION,
        "realtime": ACTIVATION,
        "request_retries": ValueRule(
            "Additional attempts for transient model request errors", kind="int", minimum=0
        ),
        "media_limit": ValueRule("Largest media value sent to the model", kind="size"),
        "voice": ValueRule("Voice name for speech output", kind="string"),
        "context_limit": ValueRule(
            "Model context window in tokens for Kedi's request ceiling", kind="int", minimum=32_768
        ),
        "callbacks": PYTHON_OBJECT,
        "rate_limiter": PYTHON_OBJECT,
        "seed": INTEGER,
        "max_turns": INTEGER,
        **{
            name: STRING
            for name in (
                "api_key",
                "base_url",
                "organization",
                "fallback_model",
                "model_provider",
                "reasoning_effort",
                "personality",
                "summary",
                "permission_mode",
            )
        },
        "cwd": PATH,
        **{
            name: BOOLEAN
            for name in (
                "parallel_tool_calls",
                "response_cache",
                "store",
                "streaming",
                "stream_usage",
            )
        },
        "max_tokens": INTEGER,
        "response_cache_ttl": POSITIVE_INT,
        "max_retries": NONNEGATIVE_INT,
        **{
            name: NUMBER
            for name in (
                "temperature",
                "top_p",
                "presence_penalty",
                "frequency_penalty",
                "decision_boolean_threshold",
                "decision_tool_call_threshold",
            )
        },
        **{
            name: COLLECTION
            for name in (
                "stop_sequences",
                "extra_headers",
                "extra_body",
                "logit_bias",
                "model_kwargs",
                "metadata",
                "tags",
                "env",
                "config",
                "allowed_tools",
                "disallowed_tools",
                "setting_sources",
                "tools",
            )
        },
    },
}

# These domains belong to the selected SDK. Do not apply them to other adapters.
ADAPTER_RULES = {
    "pydantic": {
        "tool_choice": ValueRule(
            "Tool selection policy", ("none", "auto", "required"), "tool_choice"
        ),
        "thinking": ValueRule(
            "Thinking budget", ("minimal", "low", "medium", "high", "xhigh"), "bool_or_option"
        ),
        "service_tier": ValueRule("Provider service tier", ("auto", "default", "flex", "priority")),
    },
    "langchain": {
        "disable_streaming": ValueRule(
            "Disable streaming globally or during tool calls", ("tool_calling",), "bool_or_option"
        ),
    },
    "codex": {
        "sandbox": ValueRule(
            "Filesystem sandbox policy",
            (
                "read-only",
                "workspace-write",
                "danger-full-access",
            ),
            aliases=(
                "readOnly",
                "read_only",
                "workspaceWrite",
                "workspace_write",
                "dangerFullAccess",
                "danger_full_access",
            ),
        ),
    },
}


def field_rule(scope: str, name: str, *, adapter: str | None = None) -> ValueRule | None:
    if scope == "settings" and adapter in ADAPTER_RULES:
        rule = ADAPTER_RULES[adapter].get(name)
        if rule is not None:
            return rule
    return FIELD_RULES.get(scope, {}).get(name)


def parse_field(scope: str, name: str, raw: str, *, adapter: str | None = None) -> Any:
    rule = field_rule(scope, name, adapter=adapter)
    try:
        return rule.parse(raw) if rule else parse_scalar(raw)
    except ValueError as exc:
        raise ValueError(f"{scope}.{name}: {exc}") from None


def validate_field(scope: str, name: str, value: Any, *, adapter: str | None = None) -> Any:
    rule = field_rule(scope, name, adapter=adapter)
    if rule is not None:
        try:
            rule.validate(value)
        except ValueError as exc:
            raise ValueError(f"{scope}.{name}: {exc}") from None
    elif value is None:
        raise ValueError(
            f"{scope}.{name}: None is not a reset value; omit the field to use its default or inherited value"
        )
    return value


# Name lists the parser validates against, owned here so that the parser needs no agent layer.

# The `> settings:` keys Kedi and each built-in adapter accept.
KEDI_RUNTIME_SETTING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "tool_reason",
        "media_limit",
        "context_limit",
        "request_retries",
        "voice",
        "early_fields",
        "realtime",
    }
)

PYDANTIC_MODEL_SETTING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "decision_boolean_threshold",
        "decision_tool_call_threshold",
        "max_tokens",
        "temperature",
        "top_p",
        "timeout",
        "parallel_tool_calls",
        "tool_choice",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "stop_sequences",
        "extra_headers",
        "thinking",
        "service_tier",
        "store",
        "extra_body",
        "response_cache",
        "response_cache_ttl",
    }
)


LANGCHAIN_MODEL_SETTING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "decision_boolean_threshold",
        "decision_tool_call_threshold",
        "api_key",
        "base_url",
        "callbacks",
        "configurable_fields",
        "configurable_prefix",
        "disable_streaming",
        "extra_body",
        "extra_headers",
        "response_cache",
        "response_cache_ttl",
        "frequency_penalty",
        "logit_bias",
        "max_retries",
        "max_tokens",
        "metadata",
        "model_kwargs",
        "organization",
        "parallel_tool_calls",
        "presence_penalty",
        "rate_limiter",
        "reasoning",
        "reasoning_effort",
        "seed",
        "stop",
        "stop_sequences",
        "store",
        "stream_usage",
        "streaming",
        "tags",
        "temperature",
        "timeout",
        "tool_choice",
        "top_p",
    }
)

CLAUDE_AGENT_SETTING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "allowed_tools",
        "cwd",
        "disallowed_tools",
        "env",
        "fallback_model",
        "max_budget_usd",
        "max_turns",
        "permission_mode",
        "setting_sources",
        "tools",
    }
)

CODEX_AGENT_SETTING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "approval_policy",
        "config",
        "cwd",
        "model_provider",
        "personality",
        "sandbox",
        "service_tier",
        "summary",
        "timeout",
    }
)

ACP_AGENT_SETTING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "cwd",
        "env",
        "timeout",
    }
)

MODEL_SETTING_KEYS: Final[frozenset[str]] = (
    KEDI_RUNTIME_SETTING_KEYS
    | PYDANTIC_MODEL_SETTING_KEYS
    | LANGCHAIN_MODEL_SETTING_KEYS
    | CLAUDE_AGENT_SETTING_KEYS
    | CODEX_AGENT_SETTING_KEYS
    | ACP_AGENT_SETTING_KEYS
)


def is_valid_model_setting_key(name: str) -> bool:
    return name in MODEL_SETTING_KEYS


# The `> codemode:` setting fields.
CODEMODE_LIMIT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "default_search_limit",
        "max_search_limit",
        "max_hydrated_tools",
        "max_discovery_result_bytes",
        "max_code_chars",
        "max_nested_calls",
        "max_concurrent_calls",
        "max_tool_result_bytes",
        "max_total_tool_result_bytes",
        "max_print_bytes",
        "max_memory_bytes",
        "max_feed_seconds",
        "request_timeout",
    }
)
CODEMODE_SETTING_FIELDS: Final[frozenset[str]] = CODEMODE_LIMIT_FIELDS | {
    "enabled",
    "preload_tools",
    "snapshots",
    "submit_outputs",
}


# The events a `> hooks:` block can name.
HookEventName: TypeAlias = Literal[
    "user_prompt_submit",
    "pre_tool_use",
    "post_tool_use",
    "post_tool_use_failure",
    "post_tool_result_failure",
]

HOOK_EVENT_NAMES: tuple[HookEventName, ...] = (
    "user_prompt_submit",
    "pre_tool_use",
    "post_tool_use",
    "post_tool_use_failure",
    "post_tool_result_failure",
)


# What an adapter can declare it supports, and a `> requires:` block can ask for.
AdapterCapability = Literal[
    "capabilities",
    "deferred_tools",
    "structured_output",
    "tool_registration",
    "mcp",
    "profile_override",
    "model_override",
    "model_fallback",
    "effort",
    "settings",
    "codemode",
    "codemode_submit_outputs",
    "native_approvals",
    "native_approval_handler",
    "subagents",
    "background_subagents",
    "live_subagent_input",
    "subagent_interrupt",
    "artifacts",
    "native_artifacts",
    "stateful_history",
    "history_replay",
    "history_processing",
    "native_compaction",
    "stream_events",
    "text_deltas",
    "audio_deltas",
    "partial_outputs",
    "sessions",
    "request_budget",
    "tool_attempt_budget",
    "input_token_budget",
    "token_usage",
    "media_input",
    "image_output",
    "audio_output",
    "native_structured_output",
    "native_tool_calling",
    "hooks",
]

# The fields of `> budget:`, each with what an adapter must do to keep it.
BUDGET_REQUIREMENTS: Mapping[str, AdapterCapability] = {
    "request_limit": "request_budget",
    "tool_attempt_limit": "tool_attempt_budget",
    "input_token_limit": "input_token_budget",
}


def adapter_capability_names() -> frozenset[str]:
    """Return the public requirement vocabulary from the canonical capability type."""

    return frozenset(get_args(AdapterCapability))


# The directives a `> capability:` block may hold.
CAPABILITY_DIRECTIVES = frozenset(
    {"instructions", "use", "mcp", "subagent", "approval", "hooks", "requires", "defer"}
)
