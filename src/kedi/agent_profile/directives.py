from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

from kedi.packages.adapters import PackageAdapter

from ..agent_adapter.approvals.policy import ApprovalHandler, ApprovalPolicy
from ..agent_adapter.registry import SelectionDirective, selection_error, validate_adapter_selection
from ..agent_adapter.requirements import normalize_adapter_requirements
from ..artifacts import ArtifactPolicy, normalize_artifact_policy
from ..directive_values import parse_field, validate_field
from ..effort import EffortValue, validate_effort
from ..errors import KediExecutionError
from ..run_budget import RunBudget
from .codemode import normalize_codemode_settings
from .compaction import normalize_compaction_settings
from .connection import A2AAuthConfig, A2AAuthScheme, A2AConnection
from .definitions import (
    ProfileAdapterMember,
    ProfileAgentMember,
    ProfileApprovalMember,
    ProfileArtifactsMember,
    ProfileBudgetMember,
    ProfileCodeModeMember,
    ProfileEffortMember,
    ProfileFallbackMember,
    ProfileGuardsMember,
    ProfileHistoryMember,
    ProfileHooksMember,
    ProfileMaxAgentsMember,
    ProfileMcpMember,
    ProfileModelMember,
    ProfileOutputMember,
    ProfileRequiresMember,
    ProfileRetriesMember,
    ProfileSettingsMember,
    ProfileSkillsMember,
    ProfileSubagentMember,
    ProfileSystemMember,
    ProfileToolMember,
    ProfileWorkflowMember,
)
from .guards import GUARD_BOUNDARIES, GuardSettings
from .hooks import HookSettings, normalize_hook_settings
from .mcp import McpServerSpec, mcp_spec_from_mapping
from .profile import AgentCommand, AgentProfile

if TYPE_CHECKING:
    from kedi.core import KediRuntime
    from kedi.judges import Judge
    from kedi.lang.ast import (
        AdapterDirectiveStmt,
        AgentDirectiveStmt,
        ApprovalDirectiveStmt,
        ArtifactsDirectiveStmt,
        ArtifactsField,
        BudgetDirectiveStmt,
        CodeModeDirectiveStmt,
        EffortDirectiveStmt,
        FallbackDirectiveStmt,
        GuardField,
        GuardsDirectiveStmt,
        HistoryDirectiveStmt,
        HooksDirectiveStmt,
        McpDirectiveStmt,
        McpField,
        ModelDirectiveStmt,
        ProfileModelEntry,
        RequiresDirectiveStmt,
        RetriesDirectiveStmt,
        SettingsDirectiveStmt,
        SettingsField,
        SkillsDirectiveStmt,
        SystemDirectiveStmt,
        TemplateLine,
    )


def _evaluate_directive_expression(
    rt: KediRuntime,
    code: str,
    env: dict[str, Any],
    *,
    label: str = "directive value",
    span: Any = None,
    recorded: bool = True,
) -> Any:
    """A directive's value in backticks. A durable run records it (#119), unless ``recorded`` is
    false: a connection's value is made again on every attempt."""
    from kedi import _durability

    from ..lang.compiler.environment import build_type_env

    def evaluate() -> Any:
        return rt.executor.evaluate_type_expression(rt, code, build_type_env(rt, env))

    if not recorded:
        return evaluate()
    return _durability._directive_value(rt, code, env, evaluate, label=label, span=span)


_HANDLER_FIELDS = frozenset({("history", "processor"), ("history", "processor_condition")})
"""Settings-like fields whose value is a function the run calls: made again on every attempt."""


def eval_model_value(
    rt: KediRuntime,
    *,
    directive_name: str = "model",
    plain_value: str | None,
    backtick_code: str | None,
    env: dict[str, Any],
) -> str:
    if backtick_code is not None:
        value = _evaluate_directive_expression(
            rt, backtick_code, env, label=f"{directive_name} value"
        )
        if not isinstance(value, str):
            raise TypeError(
                f"{directive_name} directive must evaluate to str, got {type(value).__name__}"
            )
        return value
    if plain_value is not None:
        return plain_value.strip()
    raise ValueError(f"{directive_name} directive has no value")


def eval_agent_command_value(
    rt: KediRuntime,
    *,
    directive_name: str,
    plain_value: str | None,
    backtick_code: str | None,
    env: dict[str, Any],
) -> AgentCommand:
    if backtick_code is not None:
        value = _evaluate_directive_expression(rt, backtick_code, env)
        if isinstance(value, str):
            return value
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            parts = tuple(value)
            if all(isinstance(part, str) for part in parts):
                return parts
        raise TypeError(
            f"{directive_name} directive must evaluate to str or sequence[str], "
            f"got {type(value).__name__}"
        )
    if plain_value is not None:
        return plain_value.strip()
    raise ValueError(f"{directive_name} directive has no value")


def eval_system_value(
    rt: KediRuntime,
    *,
    plain_value: str | None,
    backtick_code: str | None,
    template_lines: tuple[TemplateLine, ...] | list[TemplateLine] = (),
    env: dict[str, Any],
) -> str:
    if template_lines:
        from kedi.lang.compiler.evaluation import (
            merge_template_block_lines,
            render_expression,
        )

        merged = merge_template_block_lines(list(template_lines))
        return render_expression(rt, merged.segments, env, context="system").strip()
    return eval_model_value(
        rt,
        directive_name="system",
        plain_value=plain_value,
        backtick_code=backtick_code,
        env=env,
    )


def eval_model_directive(
    rt: KediRuntime,
    stmt: ModelDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    model = eval_model_value(
        rt,
        directive_name="model",
        plain_value=stmt.plain_value,
        backtick_code=stmt.backtick_code,
        env=env,
    )
    return model_profile(rt, model)


def model_profile(rt: KediRuntime, model: str) -> AgentProfile:
    """``> model:``: the model, with the package model its prefix selects in this module."""

    return AgentProfile(model=model, package_model=rt.package_adapters.model(model))


def _eval_fallback_values(
    rt: KediRuntime, values: Sequence[ProfileModelEntry], env: dict[str, Any]
) -> AgentProfile:
    models: list[str] = []
    for entry in values:
        value = (
            _evaluate_directive_expression(
                rt, entry.backtick_code, env, label="fallback value", span=entry.loc
            )
            if entry.backtick_code is not None
            else entry.plain_value
        )
        if isinstance(value, str):
            models.append(value)
        elif isinstance(value, (list, tuple)):
            models.extend(value)
        else:
            raise TypeError(
                "fallback directive must evaluate to a model ID or sequence of model IDs"
            )
    for model in models:
        package_model = rt.package_adapters.model(model) if isinstance(model, str) else None
        if package_model is not None:
            raise KediExecutionError(
                f"> fallback: {model!r} is a model of package {package_model.package!r}; "
                "package models cannot be fallbacks"
            )
    return AgentProfile(fallback_models=tuple(models))


def eval_fallback_directive(
    rt: KediRuntime, stmt: FallbackDirectiveStmt, env: dict[str, Any]
) -> AgentProfile:
    return _eval_fallback_values(rt, stmt.values, env)


def eval_agent_directive(
    rt: KediRuntime,
    stmt: AgentDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    return _eval_adapter_selection(
        rt,
        directive_name="agent",
        plain_value=stmt.plain_value,
        backtick_code=stmt.backtick_code,
        command_plain_value=stmt.command_plain_value,
        command_backtick_code=stmt.command_backtick_code,
        connection_fields=stmt.connection_fields,
        env=env,
    )


def eval_adapter_directive(
    rt: KediRuntime,
    stmt: AdapterDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    return _eval_adapter_selection(
        rt,
        directive_name="adapter",
        plain_value=stmt.plain_value,
        backtick_code=stmt.backtick_code,
        env=env,
    )


def _eval_adapter_selection(
    rt: KediRuntime,
    *,
    directive_name: SelectionDirective,
    plain_value: str | None,
    backtick_code: str | None,
    env: dict[str, Any],
    command_plain_value: str | None = None,
    command_backtick_code: str | None = None,
    connection_fields: Sequence[Any] = (),
) -> AgentProfile:
    shortname = eval_model_value(
        rt,
        directive_name=directive_name,
        plain_value=plain_value,
        backtick_code=backtick_code,
        env=env,
    )
    package_adapter = rt.package_adapters.get(shortname)
    if package_adapter is not None:
        return _package_adapter_profile(
            package_adapter,
            directive_name=directive_name,
            has_connection=bool(connection_fields)
            or command_plain_value is not None
            or command_backtick_code is not None,
        )
    imported = rt.package_adapters.names("agent-framework")
    if directive_name == "agent":
        imported = (*rt.package_adapters.names("agent-harness"), *imported)
    kind = validate_adapter_selection(shortname, directive_name, imported=imported)
    command: AgentCommand | None = None
    a2a_connection: A2AConnection | None = None
    if connection_fields:
        if command_plain_value is not None or command_backtick_code is not None:
            raise KediExecutionError(
                "agent connection fields cannot be combined with the legacy command form"
            )
        if shortname in ("acp", "rpc"):
            label = shortname.upper()
            values = _agent_connection_values(rt, connection_fields, env=env)
            unknown = set(values).difference({"command"})
            if unknown:
                raise KediExecutionError(
                    f"{label} agent connection has unsupported field(s): "
                    f"{', '.join(sorted(unknown))}"
                )
            if "command" not in values:
                raise KediExecutionError(f"{label} agent connection requires 'command'")
            command = _normalize_agent_command(values["command"], directive_name="agent command")
        elif shortname == "a2a":
            a2a_connection = _eval_a2a_connection(rt, connection_fields, env=env)
        else:
            raise KediExecutionError(f"Agent {shortname!r} does not accept a connection body")
    elif command_plain_value is not None or command_backtick_code is not None:
        command = eval_agent_command_value(
            rt,
            directive_name=f"{directive_name} command",
            plain_value=command_plain_value,
            backtick_code=command_backtick_code,
            env=env,
        )
    return AgentProfile(
        adapter_kind=kind,
        adapter_shortname=shortname,
        agent_command=command,
        a2a_connection=a2a_connection,
        mode="agent" if directive_name == "agent" else "direct",
    )


def _package_adapter_profile(
    adapter: PackageAdapter,
    *,
    directive_name: SelectionDirective,
    has_connection: bool,
) -> AgentProfile:
    refused = selection_error(adapter.name, adapter.adapter_kind, directive_name)
    if refused:
        raise KediExecutionError(f"{refused} (package {adapter.package!r})")
    if has_connection:
        raise KediExecutionError(
            f"> {directive_name}: {adapter.name!r} comes from package {adapter.package!r}, "
            "which says how to launch it; it takes no connection body"
        )
    return AgentProfile(
        adapter_kind=adapter.adapter_kind,
        adapter_shortname=adapter.name,
        package_adapter=adapter,
        mode="agent" if directive_name == "agent" else "direct",
    )


def _normalize_agent_command(value: Any, *, directive_name: str) -> AgentCommand:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        parts = tuple(value)
        if all(isinstance(part, str) for part in parts):
            return parts
    raise TypeError(
        f"{directive_name} must evaluate to str or sequence[str], got {type(value).__name__}"
    )


def _agent_connection_values(
    rt: KediRuntime,
    fields: Sequence[Any],
    *,
    env: dict[str, Any],
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for item in fields:
        if item.name in values:
            raise KediExecutionError(f"duplicate agent connection field {item.name!r}")
        if item.fields:
            values[item.name] = _agent_connection_values(rt, item.fields, env=env)
            continue
        if item.backtick_code is not None:
            values[item.name] = _evaluate_directive_expression(
                rt, item.backtick_code, env, recorded=False
            )
        elif item.plain_value is not None:
            values[item.name] = item.plain_value.strip()
        else:
            raise KediExecutionError(f"agent connection field {item.name!r} has no value")
    return values


def _eval_a2a_connection(
    rt: KediRuntime,
    fields: Sequence[Any],
    *,
    env: dict[str, Any],
) -> A2AConnection:
    values = _agent_connection_values(rt, fields, env=env)
    allowed = {"endpoint", "auth", "request_timeout", "task_timeout", "poll_interval"}
    unknown = set(values).difference(allowed)
    if unknown:
        raise KediExecutionError(
            f"A2A agent connection has unsupported field(s): {', '.join(sorted(unknown))}"
        )
    endpoint = values.get("endpoint")
    if not isinstance(endpoint, str):
        raise KediExecutionError("A2A agent connection requires a string 'endpoint'")
    auth_value = values.get("auth")
    if auth_value is not None and not isinstance(auth_value, dict):
        raise KediExecutionError("A2A agent 'auth' must be a nested block")
    auth = None if auth_value is None else _a2a_auth_from_values(auth_value)
    timeout_values: dict[str, float] = {}
    for name in ("request_timeout", "task_timeout", "poll_interval"):
        if name not in values:
            continue
        value = values[name]
        try:
            timeout_values[name] = float(value)
        except (TypeError, ValueError) as exc:
            raise KediExecutionError(f"A2A agent {name} must be a positive number") from exc
    return A2AConnection(endpoint=endpoint, auth=auth, **timeout_values)


def _a2a_auth_from_values(values: dict[str, Any]) -> A2AAuthConfig:
    allowed = {
        "scheme",
        "username",
        "password_env",
        "password_file",
        "token_env",
        "token_file",
        "api_key_env",
        "api_key_file",
        "credential_env",
        "credential_file",
        "provider",
        "header",
    }
    unknown = set(values).difference(allowed)
    if unknown:
        raise KediExecutionError(f"A2A auth has unsupported field(s): {', '.join(sorted(unknown))}")
    scheme = values.get("scheme")
    if not isinstance(scheme, str):
        raise KediExecutionError("A2A auth requires a string 'scheme'")
    source_names = {
        "basic": ("password_env", "password_file"),
        "bearer": ("token_env", "token_file"),
        "api_key": ("api_key_env", "api_key_file"),
    }.get(scheme)
    if source_names is None:
        raise KediExecutionError("A2A auth scheme must be basic, bearer, or api_key")
    credential_fields = {
        "password_env",
        "password_file",
        "token_env",
        "token_file",
        "api_key_env",
        "api_key_file",
        "credential_env",
        "credential_file",
        "provider",
    }
    supplied = credential_fields.intersection(values)
    if len(supplied) != 1:
        raise ValueError("A2A auth must define exactly one credential source")
    if not supplied.issubset({*source_names, "credential_env", "credential_file", "provider"}):
        raise ValueError(f"A2A credential source does not match auth scheme {scheme!r}")
    env_name = values.get(source_names[0], values.get("credential_env"))
    file_name = values.get(source_names[1], values.get("credential_file"))
    for name, value in (("credential environment", env_name), ("credential file", file_name)):
        if value is not None and not isinstance(value, str):
            raise KediExecutionError(f"A2A auth {name} must be a string")
    username = values.get("username")
    header = values.get("header")
    if username is not None and not isinstance(username, str):
        raise KediExecutionError("A2A auth username must be a string")
    if header is not None and not isinstance(header, str):
        raise KediExecutionError("A2A auth header must be a string")
    return A2AAuthConfig(
        scheme=cast(A2AAuthScheme, scheme),
        username=username,
        secret_env=env_name,
        secret_file=file_name,
        provider=values.get("provider"),
        header=header,
    )


def eval_effort_value(
    rt: KediRuntime,
    *,
    plain_value: str | None,
    backtick_code: str | None,
    env: dict[str, Any],
) -> EffortValue:
    value = eval_model_value(
        rt,
        directive_name="effort",
        plain_value=plain_value,
        backtick_code=backtick_code,
        env=env,
    )
    return validate_effort(value)


def eval_effort_directive(
    rt: KediRuntime,
    stmt: EffortDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    effort = eval_effort_value(
        rt,
        plain_value=stmt.plain_value,
        backtick_code=stmt.backtick_code,
        env=env,
    )
    return AgentProfile(effort=effort)


def eval_retries_directive(
    rt: KediRuntime,
    stmt: RetriesDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    return AgentProfile(retries=stmt.value)


def eval_approval_directive(
    rt: KediRuntime,
    stmt: ApprovalDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    return AgentProfile(approval=_approval_policy(rt, stmt.plain_value, stmt.backtick_code, env))


def _approval_policy(
    rt: KediRuntime, plain_value: str | None, backtick_code: str | None, env: dict[str, Any]
) -> ApprovalPolicy:
    """``allow``, ``deny``, a judge (named, or the value of a backtick), or a Python handler."""

    from kedi.judges import Judge

    from .guards import JudgeApproval

    if backtick_code is not None:
        handler = rt.executor.evaluate_inline(rt, backtick_code, env)
        if isinstance(handler, Judge):
            return ApprovalPolicy.dynamic(JudgeApproval(_checked_judge(handler, "approval")))
        if not callable(handler):
            raise TypeError(
                "approval directive inline Python must evaluate to a callable approval handler, "
                f"got {type(handler).__name__}"
            )
        return ApprovalPolicy.dynamic(cast(ApprovalHandler, handler))
    if plain_value == "allow":
        return ApprovalPolicy.allow()
    if plain_value == "deny":
        return ApprovalPolicy.deny()
    assert plain_value is not None
    return ApprovalPolicy.dynamic(JudgeApproval(_judge_named(rt, plain_value, env, "approval")))


def eval_hooks_directive(
    rt: KediRuntime,
    stmt: HooksDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    return _eval_hooks_settings(rt, enabled=stmt.enabled, fields=stmt.fields, env=env)


def eval_guards_directive(
    rt: KediRuntime,
    stmt: GuardsDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    """A lexical ``> guards:``: it also binds the children this scope delegates to."""

    guards = _eval_guards(rt, stmt.fields, env)
    return AgentProfile(guards=guards, _guard_enforcement=guards)


def _eval_guards(
    rt: KediRuntime,
    fields: list[GuardField] | tuple[GuardField, ...],
    env: dict[str, Any],
) -> GuardSettings:

    judges: dict[str, list[Judge]] = {boundary: [] for boundary in GUARD_BOUNDARIES}
    for field in fields:
        judges[field.event].append(_judge_named(rt, field.judge, env, f"{field.event} guard"))
    return GuardSettings(**{event: tuple(found) for event, found in judges.items()})


def _judge_named(rt: KediRuntime, name: str, env: dict[str, Any], boundary: str) -> Judge:
    """The judge ``name`` binds, fit to hold ``boundary`` (a guard's event, or approval)."""

    from kedi.judges import Judge

    try:
        judge = rt.executor.evaluate_inline(rt, name, env)
    except NameError:
        raise NameError(f"{boundary}: no judge named {name!r}") from None
    if not isinstance(judge, Judge):
        hint = (
            f"; a Python handler goes in backticks: > approval: `{name}`"
            if boundary == "approval" and callable(judge)
            else ""
        )
        raise TypeError(f"{boundary}: {name!r} is a {type(judge).__name__}, not a judge{hint}")
    return _checked_judge(judge, boundary)


def _checked_judge(judge: Judge, boundary: str) -> Judge:
    """A boundary gives its judge nothing but the subject, and acts on pass or fail."""

    giver = "a guard" if boundary.endswith("guard") else boundary
    if judge.needs_arguments:
        raise TypeError(
            f"{boundary}: judge {judge.name!r} takes arguments {giver} cannot give; give each of "
            "its parameters a default"
        )
    if not judge.decides_alone:
        raise TypeError(f"{boundary}: judge {judge.name!r} needs a > threshold: to pass or fail")
    return judge


def _eval_hooks_settings(
    rt: KediRuntime,
    *,
    enabled: bool | None,
    fields: list[SettingsField] | tuple[SettingsField, ...],
    env: dict[str, Any],
) -> AgentProfile:
    settings = HookSettings(enabled=enabled)
    for field in fields:
        if field.name == "enabled":
            value = eval_settings_field_value(rt, field, env, scope="hooks")
            settings = settings.merge(HookSettings(enabled=value))
            continue
        if field.backtick_code is None:
            raise TypeError(f"Hook event {field.name!r} requires an inline Python value")
        value = rt.executor.evaluate_inline(rt, field.backtick_code, env)
        patch = normalize_hook_settings({field.name: value})
        assert patch is not None
        settings = settings.merge(patch)
    return AgentProfile(hooks=settings)


def eval_system_directive(
    rt: KediRuntime,
    stmt: SystemDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    system = eval_system_value(
        rt,
        plain_value=stmt.plain_value,
        backtick_code=stmt.backtick_code,
        template_lines=stmt.template_lines,
        env=env,
    )
    return AgentProfile(system=system)


def eval_mcp_field_value(rt: KediRuntime, field: McpField, env: dict[str, Any]) -> Any:
    if field.backtick_code is not None:
        return validate_field(
            "mcp", field.name, rt.executor.evaluate_inline(rt, field.backtick_code, env)
        )
    if field.plain_value is not None:
        return parse_field("mcp", field.name, field.plain_value)
    return None


def eval_mcp_fields(
    rt: KediRuntime, fields: list[McpField] | tuple[McpField, ...], env: dict[str, Any]
) -> McpServerSpec:
    values = {field.name: eval_mcp_field_value(rt, field, env) for field in fields}
    return mcp_spec_from_mapping(values)


def eval_mcp_directive(
    rt: KediRuntime,
    stmt: McpDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    return AgentProfile(mcp_servers=(eval_mcp_fields(rt, stmt.fields, env),))


def eval_settings_field_value(
    rt: KediRuntime, field: SettingsField, env: dict[str, Any], *, scope: str = "settings"
) -> Any:
    if field.backtick_code is None and field.plain_value is None:
        return tuple(field.plain_values) if field.plain_values is not None else None
    # Profiles are reusable patches. Their SDK option domains belong to the
    # final adapter, which may differ from the caller evaluating this patch.
    if field.backtick_code is not None:
        code = field.backtick_code

        def evaluate() -> Any:
            return rt.executor.evaluate_inline(rt, code, env)

        if (scope, field.name) in _HANDLER_FIELDS:
            value = evaluate()
        else:
            from kedi import _durability

            value = _durability._directive_value(
                rt, code, env, evaluate, label=f"{scope} {field.name}", span=field.loc
            )
        return validate_field(scope, field.name, value)
    assert field.plain_value is not None
    return parse_field(scope, field.name, field.plain_value)


def eval_settings_fields(
    rt: KediRuntime,
    fields: list[SettingsField] | tuple[SettingsField, ...],
    env: dict[str, Any],
    *,
    scope: str = "settings",
) -> dict[str, Any]:
    return {field.name: eval_settings_field_value(rt, field, env, scope=scope) for field in fields}


def eval_settings_directive(
    rt: KediRuntime,
    stmt: SettingsDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    return AgentProfile(settings=eval_settings_fields(rt, stmt.fields, env))


def eval_artifacts_field_value(
    rt: KediRuntime,
    field: ArtifactsField,
    env: dict[str, Any],
) -> Any:
    if field.backtick_code is not None:
        value = validate_field(
            "artifacts",
            field.name,
            _evaluate_directive_expression(
                rt, field.backtick_code, env, label=f"artifacts {field.name}", span=field.loc
            ),
        )
    elif field.plain_value is not None:
        value = parse_field("artifacts", field.name, field.plain_value)
    else:
        return None
    if field.name == "query_artifacts":
        return "enabled" if value else "disabled"
    return value


def eval_artifacts_fields(
    rt: KediRuntime,
    fields: list[ArtifactsField] | tuple[ArtifactsField, ...],
    env: dict[str, Any],
) -> ArtifactPolicy:
    values = {field.name: eval_artifacts_field_value(rt, field, env) for field in fields}
    policy = normalize_artifact_policy(values)
    if policy is None:
        raise KediExecutionError("artifacts directive did not produce a policy")
    return policy


def eval_artifacts_directive(
    rt: KediRuntime,
    stmt: ArtifactsDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    return AgentProfile(artifacts=eval_artifacts_fields(rt, stmt.fields, env))


def _eval_history_fields(
    rt: KediRuntime,
    *,
    enabled: bool,
    fields: list[SettingsField] | tuple[SettingsField, ...],
    env: dict[str, Any],
) -> AgentProfile:
    from .history import HistoryProcessingSettings, bind_history_processor

    values = eval_settings_fields(rt, fields, env, scope="history")
    enabled = values.pop("enabled", enabled)
    compaction_values: dict[str, object] = {
        name.removeprefix("compaction_"): value
        for name, value in values.items()
        if name in {"compaction_mode", "compaction_threshold"}
    }
    compaction = normalize_compaction_settings(compaction_values or None)
    if not enabled and compaction is not None and compaction.mode == "native":
        raise KediExecutionError("native compaction requires history to be enabled")
    return AgentProfile(
        history=enabled,
        compaction=compaction,
        history_processing=(
            HistoryProcessingSettings(
                processor=(
                    bind_history_processor(rt, values["processor"])
                    if "processor" in values
                    else None
                ),
                condition=(
                    bind_history_processor(rt, values["processor_condition"])
                    if "processor_condition" in values
                    else None
                ),
                inherit_processor="processor" not in values,
            )
            if "processor" in values or "processor_condition" in values
            else None
        ),
    )


def eval_history_directive(
    rt: KediRuntime,
    stmt: HistoryDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    return _eval_history_fields(
        rt,
        enabled=stmt.enabled,
        fields=stmt.fields,
        env=env,
    )


def eval_skills_directive(
    rt: KediRuntime,
    stmt: SkillsDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    from .skills import normalize_skills_settings

    values = eval_settings_fields(rt, stmt.fields, env, scope="skills")
    return AgentProfile(
        skills=normalize_skills_settings(values, enabled=values.pop("enabled", stmt.enabled)),
    )


def eval_codemode_directive(
    rt: KediRuntime,
    stmt: CodeModeDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    values = eval_settings_fields(rt, stmt.fields, env, scope="codemode")
    values.setdefault("enabled", stmt.enabled)
    return AgentProfile(codemode=normalize_codemode_settings(values))


def eval_requires_directive(
    rt: KediRuntime,
    stmt: RequiresDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    del rt, env
    requirements = normalize_adapter_requirements(stmt.requirements)
    return AgentProfile(
        requirements=requirements,
        requirement_origins={
            requirement: (stmt.requirement_locs[requirement],)
            for requirement in requirements
            if requirement in stmt.requirement_locs
        },
    )


def eval_budget_directive(
    rt: KediRuntime,
    stmt: BudgetDirectiveStmt,
    env: dict[str, Any],
) -> AgentProfile:
    del rt, env
    return AgentProfile(
        run_budget=RunBudget(
            request_limit=stmt.request_limit,
            tool_attempt_limit=stmt.tool_attempt_limit,
            input_token_limit=stmt.input_token_limit,
        )
    )


def _member_to_patch(
    rt: KediRuntime,
    member: (
        ProfileModelMember
        | ProfileFallbackMember
        | ProfileAgentMember
        | ProfileAdapterMember
        | ProfileEffortMember
        | ProfileApprovalMember
        | ProfileHooksMember
        | ProfileGuardsMember
        | ProfileHistoryMember
        | ProfileSkillsMember
        | ProfileCodeModeMember
        | ProfileRequiresMember
        | ProfileBudgetMember
        | ProfileSystemMember
        | ProfileToolMember
        | ProfileMcpMember
        | ProfileSettingsMember
        | ProfileArtifactsMember
        | ProfileOutputMember
        | ProfileSubagentMember
        | ProfileMaxAgentsMember
        | ProfileRetriesMember
        | ProfileWorkflowMember
    ),
    env: dict[str, Any],
) -> AgentProfile:
    if member.kind == "agent":
        return _eval_adapter_selection(
            rt,
            directive_name="agent",
            plain_value=member.plain_value,
            backtick_code=member.backtick_code,
            command_plain_value=member.command_plain_value,
            command_backtick_code=member.command_backtick_code,
            connection_fields=member.connection_fields,
            env=env,
        )
    if member.kind == "adapter":
        return _eval_adapter_selection(
            rt,
            directive_name="adapter",
            plain_value=member.plain_value,
            backtick_code=member.backtick_code,
            env=env,
        )
    if member.kind == "model":
        model = eval_model_value(
            rt,
            directive_name="model",
            plain_value=member.plain_value,
            backtick_code=member.backtick_code,
            env=env,
        )
        return model_profile(rt, model)
    if member.kind == "fallback":
        return _eval_fallback_values(rt, member.values, env)
    if member.kind == "effort":
        effort = eval_effort_value(
            rt,
            plain_value=member.plain_value,
            backtick_code=member.backtick_code,
            env=env,
        )
        return AgentProfile(effort=effort)
    if member.kind == "approval":
        return AgentProfile(
            approval=_approval_policy(rt, member.plain_value, member.backtick_code, env)
        )
    if member.kind == "hooks":
        return _eval_hooks_settings(
            rt,
            enabled=member.enabled,
            fields=member.fields,
            env=env,
        )
    if member.kind == "guards":
        return AgentProfile(guards=_eval_guards(rt, member.fields, env))
    if member.kind == "history":
        return _eval_history_fields(
            rt,
            enabled=member.enabled,
            fields=member.fields,
            env=env,
        )
    if member.kind == "skills":
        from .skills import normalize_skills_settings

        values = eval_settings_fields(rt, member.fields, env, scope="skills")
        return AgentProfile(
            skills=normalize_skills_settings(values, enabled=values.pop("enabled", member.enabled)),
        )
    if member.kind == "codemode":
        values = eval_settings_fields(rt, member.fields, env, scope="codemode")
        values.setdefault("enabled", member.enabled)
        return AgentProfile(codemode=normalize_codemode_settings(values))
    if member.kind == "requires":
        requirements = normalize_adapter_requirements(list(member.requirements))
        return AgentProfile(
            requirements=requirements,
            requirement_origins={
                requirement: (member.requirement_locs[requirement],)
                for requirement in requirements
                if requirement in member.requirement_locs
            },
        )
    if member.kind == "budget":
        return AgentProfile(
            run_budget=RunBudget(
                request_limit=member.request_limit,
                tool_attempt_limit=member.tool_attempt_limit,
                input_token_limit=member.input_token_limit,
            )
        )
    if member.kind == "system":
        system = eval_system_value(
            rt,
            plain_value=member.plain_value,
            backtick_code=member.backtick_code,
            template_lines=member.template_lines,
            env=env,
        )
        return AgentProfile(system=system)
    if member.kind == "tools":
        return AgentProfile(tools=member.tool_names)
    if member.kind == "mcp":
        return AgentProfile(mcp_servers=(eval_mcp_fields(rt, member.fields, env),))
    if member.kind == "settings":
        return AgentProfile(settings=eval_settings_fields(rt, member.fields, env))
    if member.kind == "artifacts":
        return AgentProfile(artifacts=eval_artifacts_fields(rt, member.fields, env))
    if member.kind == "output":
        from ..lang.compiler.type_system import KediType

        output_type = KediType.from_node(
            member.type_expr,
            member.type_annotation,
        ).resolve_required(rt, env)
        return AgentProfile(output_type=output_type)
    if member.kind == "subagents":
        return AgentProfile(subagents=(member.name,))
    if member.kind == "max_agents":
        return AgentProfile(max_agents=member.value)
    if member.kind == "retries":
        return AgentProfile(retries=member.value)
    if member.kind == "workflow":
        return AgentProfile(workflow_mode=member.mode, workflow_tools=member.tools)
    raise KediExecutionError(f"Unknown profile member kind: {member.kind!r}")
