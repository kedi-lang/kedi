from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Literal, cast

from tree_sitter import Node

from kedi.agent_adapter.hooks import HOOK_EVENT_NAMES
from kedi.agent_adapter.meta import adapter_capability_names
from kedi.agent_profile.codemode import CODEMODE_SETTING_FIELDS
from kedi.agent_profile.settings import (
    MODEL_SETTING_KEYS,
    is_valid_model_setting_key,
)
from kedi.artifacts import ARTIFACT_POLICY_INPUT_FIELDS, ArtifactPolicy, ArtifactPolicyError
from kedi.directive_values import DIRECTIVE_RULES, FIELD_RULES, parse_field
from kedi.lang.ast import (
    AdapterDirectiveStmt,
    AgentConnectionField,
    AgentDirectiveStmt,
    ApprovalDirectiveStmt,
    ArtifactsDirectiveStmt,
    ArtifactsField,
    AutoSpec,
    BudgetDirectiveStmt,
    CodeModeDirectiveStmt,
    EffortDirectiveStmt,
    FallbackDirectiveStmt,
    HistoryDirectiveStmt,
    HooksDirectiveStmt,
    McpDirectiveStmt,
    McpField,
    ModelDirectiveStmt,
    PackageAdapterDecl,
    PackageMetadata,
    PackageModelDecl,
    ProfileModelEntry,
    RequiresDirectiveStmt,
    RetriesDirectiveStmt,
    SettingsDirectiveStmt,
    SettingsField,
    SkillsDirectiveStmt,
    SystemDirectiveStmt,
    TemplateLine,
    TextSegment,
    ToolDeclaration,
    UseDirectiveStmt,
)
from kedi.lang.parser.cst_helpers import _field, _identifier_name, _named_children, _src_text
from kedi.lang.parser.directive_context import selected_adapter
from kedi.lang.parser.escapes import dedent_block
from kedi.lang.parser.judge_conversion import names_judge

if TYPE_CHECKING:
    from kedi.lang.parser.cst_to_ast import _Walker


def _validate_effort_plain_value(self: _Walker, node: Node, value: str) -> None:
    if value in DIRECTIVE_RULES["effort"].options:
        return
    expected = ", ".join(DIRECTIVE_RULES["effort"].options)
    self._error(
        node,
        f"effort directive must be one of: {expected}",
        code="K-EFFORT-VALUE",
    )


def _validate_approval_plain_value(self: _Walker, node: Node, value: str) -> None:
    # Any other name is a judge's, which an import or an earlier cell may provide.
    if value in DIRECTIVE_RULES["approval"].options or names_judge(value):
        return
    self._error(
        node,
        "approval directive must be 'allow', 'deny', a judge's name, or an inline Python "
        "handler; 'edit' is only valid as ApprovalDecision.edit(...) from a handler",
        code="K-APPROVAL-VALUE",
    )


def _validate_mcp_transport_plain_value(self: _Walker, node: Node, value: str) -> None:
    if value in FIELD_RULES["mcp"]["transport"].options:
        return
    expected = ", ".join(FIELD_RULES["mcp"]["transport"].options)
    self._error(
        node,
        f"MCP transport must be one of: {expected}",
        code="K-MCP-TRANSPORT",
    )


def _validate_setting_key(self: _Walker, node: Node, name: str) -> None:
    """A name Kedi does not know is the selected adapter's to accept, before any model request.
    Where no package adapter or JSON-RPC bridge can be selected, it is likely a typo: a warning."""
    if is_valid_model_setting_key(name) or self.adapter_settings_open:
        return
    expected = ", ".join(sorted(MODEL_SETTING_KEYS))
    self._warning(
        node,
        f"{name!r} is not a Kedi setting, so the adapter must declare it; Kedi's model settings"
        f" are: {expected}",
        code="K-SETTING-KEY",
    )


_PACKAGE_ADAPTER_FIELDS = {
    "kind": "kind",
    "class": "class_path",
    "command": "command",
    "environment": "environment",
    "environment_project": "environment_project",
}


def _walk_package_adapter(self: _Walker, node: Node, package: PackageMetadata) -> None:
    name_node = _field(node, "name")
    body = _field(node, "body")
    assert name_node is not None and body is not None
    name = _identifier_name(self.source, name_node)
    if name in package.adapters:
        self._error(name_node, f"duplicate package adapter {name!r}", code="K-PACKAGE-DUP")
        return
    adapter = PackageAdapterDecl(name=name, loc=self._span(node))
    for child in _named_children(body):
        # The grammar admits only package_field entries here.
        field_node = _field(child, "name")
        value_node = _field(child, "value")
        assert field_node is not None and value_node is not None
        field_name = _identifier_name(self.source, field_node)
        attribute = _PACKAGE_ADAPTER_FIELDS.get(field_name)
        if attribute is None:
            expected = ", ".join(sorted(_PACKAGE_ADAPTER_FIELDS))
            self._error(
                field_node,
                f"unknown package adapter field {field_name!r}; expected one of: {expected}",
                code="K-PACKAGE-FIELD",
            )
            continue
        if field_name in adapter.field_locs:
            self._error(
                field_node,
                f"duplicate package adapter field {field_name!r}",
                code="K-PACKAGE-DUP",
            )
            continue
        setattr(adapter, attribute, _src_text(self.source, value_node).strip())
        adapter.field_locs[field_name] = self._span(field_node)
    package.adapters[name] = adapter


PACKAGE_MODEL_ADAPTERS = ("pydantic", "langchain")
"""The framework adapters a package model class can serve."""


def _walk_package_model(self: _Walker, node: Node, package: PackageMetadata) -> None:
    name_node = _field(node, "name")
    body = _field(node, "body")
    assert name_node is not None and body is not None
    prefix = _identifier_name(self.source, name_node)
    if prefix in package.models:
        self._error(name_node, f"duplicate package model {prefix!r}", code="K-PACKAGE-DUP")
        return
    model = PackageModelDecl(prefix=prefix, loc=self._span(node))
    for child in _named_children(body):
        # The grammar admits only package_field entries here.
        field_node = _field(child, "name")
        value_node = _field(child, "value")
        assert field_node is not None and value_node is not None
        adapter = _identifier_name(self.source, field_node)
        if adapter not in PACKAGE_MODEL_ADAPTERS:
            self._error(
                field_node,
                f"package model {prefix!r}: {adapter!r} is not a framework adapter; expected "
                + " or ".join(PACKAGE_MODEL_ADAPTERS),
                code="K-PACKAGE-FIELD",
            )
            continue
        if adapter in model.classes:
            self._error(
                field_node,
                f"package model {prefix!r} names {adapter!r} twice",
                code="K-PACKAGE-DUP",
            )
            continue
        model.classes[adapter] = _src_text(self.source, value_node).strip()
        model.field_locs[adapter] = self._span(field_node)
    package.models[prefix] = model


def _walk_package_directive(self: _Walker, node: Node) -> PackageMetadata:
    name_node = _field(node, "name")
    assert name_node is not None
    package = PackageMetadata(name=_identifier_name(self.source, name_node), loc=self._span(node))
    body = _field(node, "body")
    assert body is not None

    scalar_fields = {
        "author": "author",
        "contact": "contact",
        "version": "version",
        "source": "source",
        "python": "python_requirement",
        "license": "license",
    }
    dependency_blocks = {
        "package_python_dependencies": "python_dependencies",
        "package_kedi_dependencies": "kedi_dependencies",
    }
    for child in _named_children(body):
        if child.type in dependency_blocks:
            attribute = dependency_blocks[child.type]
            if attribute in package.field_locs:
                self._error(
                    child,
                    f"package manifest can define only one {attribute} block",
                    code="K-PACKAGE-DUP",
                )
                continue
            dependencies = _field(child, "body")
            assert dependencies is not None
            setattr(
                package,
                attribute,
                [
                    _src_text(self.source, value).strip()
                    for dependency in _named_children(dependencies)
                    if dependency.type == "package_dependency"
                    for value in [_field(dependency, "value")]
                    if value is not None and _src_text(self.source, value).strip()
                ],
            )
            package.field_locs[attribute] = self._span(child)
            continue
        if child.type == "package_adapters":
            if "adapters" in package.field_locs:
                self._error(
                    child,
                    "package manifest can define only one adapters block",
                    code="K-PACKAGE-DUP",
                )
                continue
            package.field_locs["adapters"] = self._span(child)
            entries = _field(child, "body")
            assert entries is not None
            for entry in _named_children(entries):
                _walk_package_adapter(self, entry, package)
            continue
        if child.type == "package_models":
            if "models" in package.field_locs:
                self._error(
                    child,
                    "package manifest can define only one models block",
                    code="K-PACKAGE-DUP",
                )
                continue
            package.field_locs["models"] = self._span(child)
            entries = _field(child, "body")
            assert entries is not None
            for entry in _named_children(entries):
                _walk_package_model(self, entry, package)
            continue
        assert child.type == "package_field"
        field_node = _field(child, "name")
        value_node = _field(child, "value")
        assert field_node is not None and value_node is not None
        field_name = _identifier_name(self.source, field_node)
        attribute = scalar_fields.get(field_name)
        if attribute is None:
            self._error(
                field_node,
                f"unknown package metadata field {field_name!r}",
                code="K-PACKAGE-FIELD",
            )
            continue
        if field_name in package.field_locs:
            self._error(
                field_node,
                f"duplicate package metadata field {field_name!r}",
                code="K-PACKAGE-DUP",
            )
            continue
        value = _src_text(self.source, value_node).strip()
        setattr(package, attribute, value)
        package.field_locs[field_name] = self._span(field_node)

    if package.python_requirement is not None:
        match = re.fullmatch(r"python@(\d+)\.(\d+)(?:-(\d+)\.(\d+))?", package.python_requirement)
        if match is None:
            self._error(
                node,
                "python must be python@MAJOR.MINOR or python@MAJOR.MINOR-MAJOR.MINOR",
                code="K-PACKAGE-PYTHON",
            )
        elif match.group(3) is not None:
            lower = (int(match.group(1)), int(match.group(2)))
            upper = (int(match.group(3)), int(match.group(4)))
            if upper < lower:
                self._error(
                    node,
                    "python version range must end at or after its start",
                    code="K-PACKAGE-PYTHON",
                )
    return package


def _walk_auto_directive(self: _Walker, node: Node) -> AutoSpec:
    body_node = _field(node, "body")
    if body_node is None:
        return AutoSpec(prompt="", loc=self._span(node))
    prompt_lines: List[str] = []
    for tline in _named_children(body_node):
        if tline.type != "template_line":
            continue
        # Auto prompts are free text — render the raw source minus
        # trailing newline, then dedent to remove the body's leading
        # indentation.
        expr = next(
            (c for c in _named_children(tline) if c.type == "template_expr"),
            None,
        )
        if expr is None:
            prompt_lines.append("")
        else:
            prompt_lines.append(_src_text(self.source, expr).rstrip())
    # Strip common leading indent (the auto body is indented under
    # the directive header; the user's prompt content typically lives
    # at one consistent indent level).
    dedented = dedent_block(prompt_lines)
    prompt = "\n".join(dedented).strip("\n")
    return AutoSpec(prompt=prompt, loc=self._span(node))


def _walk_tool_directive(self: _Walker, node: Node) -> ToolDeclaration:
    body_node = _field(node, "body")
    assert body_node is not None
    values: dict[str, str] = {}
    retry_on: tuple[str, ...] | None = None
    field_locs = {}
    known_fields = {"name", "description", "risk", "retries", "retry_on"}

    for child in _named_children(body_node):
        if child.type in ("line_comment", "block_comment"):
            continue
        if child.type == "tool_retry_on":
            field_name = "retry_on"
            if field_name in field_locs:
                self._error(child, "Duplicate tool field: 'retry_on'", code="K-TOOL-FIELD-DUP")
                continue
            field_locs[field_name] = self._span(child)
            retry_body = _field(child, "body")
            assert retry_body is not None
            names: list[str] = []
            seen_names: set[str] = set()
            for entry in _named_children(retry_body):
                if entry.type != "tool_exception_name":
                    continue
                name_node = _field(entry, "name")
                assert name_node is not None
                name = _identifier_name(self.source, name_node)
                if name not in seen_names:
                    seen_names.add(name)
                    names.append(name)
            retry_on = tuple(names)
            continue

        name_node = _field(child, "name")
        value_node = _field(child, "value")
        assert name_node is not None and value_node is not None
        field_name = _identifier_name(self.source, name_node)
        if field_name not in known_fields:
            self._error(
                name_node,
                f"Unknown tool field {field_name!r}; expected one of: "
                + ", ".join(sorted(known_fields)),
                code="K-TOOL-FIELD",
            )
            continue
        if field_name in field_locs:
            self._error(
                child,
                f"Duplicate tool field: {field_name!r}",
                code="K-TOOL-FIELD-DUP",
            )
            continue
        field_locs[field_name] = self._span(child)
        values[field_name] = _src_text(self.source, value_node).strip()

    exposed_name = values.get("name")

    risk_value = values.get("risk", "mutating")
    if risk_value not in FIELD_RULES["tool"]["risk"].options:
        self._error(
            body_node,
            "tool risk must be 'read_only', 'mutating', or 'sensitive'",
            code="K-TOOL-RISK",
        )
        risk_value = "mutating"
    risk = cast(Literal["read_only", "mutating", "sensitive"], risk_value)

    retries_text = values.get("retries", "0")
    if re.fullmatch(r"[0-9]+", retries_text) is None:
        self._error(
            body_node,
            "tool retries must be a nonnegative integer",
            code="K-TOOL-RETRIES",
        )
        retries = 0
    else:
        retries = int(retries_text)

    return ToolDeclaration(
        name=exposed_name,
        description=values.get("description"),
        risk=risk,
        retries=retries,
        retry_on=retry_on,
        field_locs=field_locs,
        loc=self._span(node),
    )


def _walk_requires_directive(self: _Walker, node: Node) -> RequiresDirectiveStmt:
    entries: list[Node] = []
    name_node = _field(node, "name")
    if name_node is not None:
        entries.append(name_node)
    body_node = _field(node, "body")
    if body_node is not None:
        for child in _named_children(body_node):
            if child.type != "requirement_name":
                continue
            entry_node = _field(child, "name")
            assert entry_node is not None
            entries.append(entry_node)

    known = adapter_capability_names()
    requirements: list[str] = []
    requirement_locs = {}
    for entry in entries:
        requirement = _identifier_name(self.source, entry)
        if requirement not in known:
            self._error(
                entry,
                f"Unknown adapter requirement {requirement!r}; expected one of: "
                + ", ".join(sorted(known)),
                code="K-REQUIRES-UNKNOWN",
            )
            continue
        if requirement not in requirement_locs:
            requirements.append(requirement)
            requirement_locs[requirement] = self._span(entry)

    return RequiresDirectiveStmt(
        requirements=requirements,
        requirement_locs=requirement_locs,
        loc=self._span(node),
    )


def _walk_budget_directive(self: _Walker, node: Node) -> BudgetDirectiveStmt:
    values: dict[str, int] = {}
    body = _field(node, "body")
    if body is not None:
        for child in _named_children(body):
            if child.type != "budget_field":
                continue
            name_node = _field(child, "name")
            value_node = _field(child, "value")
            assert name_node is not None and value_node is not None
            name = _identifier_name(self.source, name_node)
            if name not in {"request_limit", "tool_attempt_limit"}:
                self._error(name_node, f"Unknown budget field {name!r}", code="K-BUDGET-FIELD")
            elif name in values:
                self._error(name_node, f"Duplicate budget field {name!r}", code="K-BUDGET-DUP")
            else:
                values[name] = int(_src_text(self.source, value_node))
    return BudgetDirectiveStmt(**values, loc=self._span(node))


def _walk_model_directive(self: _Walker, node: Node) -> ModelDirectiveStmt:
    plain, code = self._walk_simple_directive_value(node)
    return ModelDirectiveStmt(plain_value=plain, backtick_code=code, loc=self._span(node))


def _walk_fallback_directive(self: _Walker, node: Node) -> FallbackDirectiveStmt:
    body = _field(node, "body")
    entries = (
        [entry for entry in _named_children(body) if entry.type == "fallback_entry"]
        if body is not None
        else [node]
    )
    values = []
    for entry in entries:
        plain, code = self._walk_simple_directive_value(entry)
        if plain is not None and (not plain.strip() or plain.startswith(('"', "'", "[", "{"))):
            self._error(
                entry,
                "fallback model IDs must be plain text or a backtick expression",
                code="K-FALLBACK-VALUE",
            )
        values.append(
            ProfileModelEntry(plain_value=plain, backtick_code=code, loc=self._span(entry))
        )
    return FallbackDirectiveStmt(values=values, loc=self._span(node))


def _walk_agent_directive(self: _Walker, node: Node) -> AgentDirectiveStmt:
    plain, code, command_plain, command_code, connection_fields = self._walk_agent_directive_parts(
        node
    )
    return AgentDirectiveStmt(
        plain_value=plain,
        backtick_code=code,
        command_plain_value=command_plain,
        command_backtick_code=command_code,
        connection_fields=connection_fields,
        loc=self._span(node),
    )


def _walk_agent_directive_parts(
    self: _Walker,
    node: Node,
) -> tuple[
    str | None,
    str | None,
    str | None,
    str | None,
    list[AgentConnectionField],
]:
    body_node = _field(node, "body")
    if body_node is None:
        plain, code = self._walk_simple_directive_value(node)
        return plain, code, None, None, []

    value_node = _field(node, "value")
    if value_node is not None:
        plain, code = self._walk_simple_directive_value(node)
        fields = [
            _walk_agent_connection_field(self, child)
            for child in _named_children(body_node)
            if child.type in {"agent_field", "agent_section"}
        ]
        return plain, code, None, None, fields

    fields = [child for child in _named_children(body_node) if child.type == "agent_field"]
    if len(fields) != 1:
        self._error(
            body_node,
            "Multiline '> agent:' must contain exactly one agent entry",
            code="K-AGENT-BODY",
        )
        return None, None, None, None, []
    field = fields[0]
    name_node = _field(field, "name")
    value_node = _field(field, "value")
    assert name_node is not None
    assert value_node is not None
    plain = _identifier_name(self.source, name_node)
    if value_node.type == "inline_python_expr":
        code_node = _field(value_node, "code")
        assert code_node is not None
        return plain, None, None, _src_text(self.source, code_node), []
    return plain, None, _src_text(self.source, value_node).strip(), None, []


def _walk_agent_connection_field(self: _Walker, node: Node) -> AgentConnectionField:
    name_node = _field(node, "name")
    assert name_node is not None
    name = _identifier_name(self.source, name_node)
    body_node = _field(node, "body")
    if body_node is not None:
        return AgentConnectionField(
            name=name,
            fields=[
                _walk_agent_connection_field(self, child)
                for child in _named_children(body_node)
                if child.type == "agent_field"
            ],
            loc=self._span(node),
        )
    value_node = _field(node, "value")
    assert value_node is not None
    if value_node.type == "inline_python_expr":
        code_node = _field(value_node, "code")
        assert code_node is not None
        return AgentConnectionField(
            name=name,
            backtick_code=_src_text(self.source, code_node),
            loc=self._span(node),
        )
    plain = _src_text(self.source, value_node).strip()
    if name == "scheme":
        _check_plain_field(self, value_node, "auth", name, plain)
    return AgentConnectionField(
        name=name,
        plain_value=plain,
        loc=self._span(node),
    )


def _walk_adapter_directive(self: _Walker, node: Node) -> AdapterDirectiveStmt:
    plain, code = self._walk_simple_directive_value(node)
    return AdapterDirectiveStmt(plain_value=plain, backtick_code=code, loc=self._span(node))


def _walk_simple_directive_value(self: _Walker, node: Node) -> tuple[str | None, str | None]:
    value_node = _field(node, "value")
    assert value_node is not None
    if value_node.type == "inline_python_expr":
        code_node = _field(value_node, "code")
        assert code_node is not None
        return None, _src_text(self.source, code_node)
    return _src_text(self.source, value_node).strip(), None


def _walk_retries_directive(self: _Walker, node: Node) -> RetriesDirectiveStmt:
    value_node = _field(node, "value")
    assert value_node is not None
    return RetriesDirectiveStmt(value=int(_src_text(self.source, value_node)), loc=self._span(node))


def _walk_effort_directive(self: _Walker, node: Node) -> EffortDirectiveStmt:
    value_node = _field(node, "value")
    assert value_node is not None
    if value_node.type == "inline_python_expr":
        code_node = _field(value_node, "code")
        assert code_node is not None
        return EffortDirectiveStmt(
            backtick_code=_src_text(self.source, code_node),
            loc=self._span(node),
        )
    plain = _src_text(self.source, value_node).strip()
    self._validate_effort_plain_value(value_node, plain)
    return EffortDirectiveStmt(plain_value=plain, loc=self._span(node))


def _walk_approval_directive(self: _Walker, node: Node) -> ApprovalDirectiveStmt:
    plain, code = self._walk_simple_directive_value(node)
    if plain is not None:
        value_node = _field(node, "value")
        assert value_node is not None
        self._validate_approval_plain_value(value_node, plain)
    return ApprovalDirectiveStmt(plain_value=plain, backtick_code=code, loc=self._span(node))


def _walk_hooks_directive(self: _Walker, node: Node) -> HooksDirectiveStmt:
    value_node = _field(node, "value")
    if value_node is not None:
        if value_node.type == "inline_python_expr":
            return HooksDirectiveStmt(
                enabled=True, fields=[_activation_field(self, value_node)], loc=self._span(node)
            )
        value = _src_text(self.source, value_node).strip()
        if value not in DIRECTIVE_RULES["hooks"].options:
            self._error(
                value_node,
                "hooks directive must be 'enabled' or 'disabled'",
                code="K-HOOKS-VALUE",
            )
        return HooksDirectiveStmt(enabled=value == "enabled", loc=self._span(node))

    body_node = _field(node, "body")
    assert body_node is not None
    fields: list[SettingsField] = []
    for child in _named_children(body_node):
        if child.type in ("line_comment", "block_comment"):
            continue
        field = self._walk_settings_value_field(child)
        if field.name not in HOOK_EVENT_NAMES:
            expected = ", ".join(HOOK_EVENT_NAMES)
            self._error(
                child,
                f"Unknown hook event {field.name!r}; expected one of: {expected}",
                code="K-HOOKS-EVENT",
            )
            continue
        fields.append(field)
    return HooksDirectiveStmt(enabled=True, fields=fields, loc=self._span(node))


def _walk_history_directive(self: _Walker, node: Node) -> HistoryDirectiveStmt:
    value_node = _field(node, "value")
    if value_node is not None:
        if value_node.type == "inline_python_expr":
            return HistoryDirectiveStmt(
                enabled=True, fields=[_activation_field(self, value_node)], loc=self._span(node)
            )
        value = _src_text(self.source, value_node).strip()
        if value not in DIRECTIVE_RULES["history"].options:
            self._error(
                value_node,
                "history directive must be 'enabled' or 'disabled'",
                code="K-HISTORY-VALUE",
            )
        return HistoryDirectiveStmt(enabled=value == "enabled", loc=self._span(node))

    body_node = _field(node, "body")
    assert body_node is not None
    enabled: bool | None = None
    fields: list[SettingsField] = []
    seen: set[str] = set()
    for child in _named_children(body_node):
        if child.type in ("line_comment", "block_comment"):
            continue
        field = self._walk_settings_value_field(child)
        name = field.name
        if name not in {
            "enabled",
            "compaction_mode",
            "compaction_threshold",
            "processor",
            "processor_condition",
        }:
            self._error(
                child,
                "history setting must be one of: enabled, compaction_mode, compaction_threshold, processor, processor_condition",
                code="K-HISTORY-KEY",
            )
            continue
        if name in seen:
            self._error(
                child,
                f"Duplicate history setting: {name!r}",
                code="K-HISTORY-DUP",
            )
            continue
        seen.add(name)
        if name == "enabled":
            if field.backtick_code is not None:
                fields.append(field)
                enabled = True
                continue
            value = (field.plain_value or "").strip()
            enabled = value == "true"
            continue
        fields.append(field)
    if enabled is None:
        self._error(
            body_node,
            "history block requires an 'enabled: true' or 'enabled: false' setting",
            code="K-HISTORY-ENABLED-REQUIRED",
        )
    return HistoryDirectiveStmt(
        enabled=enabled is True,
        fields=fields,
        loc=self._span(node),
    )


def _walk_skills_directive(self: _Walker, node: Node) -> SkillsDirectiveStmt:
    value_node = _field(node, "value")
    if value_node is not None:
        if value_node.type == "inline_python_expr":
            return SkillsDirectiveStmt(
                enabled=True, fields=[_activation_field(self, value_node)], loc=self._span(node)
            )
        value = _src_text(self.source, value_node).strip()
        if value not in DIRECTIVE_RULES["skills"].options:
            self._error(
                value_node,
                "skills directive must be 'enabled' or 'disabled'",
                code="K-SKILLS-VALUE",
            )
        return SkillsDirectiveStmt(enabled=value == "enabled", loc=self._span(node))

    body_node = _field(node, "body")
    assert body_node is not None
    enabled: bool | None = None
    fields: list[SettingsField] = []
    seen: set[str] = set()
    allowed = {
        "enabled",
        "cwd",
        "max_skills",
        "include_registry",
        "include_all",
        "exclude_paths",
    }
    for child in _named_children(body_node):
        if child.type in ("line_comment", "block_comment"):
            continue
        field = self._walk_settings_value_field(child)
        name = field.name
        if name not in allowed:
            self._error(
                child,
                "skills setting must be one of: " + ", ".join(sorted(allowed)),
                code="K-SKILLS-KEY",
            )
            continue
        if name in seen:
            self._error(
                child,
                f"Duplicate skills setting: {name!r}",
                code="K-SKILLS-DUP",
            )
            continue
        seen.add(name)
        if name == "enabled":
            if field.backtick_code is not None:
                fields.append(field)
                enabled = True
            else:
                enabled = (field.plain_value or "").strip() == "true"
            continue
        fields.append(field)
    if enabled is None:
        self._error(
            body_node,
            "skills block requires an 'enabled: true' or 'enabled: false' setting",
            code="K-SKILLS-ENABLED-REQUIRED",
        )
    return SkillsDirectiveStmt(
        enabled=enabled is True,
        fields=fields,
        loc=self._span(node),
    )


def _walk_codemode_directive(self: _Walker, node: Node) -> CodeModeDirectiveStmt:
    value_node = _field(node, "value")
    if value_node is not None:
        if value_node.type == "inline_python_expr":
            return CodeModeDirectiveStmt(
                enabled=True, fields=[_activation_field(self, value_node)], loc=self._span(node)
            )
        value = _src_text(self.source, value_node).strip()
        if value not in DIRECTIVE_RULES["codemode"].options:
            self._error(
                value_node,
                "codemode directive must be 'enabled' or 'disabled'",
                code="K-CODEMODE-VALUE",
            )
        return CodeModeDirectiveStmt(enabled=value == "enabled", loc=self._span(node))

    body_node = _field(node, "body")
    assert body_node is not None
    enabled = True
    fields: list[SettingsField] = []
    seen: set[str] = set()
    for child in _named_children(body_node):
        if child.type in ("line_comment", "block_comment"):
            continue
        if child.type == "codemode_preload_tools_field":
            preload_body = _field(child, "body")
            if preload_body is None:
                field = self._walk_settings_value_field(child)
            else:
                preload_tools = [
                    _src_text(self.source, preload_node).strip()
                    for item in _named_children(preload_body)
                    if item.type == "codemode_preload_tool_name"
                    and (preload_node := _field(item, "value")) is not None
                ]
                field = SettingsField(
                    name="preload_tools",
                    plain_values=preload_tools,
                    loc=self._span(child),
                )
        else:
            field = self._walk_settings_value_field(child)
        name = field.name
        if name not in CODEMODE_SETTING_FIELDS:
            self._error(
                child,
                "codemode setting must be one of: " + ", ".join(sorted(CODEMODE_SETTING_FIELDS)),
                code="K-CODEMODE-KEY",
            )
            continue
        if name in seen:
            self._error(
                child,
                f"Duplicate codemode setting: {name!r}",
                code="K-CODEMODE-DUP",
            )
            continue
        seen.add(name)
        if name == "enabled":
            if field.backtick_code is not None:
                fields.append(field)
                enabled = True
            else:
                value = (field.plain_value or "").strip()
                enabled = value == "true"
            continue
        fields.append(field)
    return CodeModeDirectiveStmt(enabled=enabled, fields=fields, loc=self._span(node))


def _walk_system_directive(self: _Walker, node: Node) -> SystemDirectiveStmt:
    head = _field(node, "head")
    body = _field(node, "body")
    lines: List[TemplateLine] = []
    if head is not None:
        lines.append(self._system_line_from_expr(head))
    if body is not None:
        for child in _named_children(body):
            if child.type != "system_line":
                continue
            expr_node = _field(child, "line")
            if expr_node is not None:
                lines.append(self._system_line_from_expr(expr_node))
    if lines:
        plain = "\n".join(
            "".join(seg.text for seg in line.segments if isinstance(seg, TextSegment)).strip()
            for line in lines
        ).strip()
        return SystemDirectiveStmt(
            plain_value=plain or None,
            template_lines=lines,
            loc=self._span(node),
        )

    value_node = _field(node, "value")
    if value_node is None:
        return SystemDirectiveStmt(loc=self._span(node))
    if value_node.type == "inline_python_expr":
        code_node = _field(value_node, "code")
        assert code_node is not None
        return SystemDirectiveStmt(
            backtick_code=_src_text(self.source, code_node),
            loc=self._span(node),
        )
    plain = _src_text(self.source, value_node).strip()
    return SystemDirectiveStmt(plain_value=plain, loc=self._span(node))


def _walk_mcp_directive(self: _Walker, node: Node) -> McpDirectiveStmt:
    body_node = _field(node, "body")
    assert body_node is not None
    fields: list[McpField] = []
    for child in _named_children(body_node):
        if child.type in ("line_comment", "block_comment"):
            continue
        fields.append(self._walk_mcp_field(child))
    return McpDirectiveStmt(fields=fields, loc=self._span(node))


def _walk_mcp_field(self: _Walker, node: Node) -> McpField:
    name_node = _field(node, "name")
    value_node = _field(node, "value")
    assert name_node is not None
    assert value_node is not None
    name = _identifier_name(self.source, name_node)
    if value_node.type == "inline_python_expr":
        code_node = _field(value_node, "code")
        assert code_node is not None
        return McpField(
            name=name,
            backtick_code=_src_text(self.source, code_node),
            loc=self._span(node),
        )
    plain = _src_text(self.source, value_node).strip()
    if name == "transport":
        self._validate_mcp_transport_plain_value(value_node, plain)
    else:
        _check_plain_field(self, value_node, "mcp", name, plain)
    return McpField(
        name=name,
        plain_value=plain,
        loc=self._span(node),
    )


def _walk_settings_directive(self: _Walker, node: Node) -> SettingsDirectiveStmt:
    body_node = _field(node, "body")
    assert body_node is not None
    fields: list[SettingsField] = []
    seen: set[str] = set()
    for child in _named_children(body_node):
        if child.type in ("line_comment", "block_comment"):
            continue
        setting = self._walk_settings_field(child)
        if setting.name in seen:
            self._error(
                child,
                f"Duplicate settings field: {setting.name!r}",
                code="K-SETTING-DUP",
            )
        seen.add(setting.name)
        fields.append(setting)
    return SettingsDirectiveStmt(fields=fields, loc=self._span(node))


def _walk_settings_field(self: _Walker, node: Node) -> SettingsField:
    field = self._walk_settings_value_field(node)
    name_node = _field(node, "name")
    assert name_node is not None
    self._validate_setting_key(name_node, field.name)
    return field


def _walk_settings_value_field(self: _Walker, node: Node) -> SettingsField:
    name_node = _field(node, "name")
    value_node = _field(node, "value")
    assert name_node is not None
    assert value_node is not None
    name = _identifier_name(self.source, name_node)
    if value_node.type == "inline_python_expr":
        code_node = _field(value_node, "code")
        assert code_node is not None
        return SettingsField(
            name=name,
            backtick_code=_src_text(self.source, code_node),
            loc=self._span(node),
        )
    plain = _src_text(self.source, value_node).strip()
    assert node.parent is not None
    scope = node.parent.type.removesuffix("_body")
    _check_plain_field(self, value_node, scope, name, plain)
    return SettingsField(
        name=name,
        plain_value=plain,
        loc=self._span(node),
    )


def _walk_artifacts_directive(self: _Walker, node: Node) -> ArtifactsDirectiveStmt:
    body_node = _field(node, "body")
    assert body_node is not None
    fields: list[ArtifactsField] = []
    seen: set[str] = set()
    for child in _named_children(body_node):
        if child.type in ("line_comment", "block_comment"):
            continue
        artifact_field = self._walk_artifacts_field(child)
        if artifact_field.name in seen:
            self._error(
                child,
                f"Duplicate artifacts field: {artifact_field.name!r}",
                code="K-ARTIFACTS-DUP",
            )
        seen.add(artifact_field.name)
        fields.append(artifact_field)
    return ArtifactsDirectiveStmt(fields=fields, loc=self._span(node))


def _walk_artifacts_field(self: _Walker, node: Node) -> ArtifactsField:
    name_node = _field(node, "name")
    value_node = _field(node, "value")
    assert name_node is not None
    assert value_node is not None
    name = _identifier_name(self.source, name_node)
    if name not in ARTIFACT_POLICY_INPUT_FIELDS:
        choices = ", ".join(sorted(ARTIFACT_POLICY_INPUT_FIELDS))
        self._error(
            name_node,
            f"Unknown artifacts field {name!r}; expected one of: {choices}",
            code="K-ARTIFACTS-FIELD",
        )
    if value_node.type == "inline_python_expr":
        code_node = _field(value_node, "code")
        assert code_node is not None
        return ArtifactsField(
            name=name,
            backtick_code=_src_text(self.source, code_node),
            loc=self._span(node),
        )
    plain_value = _src_text(self.source, value_node).strip()
    if name in ARTIFACT_POLICY_INPUT_FIELDS:
        try:
            value = parse_field("artifacts", name, plain_value)
            if name == "query_artifacts":
                value = "enabled" if value else "disabled"
            ArtifactPolicy.patch({name: value})
        except (ArtifactPolicyError, ValueError) as exc:
            self._error(
                value_node,
                str(exc),
                code="K-ARTIFACTS-VALUE",
            )
    return ArtifactsField(
        name=name,
        plain_value=plain_value,
        loc=self._span(node),
    )


def _activation_field(self: _Walker, node: Node) -> SettingsField:
    code_node = _field(node, "code")
    assert code_node is not None
    return SettingsField(
        name="enabled", backtick_code=_src_text(self.source, code_node), loc=self._span(node)
    )


def _check_plain_field(self: _Walker, node: Node, scope: str, name: str, plain: str) -> None:
    adapter = selected_adapter(self.source, node)
    try:
        parse_field(scope, name, plain, adapter=adapter)
    except ValueError as exc:
        self._error(node, str(exc), code="K-DIRECTIVE-VALUE")


def _walk_use_directive(self: _Walker, node: Node) -> UseDirectiveStmt:
    body_node = _field(node, "body")
    if body_node is not None:
        tool_names = self._walk_use_tool_names(body_node)
        return UseDirectiveStmt(tool_names=tool_names, loc=self._span(node))
    name_node = _field(node, "name")
    assert name_node is not None
    return UseDirectiveStmt(
        target=_identifier_name(self.source, name_node),
        loc=self._span(node),
    )


def _walk_use_tool_names(self: _Walker, body_node: Node) -> list[str]:
    tool_names: list[str] = []
    for child in _named_children(body_node):
        if child.type == "use_tool_name":
            name_node = _field(child, "name")
            assert name_node is not None
            tool_names.append(_identifier_name(self.source, name_node))
        elif child.type == "use_tool_backtick":
            name_node = _field(child, "name")
            assert name_node is not None
            tool_names.append(_identifier_name(self.source, name_node))
    if not tool_names:
        self._error(
            body_node,
            "Multiline '> use:' must list at least one tool",
            code="K-USE-EMPTY",
        )
    return tool_names
