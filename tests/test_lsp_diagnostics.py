"""LSP feature tests."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from lsprotocol import types as lsp

import kedi.lang.ast as kedi_ast
import kedi.lsp.features.capabilities as lsp_capabilities_module
import kedi.lsp.features.capability_state as capability_state_module
import kedi.lsp.features.diagnostics as lsp_diagnostics_module
import kedi.lsp.features.python_regions as python_regions_module
import kedi.lsp.features.symbols as lsp_symbols_module
from kedi.agent_adapter import AdapterCapabilities
from kedi.agent_adapter.meta import HookCapabilities
from kedi.lang.ast import (
    OutputSegment,
    ProfileCodeModeEntry,
    ProfileDefStmt,
    ProfileHooksEntry,
    ProfileSkillsEntry,
    Program,
    SettingsField,
    Span,
    TemplateLine,
    TypeApply,
    TypeDef,
    TypeExpr,
    TypeField,
    TypeLiteral,
    TypePython,
    TypeRef,
    TypeUnion,
    UseDirectiveStmt,
)
from kedi.lang.parser.diagnostics import KediDiagnostic

# ---------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------


def test_diagnostics_empty_for_valid_program():
    src = "@p():\n  = ok\n"
    assert lsp_diagnostics_module.compute_diagnostics(src, "example.kedi") == []


def test_diagnostics_accept_annotated_output_description():
    src = '@p():\n  >> Capital is [capital: Annotated[str, "City name"]].\n'
    assert lsp_diagnostics_module.compute_diagnostics(src, "example.kedi") == []


@pytest.mark.parametrize(
    "annotation",
    [
        "Iterable",
        "Mapping",
        "Sequence",
        "Tuple",
        "bytearray",
        "object",
        "range",
        "slice",
        "tuple",
    ],
)
def test_diagnostics_reject_unsupported_kedi_types(annotation: str) -> None:
    src = f"@p(value: {annotation}) -> str:\n  = ok\n"

    diagnostics = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diagnostics) == 1
    assert diagnostics[0].code == "K-TYPE-UNSUPPORTED"
    assert diagnostics[0].severity == lsp.DiagnosticSeverity.Error
    assert annotation in diagnostics[0].message


def test_diagnostics_warns_when_annotated_description_is_missing():
    src = "@p():\n  >> Capital is [capital: Annotated[str]].\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    assert diags[0].code == "K-ANNOTATED-DESCRIPTION"
    assert diags[0].severity == lsp.DiagnosticSeverity.Warning
    assert 'Annotated[type, "description"]' in diags[0].message


def test_profile_output_type_participates_in_annotated_diagnostics():
    src = "> profile: worker:\n  > output: Annotated[str]\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    assert diags[0].code == "K-ANNOTATED-DESCRIPTION"


def test_diagnostics_warns_for_annotated_inside_union_type():
    src = "@p():\n  >> Value: [value: Annotated[str] | int].\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    assert diags[0].code == "K-ANNOTATED-DESCRIPTION"


def test_diagnostics_warns_when_annotated_description_is_not_string():
    src = "@p():\n  >> Capital is [capital: Annotated[str, int]].\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    assert diags[0].code == "K-ANNOTATED-DESCRIPTION"
    assert "second argument should be a string literal" in diags[0].message


def test_diagnostics_warns_when_annotated_has_extra_metadata():
    src = '~Person(name: Annotated[str, "Full name", "unused"])\n= ok\n'
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    assert diags[0].code == "K-ANNOTATED-EXTRA"
    assert "extra Annotated metadata is ignored" in diags[0].message


def test_diagnostics_warns_when_annotated_metadata_beside_the_description_does_nothing():
    src = '~Person(name: Annotated[str, "Full name", int])\n= ok\n'
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert [diag.code for diag in diags] == ["K-ANNOTATED-EXTRA"]
    # The warning sits on the argument that does nothing, not on the whole annotation.
    assert diags[0].range.start.character == src.index("int]")


def test_diagnostics_warns_when_annotated_description_is_not_the_first_metadata():
    # Kedi drops a description that follows metadata it cannot use (issue #436).
    src = '~Person(name: Annotated[str, int, "Full name"])\n= ok\n'
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert sorted(diag.code for diag in diags) == ["K-ANNOTATED-DESCRIPTION", "K-ANNOTATED-EXTRA"]
    described = next(diag for diag in diags if diag.code == "K-ANNOTATED-DESCRIPTION")
    assert "first metadata argument" in described.message


@pytest.mark.parametrize(
    "annotation",
    [
        'Annotated[float, "Evaluation score", `Constraints(ge=0, le=2)`]',
        "Annotated[int, `Constraints(ge=1, le=5)`]",
        'Annotated[int, `Constraints(ge=1)`, "Count"]',
    ],
)
def test_diagnostics_accept_backtick_annotated_metadata(annotation: str) -> None:
    # Kedi applies backtick metadata (Constraints, decision criteria), so none of it is "extra"
    # and a description beside it is optional (issue #436).
    prelude = "```\nfrom kedi import Constraints\n```\n"
    fields = f"~Review(score: {annotation})\n[score: {annotation}] = `1`\n"
    template = f">> Score: [value: {annotation}]\n= ok\n"

    assert lsp_diagnostics_module.compute_diagnostics(prelude + fields + template, "x.kedi") == []


def test_annotated_diagnostics_cover_raw_invoke_captures():
    src = "[score: Annotated[float]] << Score the answer.\n= `score`\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert [diag.code for diag in diags] == ["K-ANNOTATED-DESCRIPTION"]


def test_dsl_guide_constraints_examples_have_no_editor_warnings():
    guide = (Path(__file__).parents[1] / "docs" / "KEDI_DSL.md").read_text()
    section = guide.split("### Validation Constraints", 1)[1].split("\n## ", 1)[0]
    examples = re.findall(r"````kedi\n(.*?)````", section, re.DOTALL)

    assert len(examples) == 2
    for source in examples:
        assert lsp_diagnostics_module.compute_diagnostics(source, "example.kedi") == []


def test_diagnostics_ignore_comments_inside_directive_bodies():
    mcp = "> mcp:\n    transport: http\n    # comment while editing\n    url: http://x\n"
    settings = (
        "> settings:\n    temperature: 0.2\n    ###\n    editing\n    ###\n    max_tokens: 5\n"
    )

    assert lsp_diagnostics_module.compute_diagnostics(mcp, "mcp.kedi") == []
    assert lsp_diagnostics_module.compute_diagnostics(settings, "settings.kedi") == []


def test_artifact_diagnostics_validate_values_and_adapter_capabilities() -> None:
    invalid = lsp_diagnostics_module.compute_diagnostics(
        "> artifacts:\n  threshold: invalid\n",
        "artifacts.kedi",
    )
    assert [diagnostic.code for diagnostic in invalid] == ["K-ARTIFACTS-VALUE"]
    assert invalid[0].range.start.line == 1
    assert invalid[0].range.start.character == len("  threshold: ")

    unsupported = lsp_diagnostics_module.compute_diagnostics(
        "> agent: acp\n> artifacts:\n  enabled: true\n",
        "artifacts.kedi",
    )
    assert {diagnostic.code for diagnostic in unsupported} == {"K-ADAPTER-CAPABILITY"}
    assert len(unsupported) == 1

    supported = lsp_diagnostics_module.compute_diagnostics(
        "> adapter: pydantic\n> artifacts:\n  enabled: true\n",
        "artifacts.kedi",
    )
    assert supported == []


def test_profile_artifact_diagnostics_follow_profile_adapter_capabilities() -> None:
    diagnostics = lsp_diagnostics_module.compute_diagnostics(
        "> profile: remote:\n  > agent: acp\n  > artifacts:\n    enabled: true\n",
        "artifacts.kedi",
    )

    assert len(diagnostics) == 1
    assert {diagnostic.code for diagnostic in diagnostics} == {"K-ADAPTER-CAPABILITY"}


def test_artifact_inline_python_is_exposed_as_python_range() -> None:
    source = "> artifacts:\n  threshold: `args.threshold`\n"

    ranges = python_regions_module.compute_python_ranges(source)

    assert any(item["kind"] == "inline" and item["text"] == "args.threshold" for item in ranges)


def test_diagnostics_accept_tools_fixture() -> None:
    path = Path("tests/files/tools.kedi").resolve()
    src = path.read_text(encoding="utf-8")
    assert lsp_diagnostics_module.compute_diagnostics(src, str(path)) == []


def test_diagnostics_surfaces_parser_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    warning = KediDiagnostic(
        severity="warning",
        message="legacy warning",
        span=Span(0, 1, 1, 1, 1, 2),
        code="K-TEST-WARN",
    )
    prog = Program(parser_warnings=[warning])

    def _fake_parse(*_args: Any, **_kwargs: Any) -> Program:
        return prog

    monkeypatch.setattr(lsp_diagnostics_module, "parse_program", _fake_parse)
    diags = lsp_diagnostics_module.compute_diagnostics("= ok\n", "example.kedi")
    assert len(diags) == 1
    assert diags[0].code == "K-TEST-WARN"
    assert diags[0].severity == lsp.DiagnosticSeverity.Warning


def test_diagnostics_reports_duplicate_type_field():
    src = "~Item(name, name)\n= ok\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")
    assert diags
    d = diags[0]
    assert d.severity == lsp.DiagnosticSeverity.Error
    assert "duplicate field" in d.message.lower()
    assert d.source == "kedi"
    assert d.range.start.line == 0


def test_diagnostics_reports_unterminated_block_comment():
    diags = lsp_diagnostics_module.compute_diagnostics("###\nbody never closed\n", "example.kedi")
    assert any("unterminated" in d.message.lower() for d in diags)


def test_diagnostics_reports_legacy_optimize_empty_message():
    src = "@p():\n  > optimize: empty:\n\n  = done\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")
    assert any("must have an indented block" in d.message for d in diags)


def test_diagnostics_report_invalid_top_level_effort_value() -> None:
    diags = lsp_diagnostics_module.compute_diagnostics("> effort: extreme\n", "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-EFFORT-VALUE"
    assert "must be one of" in diag.message
    assert diag.range.start.line == 0


def test_diagnostics_report_invalid_profile_effort_value() -> None:
    src = "> profile: strict:\n    > effort: extreme\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-EFFORT-VALUE"
    assert "must be one of" in diag.message
    assert diag.range.start.line == 1


def test_diagnostics_report_invalid_mcp_transport_value() -> None:
    src = "> mcp:\n    transport: websocket\n    url: http://localhost:8000\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-MCP-TRANSPORT"
    assert "streamable-http" in diag.message
    assert diag.range.start.line == 1
    assert diag.range.start.character == 15


def test_diagnostics_accept_streamable_http_mcp_transport() -> None:
    src = "> mcp:\n    transport: streamable-http\n    url: http://localhost:8000/mcp\n"

    assert lsp_diagnostics_module.compute_diagnostics(src, "example.kedi") == []


def test_diagnostics_errors_when_adapter_lacks_structured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_structured_output=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_structured_output=False),
    )
    src = "> agent: codex\n\n>> Capital is [capital].\n"

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-ADAPTER-CAPABILITY"
    assert diag.severity == lsp.DiagnosticSeverity.Error
    assert "structured template output fields" in diag.message
    assert diag.range.start.line == 2
    assert diag.range.start.character == len(">> Capital is ")


def test_capability_diagnostics_descend_into_loop_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_structured_output=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_structured_output=False),
    )
    source = (
        "> agent: codex\n"
        "> loop [item]: `[1]`:\n"
        "  [copy: int] = `item`\n"
        "> map:\n"
        "  >> Result is [result].\n"
    )

    diagnostics = lsp_diagnostics_module.compute_diagnostics(source, "map-capability.kedi")

    assert len(diagnostics) == 1
    assert diagnostics[0].code == "K-ADAPTER-CAPABILITY"
    assert diagnostics[0].range.start.line == 4


def test_capability_diagnostics_descend_into_else_and_conditional_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_structured_output=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_structured_output=False),
    )
    source = (
        "> agent: codex\n"
        "> if: `False`:\n"
        "  [unused] = no\n"
        "> else:\n"
        "  >> Else [result].\n"
        "> loop: `False`:\n"
        "  >> Loop [item].\n"
    )

    diagnostics = lsp_diagnostics_module.compute_diagnostics(source, "nested-capability.kedi")

    assert [diagnostic.range.start.line for diagnostic in diagnostics] == [4, 6]


def test_legacy_template_lines_receive_adapter_capability_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_structured_output=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_structured_output=False),
    )
    output = OutputSegment(name="capital", loc=Span(0, 1, 1, 1, 1, 8))
    program = Program(source_text="Capital [capital]\n")

    diagnostics = lsp_capabilities_module._scan_capability_scope(
        program,
        [TemplateLine(segments=[output])],
        capability_state_module._AdapterDiagnosticState(shortname="codex", kind="agent-harness"),
        {},
        {},
        set(),
        {},
    )

    assert len(diagnostics) == 1
    assert diagnostics[0].code == "K-ADAPTER-CAPABILITY"
    assert "structured template output fields" in diagnostics[0].message


@pytest.mark.parametrize(
    ("src", "code", "message", "line", "character"),
    [
        (
            "> agent: foobarbaz\n",
            "K-ADAPTER-NOT-FOUND",
            "> agent: unknown adapter 'foobarbaz'",
            0,
            len("> agent: "),
        ),
        (
            "> adapter: foobarbaz\n",
            "K-ADAPTER-NOT-FOUND",
            "> adapter: unknown adapter 'foobarbaz'",
            0,
            len("> adapter: "),
        ),
        (
            "> adapter: claude\n",
            "K-ADAPTER-KIND",
            "cannot select 'claude': it is an agent harness",
            0,
            len("> adapter: "),
        ),
        (
            "> profile: invalid:\n    > adapter: codex\n",
            "K-ADAPTER-KIND",
            "cannot select 'codex'",
            1,
            len("    > adapter: "),
        ),
    ],
)
def test_diagnostics_report_invalid_agent_adapter_selection(
    src: str,
    code: str,
    message: str,
    line: int,
    character: int,
) -> None:
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == code
    assert diag.severity == lsp.DiagnosticSeverity.Error
    assert message in diag.message
    assert diag.range.start.line == line
    assert diag.range.start.character == character


def test_diagnostics_error_for_codex_unsupported_output_format() -> None:
    src = "> agent: codex\n\n>> Return [file: FileUrl].\n"

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-ADAPTER-SCHEMA-FORMAT"
    assert diag.severity == lsp.DiagnosticSeverity.Error
    assert "FileUrl" in diag.message
    assert "uri" in diag.message
    assert "Annotated[str" in diag.message
    assert diag.range.start.line == 2
    assert diag.range.start.character == len(">> Return [file: ")


def test_diagnostics_error_for_nested_codex_unsupported_output_format() -> None:
    src = "~Artifact(file: FileUrl)\n\n> agent: codex\n\n>> Return [artifact: Artifact].\n"

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-ADAPTER-SCHEMA-FORMAT"
    assert "FileUrl" in diag.message
    assert diag.range.start.line == 4
    assert diag.range.start.character == len(">> Return [artifact: ")


def test_diagnostics_accept_provider_supported_output_formats() -> None:
    codex_src = "> agent: codex\n\n>> Return [email: Email] on [day: date].\n"
    claude_src = "> agent: claude\n\n>> Return [file: FileUrl] matching [pattern: Regex].\n"

    assert lsp_diagnostics_module.compute_diagnostics(codex_src, "codex.kedi") == []
    assert lsp_diagnostics_module.compute_diagnostics(claude_src, "claude.kedi") == []


def test_adapter_schema_format_diagnostics_cover_nested_type_expressions() -> None:
    supported_formats = frozenset({"email"})
    loop = TypeDef(
        name="Loop",
        fields=[TypeField(name="next", type_expr=TypeRef(name="Loop"))],
    )
    type_defs = {"Loop": loop}

    assert (
        lsp_capabilities_module._unsupported_type_formats(None, type_defs, supported_formats) == []
    )
    assert (
        lsp_capabilities_module._unsupported_type_formats(
            TypeLiteral(value="description"), type_defs, supported_formats
        )
        == []
    )
    assert (
        lsp_capabilities_module._unsupported_type_formats(
            TypePython(code="dynamic_type"), type_defs, supported_formats
        )
        == []
    )
    assert (
        lsp_capabilities_module._unsupported_type_formats(
            TypeRef(name="Missing"), type_defs, supported_formats
        )
        == []
    )
    assert (
        lsp_capabilities_module._unsupported_type_formats(
            TypeRef(name="Loop"), type_defs, supported_formats
        )
        == []
    )
    assert (
        lsp_capabilities_module._unsupported_type_formats(TypeExpr(), type_defs, supported_formats)
        == []
    )
    assert lsp_capabilities_module._unsupported_type_formats(
        TypeApply(name="list", args=[TypeRef(name="FileUrl")]),
        type_defs,
        supported_formats,
    ) == [("FileUrl", "uri")]
    assert lsp_capabilities_module._unsupported_type_formats(
        TypeUnion(left=TypeRef(name="Email"), right=TypeRef(name="Regex")),
        type_defs,
        supported_formats,
    ) == [("Regex", "regex")]

    diagnostics = lsp_capabilities_module._template_line_capability_diagnostics(
        capability_state_module._AdapterDiagnosticState(shortname="codex", kind="agent-harness"),
        TemplateLine(segments=[OutputSegment(name="file", type_expr=TypeRef(name="FileUrl"))]),
        type_defs,
    )
    assert diagnostics == []


def test_diagnostics_warn_when_adapter_lacks_tool_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_tool_registration=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_tool_registration=False),
    )
    src = "> agent: codex\n\n@lookup():\n  = ok\n\n> use: lookup\n"

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-ADAPTER-CAPABILITY"
    assert diag.severity == lsp.DiagnosticSeverity.Warning
    assert "agent tool registration" in diag.message
    assert diag.range.start.line == 5
    assert diag.range.start.character == len("> use: ")


def test_diagnostics_follow_composed_profile_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_tool_registration=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_tool_registration=False),
    )
    src = (
        "> agent: codex\n\n"
        "@lookup():\n"
        "    = ok\n\n"
        "> profile: inner:\n"
        "    > use: lookup\n\n"
        "> profile: outer:\n"
        "    > use: inner\n\n"
        "> use: outer\n"
    )

    diagnostics = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diagnostics) == 1
    assert diagnostics[0].code == "K-ADAPTER-CAPABILITY"
    assert "agent tool registration from this profile" in diagnostics[0].message

    cyclic = ProfileDefStmt(name="cyclic", use_targets=["cyclic"])
    assert (
        lsp_capabilities_module._profile_capability_usage(
            cyclic,
            profile_defs={"cyclic": cyclic},
            proc_names=set(),
        )
        == set()
    )
    explicit_tools = ProfileDefStmt(name="tools", tool_names=["lookup"])
    assert lsp_capabilities_module._profile_capability_usage(
        explicit_tools,
        profile_defs={},
        proc_names=set(),
    ) == {"tool_registration"}
    unknown = ProfileDefStmt(name="unknown", use_targets=["missing"])
    assert (
        lsp_capabilities_module._profile_capability_usage(
            unknown,
            profile_defs={},
            proc_names=set(),
        )
        == set()
    )


def test_diagnostics_warn_when_adapter_lacks_skill_tool_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_tool_registration=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_tool_registration=False),
    )
    src = "> agent: codex\n\n> skills: enabled\n"

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-ADAPTER-CAPABILITY"
    assert diag.severity == lsp.DiagnosticSeverity.Warning
    assert "skill tool registration" in diag.message
    assert diag.range.start.line == 2
    assert diag.range.start.character == len("> ")


def test_diagnostics_reject_legacy_use_skills_alias() -> None:
    diagnostics = lsp_diagnostics_module.compute_diagnostics("> use: skills\n", "example.kedi")

    diagnostic = next(item for item in diagnostics if item.code == "K-SKILLS-USE")
    assert diagnostic.severity == lsp.DiagnosticSeverity.Error
    assert "> skills: enabled" in diagnostic.message


@pytest.mark.parametrize(
    "source",
    [
        "@skills():\n    = done\n\n> use: skills\n",
        "> profile: skills:\n    > model: test\n\n> use: skills\n",
    ],
)
def test_diagnostics_preserve_user_defined_skills_use_targets(source: str) -> None:
    diagnostics = lsp_diagnostics_module.compute_diagnostics(source, "example.kedi")

    assert all(item.code != "K-SKILLS-USE" for item in diagnostics)


def test_legacy_skills_diagnostic_handles_ast_without_source_location() -> None:
    diagnostics = lsp_capabilities_module._use_capability_diagnostics(
        Program(),
        UseDirectiveStmt(target="skills"),
        capability_state_module._AdapterDiagnosticState(),
        {},
        {},
        set(),
    )

    assert diagnostics == []


def test_disabled_skills_do_not_require_tool_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_tool_registration=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_tool_registration=False),
    )

    assert (
        lsp_diagnostics_module.compute_diagnostics(
            "> agent: codex\n> skills: disabled\n", "main.kedi"
        )
        == []
    )


def test_profile_skills_participate_in_capability_analysis() -> None:
    enabled = ProfileDefStmt(
        name="enabled",
        skills_members=[ProfileSkillsEntry(enabled=True)],
    )
    disabled = ProfileDefStmt(
        name="disabled",
        skills_members=[ProfileSkillsEntry(enabled=False)],
    )

    assert lsp_capabilities_module._profile_capability_usage(
        enabled,
        profile_defs={},
        proc_names=set(),
    ) == {"tool_registration"}
    assert (
        lsp_capabilities_module._profile_capability_usage(
            disabled,
            profile_defs={},
            proc_names=set(),
        )
        == set()
    )


def test_codemode_directive_uses_dedicated_adapter_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_codemode=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_codemode=False),
    )

    diagnostics = lsp_diagnostics_module.compute_diagnostics(
        "> adapter: pydantic\n> codemode: enabled\n",
        "main.kedi",
    )
    assert len(diagnostics) == 1
    assert diagnostics[0].code == "K-ADAPTER-CODEMODE"
    assert "CodeMode tool execution" in diagnostics[0].message
    assert (
        lsp_diagnostics_module.compute_diagnostics(
            "> adapter: pydantic\n> codemode: disabled\n",
            "main.kedi",
        )
        == []
    )


def test_hooks_directive_uses_dedicated_adapter_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(),
    )

    diagnostics = lsp_diagnostics_module.compute_diagnostics(
        "> adapter: pydantic\n> hooks: enabled\n",
        "main.kedi",
    )
    assert len(diagnostics) == 1
    assert diagnostics[0].code == "K-ADAPTER-HOOKS"
    assert "agent lifecycle hooks" in diagnostics[0].message
    assert (
        lsp_diagnostics_module.compute_diagnostics(
            "> adapter: pydantic\n> hooks: disabled\n",
            "main.kedi",
        )
        == []
    )


def test_hooks_directive_validates_event_level_adapter_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(hooks=HookCapabilities.prompt_only()),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(hooks=HookCapabilities.prompt_only()),
    )

    supported = lsp_diagnostics_module.compute_diagnostics(
        "> adapter: pydantic\n> hooks:\n    user_prompt_submit: `handler`\n",
        "main.kedi",
    )
    assert supported == []

    diagnostics = lsp_diagnostics_module.compute_diagnostics(
        "> adapter: pydantic\n> hooks:\n    pre_tool_use: `handler`\n",
        "main.kedi",
    )
    assert len(diagnostics) == 1
    assert diagnostics[0].code == "K-ADAPTER-HOOKS"
    assert "pre_tool_use" in diagnostics[0].message

    cleared = lsp_diagnostics_module.compute_diagnostics(
        "> hooks:\n    pre_tool_use: `handler`\n    pre_tool_use: `[]`\n> adapter: pydantic\n",
        "main.kedi",
    )
    assert cleared == []


def test_profile_hook_members_use_source_order_and_event_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(hooks=HookCapabilities.prompt_only()),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(hooks=HookCapabilities.prompt_only()),
    )
    source = """
> profile: guarded:
    > adapter: pydantic
    > hooks:
        pre_tool_use: `handler`
> use: guarded
"""
    diagnostics = lsp_diagnostics_module.compute_diagnostics(source, "main.kedi")
    assert len(diagnostics) == 2
    assert all(diagnostic.code == "K-ADAPTER-HOOKS" for diagnostic in diagnostics)
    assert all("pre_tool_use" in diagnostic.message for diagnostic in diagnostics)


def test_hook_capability_state_merge_tracks_clears_and_unknown_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outer = capability_state_module._AdapterDiagnosticState(
        hook_events=frozenset({"pre_tool_use"}),
        cleared_hook_events=frozenset({"post_tool_use"}),
    )
    inner = capability_state_module._AdapterDiagnosticState(
        hooks_enabled=True,
        hook_events=frozenset({"post_tool_use"}),
        cleared_hook_events=frozenset({"pre_tool_use"}),
    )
    merged = capability_state_module._merge_adapter_state(outer, inner)
    assert merged.hook_events == frozenset({"post_tool_use"})
    assert merged.cleared_hook_events == frozenset({"pre_tool_use"})
    assert capability_state_module._hook_event_changes([SettingsField(name="unknown")]) == (
        frozenset(),
        frozenset(),
    )

    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(),
    )
    monkeypatch.setattr(
        lsp_capabilities_module,
        "_unsupported_capability_diagnostics",
        lambda *args, **kwargs: [],
    )
    state = capability_state_module._AdapterDiagnosticState(
        shortname="unknown",
        kind=None,
        hooks_loc=Span(0, 1, 1, 1, 1, 2, "main.kedi"),
        hooks_enabled=True,
        hook_events=frozenset({"pre_tool_use"}),
    )
    assert lsp_capabilities_module._hooks_capability_diagnostics(state) == []


def test_profile_hooks_participate_in_capability_analysis() -> None:
    enabled = ProfileDefStmt(
        name="enabled",
        hooks_members=[ProfileHooksEntry(enabled=True)],
    )
    disabled = ProfileDefStmt(
        name="disabled",
        hooks_members=[ProfileHooksEntry(enabled=False)],
    )

    assert lsp_capabilities_module._profile_capability_usage(
        enabled,
        profile_defs={},
        proc_names=set(),
    ) == {"hooks"}
    assert (
        lsp_capabilities_module._profile_capability_usage(
            disabled,
            profile_defs={},
            proc_names=set(),
        )
        == set()
    )


def test_profile_codemode_participates_in_capability_analysis() -> None:
    enabled = ProfileDefStmt(
        name="enabled",
        codemode_members=[ProfileCodeModeEntry(enabled=True)],
    )
    disabled = ProfileDefStmt(
        name="disabled",
        codemode_members=[ProfileCodeModeEntry(enabled=False)],
    )

    assert lsp_capabilities_module._profile_capability_usage(
        enabled,
        profile_defs={},
        proc_names=set(),
    ) == {"codemode"}
    assert (
        lsp_capabilities_module._profile_capability_usage(
            disabled,
            profile_defs={},
            proc_names=set(),
        )
        == set()
    )


def test_profile_codemode_source_reports_direct_and_composed_capability_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_codemode=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_codemode=False),
    )
    source = """
> profile: coded:
    > adapter: pydantic
    > codemode:
        max_nested_calls: 3
> use: coded
"""

    diagnostics = lsp_diagnostics_module.compute_diagnostics(source, "main.kedi")

    assert [item.code for item in diagnostics].count("K-ADAPTER-CODEMODE") == 2
    assert {item.range.start.line for item in diagnostics} == {3, 5}

    disabled = """
> profile: direct:
    > adapter: pydantic
    > codemode: disabled
"""
    assert lsp_diagnostics_module.compute_diagnostics(disabled, "main.kedi") == []


def test_diagnostics_warn_when_adapter_lacks_mcp_support() -> None:
    src = "> agent: codex\n\n> mcp:\n    command: fs-mcp\n"

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-ADAPTER-CAPABILITY"
    assert diag.severity == lsp.DiagnosticSeverity.Warning
    assert "MCP server directives" in diag.message
    assert diag.range.start.line == 2
    assert diag.range.start.character == 2


def test_diagnostics_warn_when_adapter_cannot_apply_native_approval_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_native_approvals=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_native_approvals=False),
    )
    src = "> adapter: pydantic\n> approval: deny\n"

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-ADAPTER-NATIVE-APPROVAL"
    assert diag.severity == lsp.DiagnosticSeverity.Warning
    assert "builtin or MCP tools" in diag.message
    assert "Kedi-registered tools remain protected" in diag.message
    assert diag.range.start.line == 1
    assert diag.range.start.character == len("> approval: ")


def test_diagnostics_track_approval_policy_across_later_adapter_and_profile_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_native_approvals=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_native_approvals=False),
    )
    src = (
        "> approval: allow\n"
        "> adapter: pydantic\n\n"
        "> profile: guarded:\n"
        "    > approval: deny\n\n"
        "> use: guarded\n"
    )

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 2
    assert {diag.code for diag in diags} == {"K-ADAPTER-NATIVE-APPROVAL"}
    assert {(diag.range.start.line, diag.range.start.character) for diag in diags} == {
        (0, len("> approval: ")),
        (4, len("    > approval: ")),
    }


def test_native_approval_warning_targets_an_inline_handler_value() -> None:
    src = "> agent: acp\n> approval: `approval_handler`\n"

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-ADAPTER-NATIVE-APPROVAL"
    assert diag.range.start.line == 1
    assert diag.range.start.character == len("> approval: ")
    assert diag.range.end.character == len("> approval: `approval_handler`")


def test_diagnostics_warn_for_acp_unsupported_capabilities_from_registry() -> None:
    src = """
> agent: acp
> agent:
    acp: `["vsh", "run", "--acp"]`

@lookup():
  = ok

> use: lookup
> mcp:
    command: fs-mcp

>> Capital is [capital].
""".lstrip()

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    messages = [diag.message for diag in diags]
    assert len(diags) == 3
    assert any("agent tool registration" in message for message in messages)
    assert any("MCP server directives" in message for message in messages)
    assert any("structured template output fields" in message for message in messages)
    assert sorted(diag.severity for diag in diags) == [
        lsp.DiagnosticSeverity.Error,
        lsp.DiagnosticSeverity.Warning,
        lsp.DiagnosticSeverity.Warning,
    ]


def test_diagnostics_warn_for_nested_scoped_unsupported_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(
            supports_structured_output=False,
            supports_tool_registration=False,
            supports_mcp=False,
        ),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(
            supports_structured_output=False,
            supports_tool_registration=False,
            supports_mcp=False,
        ),
    )
    src = """
> profile: harnessed:
    > agent: codex
    > agent: codex
    > mcp:
        command: harness-mcp

> profile: blocked:
    > adapter: pydantic
    > adapter: pydantic
    > mcp:
        command: profile-mcp
    > use: listed_tool

> profile: mcp_only:
    > adapter: pydantic
    > mcp:
        command: mcp-only

> profile: tools_only:
    > adapter: pydantic
    > use: listed_tool

> agent: `agent_name`
> agent: codex

@listed_tool():
  = ok

@outer():
  > agent: `agent_name`
  > mcp:
      command: local-mcp
  > use:
      listed_tool

  @inner():
    >> Inner [value].
    = <value>

  >> Outer [result].
  = <result>

> adapter: `adapter_name`
> adapter: pydantic
> use: missing_profile
> use: blocked
> use: mcp_only
> use: tools_only
""".lstrip()

    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    messages = [diag.message for diag in diags]
    assert any("MCP server directives" in message for message in messages)
    assert any("agent tool registration" in message for message in messages)
    assert any("structured template output fields" in message for message in messages)
    assert any(diag.severity == lsp.DiagnosticSeverity.Error for diag in diags)
    assert any(diag.severity == lsp.DiagnosticSeverity.Warning for diag in diags)
    assert any(diag.range.start.line == 3 and diag.range.start.character == 6 for diag in diags)
    assert any(diag.range.start.line == 9 and diag.range.start.character == 6 for diag in diags)
    assert any(diag.range.start.line == 33 and diag.range.start.character == 6 for diag in diags)
    assert any(diag.range.start.line == 36 for diag in diags)


@pytest.mark.parametrize(
    "wrapper",
    [
        "> if: `True`:\n{body}",
        "> if: `False`:\n  > show: skipped\n> else:\n{body}",
        "> loop [item]: `range(1)`:\n{body}",
        "> loop: `False`:\n{body}",
        "> loop [item]: `range(1)`:\n  > show: <item>\n> map:\n{body}",
    ],
)
def test_codemode_preload_warning_in_top_level_control_flow(wrapper) -> None:
    body = "  > codemode:\n    preload_tools:\n" + "".join(
        f"      tool{index}\n" for index in range(6)
    )
    source = wrapper.format(body=body)
    diagnostics = lsp_diagnostics_module.compute_diagnostics(source, "main.kedi")
    assert len(diagnostics) == 1
    assert diagnostics[0].code == "kedi.codemode.excessive_preload"
    assert source.splitlines()[diagnostics[0].range.start.line].strip() == "preload_tools:"
    assert (
        lsp_diagnostics_module.compute_diagnostics(
            source, "main.kedi", codemode_preload_warning_threshold=6
        )
        == []
    )


def test_codemode_preload_warning_counts_unique_static_names_and_is_configurable() -> None:
    five = """
> codemode:
    preload_tools:
        one
        two
        three
        four
        five
        five
""".lstrip()
    assert lsp_diagnostics_module.compute_diagnostics(five, "main.kedi") == []

    six = five.replace("        five\n        five\n", "        five\n        six\n")
    diagnostics = lsp_diagnostics_module.compute_diagnostics(six, "main.kedi")
    assert len(diagnostics) == 1
    assert diagnostics[0].code == "kedi.codemode.excessive_preload"
    assert diagnostics[0].severity == lsp.DiagnosticSeverity.Warning
    assert "enlarge context" in diagnostics[0].message
    assert (
        lsp_diagnostics_module.compute_diagnostics(
            six,
            "main.kedi",
            codemode_preload_warning_threshold=6,
        )
        == []
    )

    dynamic = "> codemode:\n    preload_tools: `configured_tools`\n"
    assert lsp_diagnostics_module.compute_diagnostics(dynamic, "main.kedi") == []

    duplicate_span = Span(0, 10, 1, 1, 1, 11, "main.kedi")
    duplicate_field = SettingsField(
        name="preload_tools",
        plain_values=["one", "two", "three", "four", "five", "six"],
        loc=duplicate_span,
    )
    duplicate_directive = kedi_ast.CodeModeDirectiveStmt(fields=[duplicate_field])
    duplicate_program = Program(ordered_toplevel=[duplicate_directive, duplicate_directive])
    assert (
        len(
            lsp_diagnostics_module._codemode_preload_diagnostics(
                duplicate_program,
                threshold=5,
            )
        )
        == 1
    )


def test_adapter_capability_diagnostic_helpers_cover_defensive_edges() -> None:
    profile = kedi_ast.ProfileDefStmt(
        agent_members=[
            kedi_ast.ProfileAgentEntry(plain_value="codex", loc=Span(0, 1, 1, 1, 1, 2)),
            kedi_ast.ProfileAgentEntry(plain_value="codex", loc=Span(1, 2, 2, 1, 2, 2)),
        ],
        adapter_members=[
            kedi_ast.ProfileAdapterEntry(plain_value="pydantic", loc=Span(2, 3, 3, 1, 3, 2)),
            kedi_ast.ProfileAdapterEntry(plain_value="pydantic", loc=Span(3, 4, 4, 1, 4, 2)),
        ],
    )
    assert capability_state_module._profile_adapter_state(profile).shortname == "pydantic"

    partial_profile = kedi_ast.ProfileDefStmt(
        agent_members=[
            kedi_ast.ProfileAgentEntry(plain_value="codex"),
            kedi_ast.ProfileAgentEntry(plain_value="pydantic", loc=Span(4, 5, 5, 1, 5, 2)),
        ],
        adapter_members=[
            kedi_ast.ProfileAdapterEntry(plain_value="pydantic"),
            kedi_ast.ProfileAdapterEntry(plain_value=None, loc=Span(5, 6, 6, 1, 6, 2)),
        ],
        approval_members=[kedi_ast.ProfileApprovalEntry(plain_value="deny")],
    )
    # > agent: takes a framework (#172); the later dynamic > adapter: selects direct mode.
    partial_state = capability_state_module._profile_adapter_state(partial_profile)
    assert (partial_state.shortname, partial_state.mode) == ("pydantic", "direct")
    assert capability_state_module._adapter_state_from_plain_value(None, "agent") is None
    assert capability_state_module._adapter_state_from_plain_value("claude", "adapter") is None
    assert capability_state_module._adapter_state_from_plain_value("pydantic", "agent") is not None

    state = capability_state_module._AdapterDiagnosticState(shortname="codex", kind="agent-harness")
    assert (
        capability_state_module._merge_adapter_state(
            state, capability_state_module._AdapterDiagnosticState()
        )
        == state
    )
    assert (
        lsp_capabilities_module._use_capability_diagnostics(
            Program(),
            kedi_ast.UseDirectiveStmt(),
            state,
            {},
            {},
            set(),
        )
        == []
    )
    assert lsp_symbols_module._directive_keyword_span(Program(), None, "mcp") is None
    assert (
        lsp_symbols_module._directive_keyword_span(
            Program(),
            Span(0, 1, 1, 1, 1, 2),
            "mcp",
        )
        is None
    )
    assert (
        lsp_symbols_module._directive_keyword_span(
            Program(source_text="> model: pydantic\n"),
            Span(0, 17, 1, 1, 1, 18),
            "mcp",
        )
        is None
    )


def test_native_approval_diagnostic_helpers_cover_suppression_and_value_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "> approval: deny   \n"
    loc = Span(
        start_byte=0,
        end_byte=len(source.encode("utf-8")),
        start_line=1,
        start_col=1,
        end_line=1,
        end_col=len(source),
        source_path="example.kedi",
    )
    prog = Program(source_text=source)
    state = capability_state_module._AdapterDiagnosticState(
        shortname="pydantic",
        kind="agent-framework",
        approval_loc=loc,
    )

    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_native_approvals=False),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_native_approvals=False),
    )
    warned_spans: set[tuple[str | None, int, int]] = set()
    diagnostics = lsp_capabilities_module._native_approval_capability_diagnostics(
        prog, state, warned_spans
    )
    assert len(diagnostics) == 1
    assert diagnostics[0].range.end.character == len("> approval: deny")
    assert (
        lsp_capabilities_module._native_approval_capability_diagnostics(prog, state, warned_spans)
        == []
    )

    monkeypatch.setattr(
        lsp_capabilities_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_native_approvals=True),
    )
    monkeypatch.setattr(
        capability_state_module,
        "adapter_capabilities",
        lambda _name: AdapterCapabilities(supports_native_approvals=True),
    )
    assert lsp_capabilities_module._native_approval_capability_diagnostics(prog, state, set()) == []

    assert lsp_symbols_module._directive_value_span(Program(), loc) is None
    assert (
        lsp_symbols_module._directive_value_span(Program(source_text="> approval deny\n"), loc)
        is None
    )
    assert (
        lsp_symbols_module._directive_value_span(Program(source_text="> approval:   \n"), loc)
        is None
    )


def test_diagnostics_warn_of_a_setting_no_selectable_adapter_declares() -> None:
    src = "> settings:\n    imaginary: true\n"
    diags = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-SETTING-KEY"
    assert diag.severity == lsp.DiagnosticSeverity.Warning
    assert "'imaginary' is not a Kedi setting, so the adapter must declare it" in diag.message
    assert diag.range.start.line == 1
    # An imported package's adapter or a JSON-RPC bridge may declare it: no warning.
    for head in ("> import: kedi_test_missing\n", "> agent: rpc:\n    command: node b.mjs\n"):
        found = lsp_diagnostics_module.compute_diagnostics(head + src, "example.kedi")
        assert not [d for d in found if d.code == "K-SETTING-KEY"]


def test_diagnostics_accept_module_import_export_syntax(tmp_path):
    profiles = tmp_path / "profiles.kedi"
    profiles.write_text("> export:\n  xd\n", encoding="utf-8")
    main = tmp_path / "main.kedi"
    src = "> import: profiles\n\n> export:\n  xd\n  get_proc\n"
    main.write_text(src, encoding="utf-8")
    assert lsp_diagnostics_module.compute_diagnostics(src, str(main)) == []


def test_diagnostics_accept_selective_submodule_import(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    (package / "profiles.kedi").write_text(
        "@get_profile() -> str:\n  = ok\n> export:\n  get_profile\n",
        encoding="utf-8",
    )
    main = tmp_path / "main.kedi"
    src = "> import: package/profiles:\n  get_profile\n\n= <get_profile()>\n"
    main.write_text(src, encoding="utf-8")

    assert lsp_diagnostics_module.compute_diagnostics(src, str(main)) == []


def test_diagnostics_report_unexported_selective_import_name(tmp_path):
    module = tmp_path / "profiles.kedi"
    module.write_text("[visible: str] = yes\n> export:\n  visible\n", encoding="utf-8")
    main = tmp_path / "main.kedi"
    src = "> import: profiles:\n  missing\n\n= ok\n"
    main.write_text(src, encoding="utf-8")

    diagnostics = lsp_diagnostics_module.compute_diagnostics(src, str(main))

    assert len(diagnostics) == 1
    assert diagnostics[0].code == "K-IMPORT-NAME"
    assert diagnostics[0].range.start.line == 1
    assert diagnostics[0].message == "module 'profiles' does not export 'missing'"


def test_diagnostics_limit_recovered_parse_errors_to_the_faulting_line() -> None:
    src = (
        "> import: profiles (module fixture)\n> profile: local:\n    > model: openai:gpt-4o-mini\n"
    )

    diagnostics = lsp_diagnostics_module.compute_diagnostics(src, "example.kedi")

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.code == "K-PARSE"
    assert diagnostic.message == "unexpected syntax"
    assert diagnostic.range.start.line == 0
    assert diagnostic.range.end.line == 0
    assert diagnostic.range.start.character == 19
    assert diagnostic.range.end.character == 35


def test_diagnostics_report_missing_imported_module(tmp_path):
    main = tmp_path / "main.kedi"
    src = "> import: profiles\n\n= ok\n"
    main.write_text(src, encoding="utf-8")

    diags = lsp_diagnostics_module.compute_diagnostics(src, str(main))

    assert len(diags) == 1
    diag = diags[0]
    assert diag.code == "K-IMPORT-NOT-FOUND"
    assert "profiles" in diag.message
    assert diag.range.start.line == 0


def test_diagnostics_report_corrupt_installed_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "kedi-home" / "registry" / "profiles"
    package.mkdir(parents=True)
    (package / "package.kedi").write_text("# invalid manifest\n", encoding="utf-8")
    main = tmp_path / "main.kedi"
    source = "> import: profiles\n"
    main.write_text(source, encoding="utf-8")
    monkeypatch.setenv("KEDI_HOME", str(tmp_path / "kedi-home"))

    diagnostics = lsp_diagnostics_module.compute_diagnostics(source, str(main))

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.code == "K-IMPORT-CORRUPT"
    assert "invalid package manifest" in diagnostic.message


def test_diagnostics_accept_internal_registry_import(tmp_path):
    main = tmp_path / "main.kedi"
    src = "> import: this\n\n= ok\n"
    main.write_text(src, encoding="utf-8")

    assert lsp_diagnostics_module.compute_diagnostics(src, str(main)) == []


@pytest.mark.parametrize(
    "source",
    [
        "> mcp:\n    transport http\n",
        "> settings:\n    temperature 0.2\n",
    ],
)
def test_diagnostics_handle_incomplete_directive_fields(source: str) -> None:
    diagnostics = lsp_diagnostics_module.compute_diagnostics(source, "example.kedi")

    assert diagnostics
    assert all(diagnostic.code == "K-PARSE" for diagnostic in diagnostics)


def test_diagnostics_report_invalid_template_escape() -> None:
    # `=` is plain text (#340); a backslash before a character that cannot be escaped is not.
    assert lsp_diagnostics_module.compute_diagnostics(">> value=a [result]\n", "example.kedi") == []
    diagnostics = lsp_diagnostics_module.compute_diagnostics(
        ">> value\\qa [result]\n", "example.kedi"
    )

    assert len(diagnostics) == 1
    assert diagnostics[0].code == "K-TEXT-ESCAPE"


def test_missing_import_diagnostics_ignore_corrupt_import_without_a_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = Program()
    program.imports = [SimpleNamespace(module="broken", loc=None, name_locs={}, names=[])]
    monkeypatch.setattr(
        lsp_diagnostics_module, "import_resolution_error", lambda *_args: "invalid package"
    )

    assert lsp_diagnostics_module._missing_import_diagnostics(program) == []


def test_assignment_diagnostics_require_a_visible_binding() -> None:
    valid = "[count: int] = `0`\n> if: `True`:\n  [count] := `1`\n"
    unknown = "> if: `True`:\n  [missing] := value\n"

    assert lsp_diagnostics_module.compute_diagnostics(valid, "valid.kedi") == []
    diagnostics = lsp_diagnostics_module.compute_diagnostics(unknown, "unknown.kedi")

    assert [diagnostic.code for diagnostic in diagnostics] == ["K-ASSIGN-UNKNOWN"]
    assert "missing" in diagnostics[0].message


def test_assignment_diagnostics_cover_reserved_missing_span_and_imported_values(
    tmp_path: Path,
) -> None:
    from kedi.lang.ast import AssignmentStmt, Program

    reserved = lsp_diagnostics_module.compute_diagnostics(
        "[args] := value\n", str(tmp_path / "reserved.kedi")
    )
    assert [diagnostic.code for diagnostic in reserved] == ["K-ASSIGN-RESERVED"]

    assert (
        lsp_diagnostics_module._assignment_diagnostics(
            Program(toplevel_body=[AssignmentStmt(name="missing", loc=None)])
        )
        == []
    )

    module = tmp_path / "values.kedi"
    module.write_text("> export:\n  value\n\n[value] = original\n", encoding="utf-8")
    main = tmp_path / "main.kedi"
    source = "> import: values:\n  value\n\n[value] := replacement\n"
    main.write_text(source, encoding="utf-8")
    assert lsp_diagnostics_module.compute_diagnostics(source, str(main)) == []
