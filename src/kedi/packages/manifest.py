"""Loading and validation helpers for ``package.kedi`` manifests."""

from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

from kedi.lang import PackageAdapterDecl, PackageMetadata, PackageModelDecl, parse_program
from kedi.source_loading import load_kedi_source_bundle

PACKAGE_MANIFEST_NAME = "package.kedi"
_PACKAGE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_PYTHON_REQUIREMENT_RE = re.compile(r"python@(\d+)\.(\d+)(?:-(\d+)\.(\d+))?$")
_ADAPTER_CLASS_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*"
)
PACKAGE_ADAPTER_KINDS = frozenset({"agent", "adapter"})
PACKAGE_ENVIRONMENT_KINDS = frozenset({"uv"})
RESERVED_ADAPTER_SHORTNAMES = frozenset({"dspy"})
"""Shortnames no package may declare, besides the built-in adapters'."""

RESERVED_MODEL_PREFIXES = frozenset(
    {
        # Kedi's own model prefixes.
        "codex", "typesafe", "laya", "laya_mlx",
        # Providers Pydantic AI and LangChain resolve. Fixed here, not read from the installed
        # frameworks, so the registry's rule does not change with their versions.
        "alibaba", "anthropic", "anthropic_bedrock", "azure", "azure_ai", "azure_openai",
        "baseten", "bedrock", "bedrock_converse", "bedrock_mantle", "bedrock_mantle_anthropic",
        "bedrock_mantle_openai", "cerebras", "cloudflare_decisions", "cohere", "crusoe",
        "deepseek", "elevenlabs", "fireworks", "gateway", "github", "github_copilot", "google",
        "google_anthropic_vertex", "google_cloud", "google_decisions", "google_genai", "google_gla",
        "google_vertexai", "groq", "heroku", "huggingface", "ibm", "langsmith", "litellm", "meta",
        "mistral", "mistralai",
        "moonshotai", "nebius", "nvidia", "ollama", "openai", "openai_chat", "openai_chatgpt",
        "openai_codex", "openai_decisions", "openai_responses", "openrouter", "ovhcloud",
        "perplexity", "sambanova", "sentence_transformers", "snowflake", "system_one", "test",
        "together", "upstage", "vercel", "vllm", "voyageai", "xai", "zai",
    }
)  # fmt: skip
"""Model prefixes no package may declare: Kedi's and the frameworks' own providers."""


def validate_package_name(package_name: str) -> str:
    """Return one canonical Kedi package name or raise a clear input error."""
    if not _PACKAGE_NAME_RE.fullmatch(package_name):
        raise ValueError(
            "Kedi package names must use lowercase letters, digits, and underscores, "
            "and must start with a letter"
        )
    return package_name


def parse_python_requirement(requirement: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Parse Kedi's closed Python version range syntax."""
    match = _PYTHON_REQUIREMENT_RE.fullmatch(requirement)
    if match is None:
        raise ValueError(
            "package python must be python@MAJOR.MINOR or python@MAJOR.MINOR-MAJOR.MINOR"
        )

    lower = (int(match.group(1)), int(match.group(2)))
    upper = (int(match.group(3)), int(match.group(4))) if match.group(3) is not None else lower
    if upper < lower:
        raise ValueError("package Python version range must end at or after its start")
    return lower, upper


def validate_package_metadata(
    metadata: PackageMetadata,
    *,
    enforce_python_compatibility: bool = False,
    python_version: tuple[int, int] | None = None,
    allow_direct_urls: bool = True,
) -> None:
    """Validate metadata that tree-sitter syntax alone cannot prove.

    Parse dependency declarations eagerly so invalid package data never reaches
    the installer. Reading a manifest does not install its dependencies.
    """
    validate_package_name(metadata.name)

    if metadata.version is not None:
        try:
            Version(metadata.version)
        except InvalidVersion as exc:
            raise ValueError(f"invalid package version {metadata.version!r}") from exc

    for adapter in metadata.adapters.values():
        validate_package_adapter(adapter)
    for model in metadata.models.values():
        validate_package_model(model)
    projects = {
        adapter.environment_project
        for adapter in metadata.adapters.values()
        if adapter.environment == "uv"
    }
    if len(projects) > 1:
        raise ValueError(
            f"Kedi package {metadata.name!r}: its adapters share one environment, so those with "
            "environment: uv name the same environment_project, or none"
        )
    for dependency in metadata.python_dependencies:
        try:
            requirement = Requirement(dependency)
        except InvalidRequirement as exc:
            raise ValueError(f"invalid Python dependency {dependency!r}") from exc
        if requirement.url is not None and not allow_direct_urls:
            raise ValueError(f"Python dependency {dependency!r} uses a direct URL")

    listed: set[str] = set()
    for dependency in metadata.kedi_dependencies:
        requirement = parse_kedi_requirement(dependency)
        if requirement.name == metadata.name:
            raise ValueError(f"Kedi package {metadata.name!r} lists itself in kedi_dependencies")
        if requirement.name in listed:
            raise ValueError(f"Kedi dependency {requirement.name!r} is listed more than once")
        listed.add(requirement.name)

    if metadata.python_requirement is None:
        return

    lower, upper = parse_python_requirement(metadata.python_requirement)
    if not enforce_python_compatibility:
        return

    current = python_version or sys.version_info[:2]
    if not lower <= current <= upper:
        raise ValueError(
            "Kedi package requires Python "
            f"{metadata.python_requirement.removeprefix('python@')}, but the installer runs "
            f"on Python {current[0]}.{current[1]}"
        )


def parse_kedi_requirement(dependency: str) -> Requirement:
    """One ``kedi_dependencies`` entry: a Kedi package name, optionally with a PEP 440
    specifier, such as ``pi>=0.1``. Kedi resolves it through the registry."""
    try:
        requirement = Requirement(dependency)
    except InvalidRequirement as exc:
        raise ValueError(
            f"invalid Kedi dependency {dependency!r}: write a package name, optionally with a "
            "version specifier, such as pi>=0.1"
        ) from exc
    if requirement.url is not None or requirement.extras or requirement.marker is not None:
        raise ValueError(
            f"Kedi dependency {dependency!r}: only a package name and a version specifier are "
            "allowed; Kedi resolves dependencies through the registry"
        )
    try:
        validate_package_name(requirement.name)
    except ValueError as exc:
        raise ValueError(f"Kedi dependency {dependency!r}: {exc}") from exc
    return requirement


def validate_package_model(model: PackageModelDecl) -> None:
    """Validate one ``models:`` entry without importing or running anything."""
    from kedi.agent_adapter.registry import known_adapter_shortnames

    prefix = model.prefix
    if not _PACKAGE_NAME_RE.fullmatch(prefix):
        raise ValueError(
            f"package model {prefix!r}: a prefix uses lowercase letters, digits, and "
            "underscores, and starts with a letter"
        )
    if prefix in RESERVED_MODEL_PREFIXES or prefix in known_adapter_shortnames():
        raise ValueError(
            f"package model {prefix!r}: the prefix belongs to Kedi or to a model provider the "
            "framework adapters already resolve"
        )
    if not model.classes:
        raise ValueError(
            f"package model {prefix!r} names no model class: add pydantic: or langchain:"
        )
    for adapter, class_path in model.classes.items():
        if not _ADAPTER_CLASS_RE.fullmatch(class_path):
            raise ValueError(
                f"package model {prefix!r}: {adapter} must be module:Class, such as "
                "kedi_fal:FalModel"
            )


def validate_package_adapter(adapter: PackageAdapterDecl) -> None:
    """Validate one ``adapters:`` entry without importing or running anything."""
    from kedi.agent_adapter.registry import known_adapter_shortnames

    name = adapter.name
    if not _PACKAGE_NAME_RE.fullmatch(name):
        raise ValueError(
            f"package adapter {name!r}: a shortname uses lowercase letters, digits, and "
            "underscores, and starts with a letter"
        )
    if name in known_adapter_shortnames() or name in RESERVED_ADAPTER_SHORTNAMES:
        raise ValueError(f"package adapter {name!r}: the shortname belongs to a built-in adapter")
    if adapter.kind not in PACKAGE_ADAPTER_KINDS:
        raise ValueError(
            f"package adapter {name!r}: kind must be agent (an agent harness) or adapter "
            "(an agent framework)"
        )
    if (adapter.class_path is None) == (adapter.command is None):
        raise ValueError(
            f"package adapter {name!r} needs exactly one of class (a Python adapter class, "
            "module:Class) or command (a JSON-RPC bridge to launch)"
        )
    if adapter.class_path is not None and not _ADAPTER_CLASS_RE.fullmatch(adapter.class_path):
        raise ValueError(
            f"package adapter {name!r}: class must be module:Class, such as kedi_pi:PiAdapter"
        )
    if adapter.environment is not None:
        if adapter.environment not in PACKAGE_ENVIRONMENT_KINDS:
            raise ValueError(
                f"package adapter {name!r}: environment must be uv (an environment of the "
                f"package's own, from the uv project in its source), not {adapter.environment!r}"
            )
        if adapter.command is None:
            raise ValueError(
                f"package adapter {name!r}: environment: uv runs a command; a class runs in "
                "Kedi's own interpreter"
            )
    if adapter.environment_project is not None:
        if adapter.environment != "uv":
            raise ValueError(
                f"package adapter {name!r}: environment_project names the project of an "
                "environment: uv"
            )
        from kedi.packages.environment import parse_environment_project

        try:
            parse_environment_project(adapter.environment_project)
        except ValueError as exc:
            raise ValueError(f"package adapter {name!r}: {exc}") from exc
    if adapter.command is not None:
        try:
            parts = shlex.split(adapter.command)
        except ValueError as exc:
            raise ValueError(f"package adapter {name!r}: command cannot be split: {exc}") from exc
        if not parts or not parts[0]:
            raise ValueError(f"package adapter {name!r}: command names no program")


def load_package_manifest(path: Path) -> PackageMetadata:
    """Load a package manifest and return its metadata.

    A manifest is declarative only: it must contain exactly one ``> package:``
    directive and no executable Kedi statements.
    """
    manifest_path = path.resolve()
    if manifest_path.name != PACKAGE_MANIFEST_NAME:
        raise ValueError(f"Kedi package manifest must be named {PACKAGE_MANIFEST_NAME!r}")
    bundle = load_kedi_source_bundle(manifest_path, include_val=False, include_cache=False)
    program = parse_program(
        bundle.text,
        source_path=str(manifest_path),
        source_map=bundle.source_map,
    )
    if program.package is None:
        raise ValueError(f"{manifest_path} does not define a package")
    if (
        program.imports
        or program.exports
        or program.procedures
        or program.type_defs
        or program.ordered_toplevel
    ):
        raise ValueError(f"{manifest_path} must contain package metadata only")
    validate_package_metadata(program.package)
    return program.package
