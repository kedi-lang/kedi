"""Packages publish models: `> import: fal`, then `> model: fal/<endpoint>`.

The package here is installed into a temporary registry. Its manifest names the fake model
classes of tests/fixtures/kedi_fake_models.py, which answer with the model name they were built
with and the ``image_size`` setting they received.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.lang import compile_program, parse_program
from kedi.lsp.features.diagnostics import compute_diagnostics
from kedi.packages.modules import clear_installed_module_cache
from kedi.packages.registry import install_package

FIXTURES = Path(__file__).parent / "fixtures"
PROMPT = "[reply] << Hi.\n= <reply>\n"
BOTH = (
    "    fal:\n"
    "      pydantic: kedi_fake_models:EchoModel\n"
    "      langchain: kedi_fake_models:EchoChatModel\n"
)


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "kedi-home"
    monkeypatch.setenv("KEDI_HOME", str(home))
    monkeypatch.syspath_prepend(str(FIXTURES))
    clear_installed_module_cache()
    yield home
    clear_installed_module_cache()


def install(tmp_path: Path, name: str, models: str) -> Path:
    root = tmp_path / "packages" / name
    source = root / "src" / name
    source.mkdir(parents=True)
    (source / "main.kedi").write_text(f"# The {name} package.\n", encoding="utf-8")
    manifest = root / "package.kedi"
    manifest.write_text(
        f"> package: {name}:\n  source: src/{name}\n  models:\n{models}", encoding="utf-8"
    )
    install_package(manifest)
    clear_installed_module_cache()
    return root


def run(source: str, *, path: Path | None = None, adapter: Any = None) -> Any:
    program = parse_program(source, source_path=str(path) if path else None)
    runtime = compile_program(program, adapter=adapter)
    try:
        return runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_the_package_class_serves_the_selected_adapter(
    registry: Path, tmp_path: Path, adapter: str
) -> None:
    install(tmp_path, "fal", BOTH)
    head = f"> import: fal\n> adapter: {adapter}\n> model: fal/fal-ai/flux/schnell\n"
    assert run(head + PROMPT) == f"{adapter}:fal-ai/flux/schnell:None"
    # A setting the class declares in kedi_settings reaches the model.
    settings = "> settings:\n  image_size: square\n"
    assert run(head + settings + PROMPT) == f"{adapter}:fal-ai/flux/schnell:square"


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_a_package_model_serves_agent_mode_too(
    registry: Path, tmp_path: Path, adapter: str
) -> None:
    install(tmp_path, "fal", BOTH)
    head = f"> import: fal\n> agent: {adapter}\n> model: fal/fal-ai/flux/schnell\n"
    assert run(head + PROMPT) == f"{adapter}:fal-ai/flux/schnell:None"


@pytest.mark.parametrize("adapter", [PydanticAdapter, LangChainAdapter])
def test_the_runtime_adapter_serves_a_package_model(
    registry: Path, tmp_path: Path, adapter: type
) -> None:
    install(tmp_path, "fal", BOTH)
    reply = run("> import: fal\n> model: fal/flux\n" + PROMPT, adapter=adapter())
    assert reply.endswith(":flux:None")


def test_a_setting_the_class_does_not_declare_is_refused(registry: Path, tmp_path: Path) -> None:
    install(tmp_path, "fal", BOTH)
    with pytest.raises(Exception, match="does not take the settings guidance"):
        run(
            "> import: fal\n> adapter: pydantic\n> model: fal/x\n> settings:\n  guidance: 3\n"
            + PROMPT
        )


def test_an_adapter_the_package_names_no_class_for_is_refused(
    registry: Path, tmp_path: Path
) -> None:
    install(tmp_path, "fal", "    fal:\n      pydantic: kedi_fake_models:EchoModel\n")
    with pytest.raises(Exception, match="package 'fal' has no langchain model for fal/"):
        run("> import: fal\n> adapter: langchain\n> model: fal/x\n" + PROMPT)
    with pytest.raises(Exception, match="package 'fal' has no codex model for fal/"):
        run("> import: fal\n> agent: codex\n> model: fal/x\n" + PROMPT)


def test_an_inner_model_replaces_the_package_model() -> None:
    from kedi.agent_profile import AgentProfile
    from kedi.packages.adapters import PackageModel

    model = PackageModel(package="fal", prefix="fal", classes=(("pydantic", "a:B"),))
    outer = AgentProfile(model="fal/outer", package_model=model)
    # A model and the package that serves it change together.
    assert outer.merge(AgentProfile(model="openai/gpt-5")).package_model is None
    assert outer.merge(AgentProfile(effort="high")).package_model == model


def test_package_models_cannot_be_fallbacks(registry: Path, tmp_path: Path) -> None:
    install(tmp_path, "fal", BOTH)
    with pytest.raises(Exception, match="package models cannot be fallbacks"):
        run("> import: fal\n> adapter: pydantic\n> model: test\n> fallback: fal/x\n" + PROMPT)


def test_the_prefix_stays_in_the_importing_module(registry: Path, tmp_path: Path) -> None:
    install(tmp_path, "fal", BOTH)
    project = tmp_path / "project"
    project.mkdir()
    (project / "lib.kedi").write_text(
        "> import: fal\n@ask() -> str:\n  > adapter: pydantic\n  > model: fal/lib\n"
        "  [r] << Hi.\n  = <r>\n> export:\n  ask\n",
        encoding="utf-8",
    )
    main = project / "main.kedi"
    # A procedure written where fal is imported keeps its model when called from elsewhere.
    assert run("> import: lib\n= `ask()`\n", path=main) == "pydantic:lib:None"
    # Importing lib does not make fal/ a package model here.
    with pytest.raises(Exception, match="fal"):
        run("> import: lib\n> adapter: pydantic\n> model: fal/x\n" + PROMPT, path=main)


def test_two_packages_declaring_one_prefix_fail_at_import(registry: Path, tmp_path: Path) -> None:
    install(tmp_path, "fal_a", BOTH)
    install(tmp_path, "fal_b", BOTH)
    with pytest.raises(Exception, match="packages 'fal_a' and 'fal_b' both declare the model"):
        run("> import: fal_a\n> import: fal_b\n" + PROMPT)


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ("    openai:\n      pydantic: a:B\n", "belongs to Kedi or to a model provider"),
        ("    codex:\n      pydantic: a:B\n", "belongs to Kedi or to a model provider"),
        ("    Fal:\n      pydantic: a:B\n", "a prefix uses lowercase"),
        ("    fal:\n      pydantic: a.B\n", "pydantic must be module:Class"),
    ],
)
def test_an_invalid_model_is_refused_at_install(
    registry: Path, tmp_path: Path, models: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        install(tmp_path, "fal", models)


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ("    fal:\n      claude: a:B\n", "'claude' is not a framework adapter"),
        ("    fal:\n      pydantic: a:B\n      pydantic: a:C\n", "names 'pydantic' twice"),
        (
            "    fal:\n      pydantic: a:B\n    fal:\n      pydantic: a:B\n",
            "duplicate package model",
        ),
        (
            "    fal:\n      pydantic: a:B\n  models:\n    x:\n      pydantic: a:B\n",
            "only one models block",
        ),
    ],
)
def test_the_parser_reports_malformed_model_entries(models: str, message: str) -> None:
    with pytest.raises(Exception, match=message):
        parse_program(f"> package: fal:\n  models:\n{models}")


def test_a_profile_snapshot_keeps_its_package_model() -> None:
    from kedi._interactive import persistence
    from kedi._interactive.persistence import SessionValueDecoder, SessionValueEncoder
    from kedi.agent_profile import AgentProfile
    from kedi.packages.adapters import PackageModel

    model = PackageModel(package="fal", prefix="fal", classes=(("pydantic", "kedi_fal:Image"),))
    profile = AgentProfile(model="fal/flux", package_model=model)
    encoded = persistence.encode_profile(
        profile, encoder=SessionValueEncoder(kedi_models={}), model_names={}, path="profile"
    )
    decoded = persistence.decode_profile(
        json.loads(json.dumps(encoded)), decoder=SessionValueDecoder(kedi_models={}), kedi_models={}
    )
    assert decoded.package_model == model
    assert decoded.model == "fal/flux"
    with pytest.raises(Exception, match="Invalid package model"):
        persistence.decode_profile(
            {**json.loads(json.dumps(encoded)), "package_model": {"prefix": "fal"}},
            decoder=SessionValueDecoder(kedi_models={}),
            kedi_models={},
        )


def test_a_model_entry_needs_a_class() -> None:
    from kedi.lang import PackageModelDecl
    from kedi.packages.manifest import validate_package_model

    with pytest.raises(ValueError, match="names no model class"):
        validate_package_model(PackageModelDecl(prefix="fal"))


def test_a_package_model_id_names_a_model(registry: Path, tmp_path: Path) -> None:
    install(tmp_path, "fal", BOTH)
    with pytest.raises(Exception, match="names no model after fal/"):
        run("> import: fal\n> adapter: pydantic\n> model: fal/ \n" + PROMPT)


def test_the_editor_reports_an_adapter_without_a_class(registry: Path, tmp_path: Path) -> None:
    install(tmp_path, "fal", "    fal:\n      pydantic: kedi_fake_models:EchoModel\n")

    def errors(source: str) -> list[str]:
        return [str(d.code) for d in compute_diagnostics(source, None) if d.severity == 1]

    assert errors("> import: fal\n> adapter: pydantic\n> model: fal/x\n" + PROMPT) == []
    assert errors("> import: fal\n> adapter: langchain\n> model: fal/x\n" + PROMPT) == [
        "K-PACKAGE-MODEL-ADAPTER"
    ]
    assert errors("> import: fal\n> model: fal/x\n> agent: codex\n" + PROMPT) == [
        "K-PACKAGE-MODEL-ADAPTER"
    ]
    assert errors("> import: fal\n> model: fal/x\n> adapter: langchain\n" + PROMPT) == [
        "K-PACKAGE-MODEL-ADAPTER"
    ]
    # Without the import, fal/ is a framework's model id the editor does not judge.
    assert errors("> adapter: langchain\n> model: fal/x\n" + PROMPT) == []


def test_a_pydantic_model_that_speaks_answers_an_audio_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(FIXTURES))
    from kedi_fake_models import SpeechModel

    model = SpeechModel("tts")
    source = "> import: media\n> settings:\n  voice: nova\n[s: Audio] << Hello.\n= `s`\n"
    speech = run(source, adapter=PydanticAdapter(model))
    assert speech.data == b"RIFFHello."
    assert speech.media_type == "audio/wav"
    assert model.received == [("Hello.", {"voice": "nova"})]
    # The profile's other settings the class takes reach it too.
    run(
        "> import: media\n> settings:\n  seed: 4\n[s: Audio] << Hi.\n= `s`\n",
        adapter=PydanticAdapter(model),
    )
    assert model.received[-1] == ("Hi.", {"seed": 4})
    with pytest.raises(Exception, match="the speech service is down"):
        run("> import: media\n[s: Audio] << fail\n= `s`\n", adapter=PydanticAdapter(model))
    with pytest.raises(Exception, match="returned no speech"):
        run("> import: media\n[s: Audio] << silence\n= `s`\n", adapter=PydanticAdapter(model))
