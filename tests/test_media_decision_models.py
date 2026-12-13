"""Media on decision models: Jev reads images and text documents, Laya reads text."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

import pytest
from kedi_typesafe import TypeSafeModel
from kedi_typesafe.integrations.langchain import TypeSafeChatModel
from typesafe_sdk import NoulAnswer, SystemOneResponse, Usage

from kedi.agent_adapter.adapters import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.request import media as request_media
from kedi.agent_adapter.request.media import (
    MediaAttachment,
    check_media_support,
    image_size,
    media_provider,
)
from kedi.lang import compile_program, parse_program
from kedi.media import Audio, Document, Image, MediaError, Video


def png_bytes(width: int = 512, height: int = 512) -> bytes:
    raw = b"".join(b"\x00" + b"\xdc\x14\x14" * width for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def jpeg_header(width: int, height: int) -> bytes:
    app0 = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0\x00\x11\x08" + struct.pack(">HH", height, width) + b"\x03" + b"\x00" * 9
    return b"\xff\xd8" + app0 + sof


SOURCE = """\
> import: media
> import: decisions
> adapter: {adapter}
> model: typesafe/jev-latest

~Check(
  legible: Annotated[bool, "Is the receipt legible?", `BooleanCriteria(true="Legible", false="Blurry")`]
)

>> The receipt in <<{image}>>.
The check is [check: Check].
= `check.legible`
"""


class Client:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    async def system_one(self, state, questions, **kwargs):
        self.calls.append((state, kwargs))
        return SystemOneResponse(
            model="test",
            answers={key: NoulAnswer(noul=0.95) for key in questions},
            usage=Usage(input_tokens=1, output_tokens=1),
        )

    async def aclose(self) -> None:
        pass


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KEDI_WORKSPACE_POLICY", raising=False)
    (tmp_path / "receipt.png").write_bytes(png_bytes())
    return tmp_path


def _run(monkeypatch: pytest.MonkeyPatch, adapter_name: str, image: str) -> tuple[Any, Client]:
    client = Client()
    if adapter_name == "pydantic":
        model = TypeSafeModel(client=client)
        adapter = PydanticAdapter(model)
        monkeypatch.setattr(
            PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: model
        )
    else:
        model = TypeSafeChatModel(client=client)
        adapter = LangChainAdapter(model)
        monkeypatch.setattr(
            LangChainAdapter, "_resolve_model", lambda self, name, package_model=None: model
        )
    source = SOURCE.format(adapter=adapter_name, image=image)
    runtime = compile_program(parse_program(source), adapter=adapter)
    try:
        return runtime.run_main(), client
    finally:
        runtime.artifacts.close()


@pytest.mark.parametrize("adapter_name", ["pydantic", "langchain"])
def test_jev_reads_prompt_images_as_assets(workspace, monkeypatch, adapter_name):
    result, client = _run(monkeypatch, adapter_name, "image(receipt.png)")

    assert result is True
    [(state, kwargs)] = client.calls
    [(reference, asset)] = kwargs["assets"].items()
    assert reference == str(asset)
    assert reference in str(state)
    assert "receipt.png" not in str(state)


def test_kedi_downloads_image_urls_for_jev(workspace, monkeypatch):
    async def download(media):
        return Image.from_bytes(png_bytes())

    monkeypatch.setattr(request_media, "download_media", download)
    result, client = _run(monkeypatch, "pydantic", "image(https://example.com/receipt.png)")

    assert result is True
    [(_, kwargs)] = client.calls
    assert len(kwargs["assets"]) == 1


@pytest.mark.parametrize(
    ("system", "media", "message"),
    [
        (
            "typesafe",
            Audio.from_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt "),
            "images and text documents",
        ),
        ("laya", Image.from_bytes(png_bytes()), "read only text"),
    ],
)
def test_decision_models_reject_media_they_cannot_read(system, media, message):
    attachment = MediaAttachment(name="evidence", media=media)
    with pytest.raises(MediaError, match=message):
        check_media_support([attachment], provider=media_provider(system), model="jev-latest")


@pytest.mark.parametrize(
    "media",
    [
        Image.from_bytes(png_bytes()),
        Audio.from_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt "),
        Video.from_bytes(b"\x00\x00\x00\x18ftypmp42"),
    ],
)
def test_laya_engine_reads_images_audio_and_video(media):
    attachment = MediaAttachment(name="evidence", media=media)
    check_media_support([attachment], provider=media_provider("laya"), model="vega")


@pytest.mark.parametrize(
    ("model", "media", "message"),
    [
        ("vega", Image.from_url("https://example.com/a.png"), "not a URL or file ID"),
        ("vega", Document.from_bytes(b"%PDF-1.4"), "read only text, except laya/vega"),
        ("laya-multilingual", Image.from_bytes(png_bytes()), "read only text, except laya/vega"),
    ],
)
def test_laya_rejects_media_its_model_cannot_read(model, media, message):
    attachment = MediaAttachment(name="evidence", media=media)
    with pytest.raises(MediaError, match=message):
        check_media_support([attachment], provider=media_provider("laya"), model=model)


def test_jev_accepts_images_within_limits_and_checks_urls_after_download():
    for media in (Image.from_bytes(png_bytes()), Image.from_url("https://example.com/a.png")):
        attachment = MediaAttachment(name="photo", media=media)
        check_media_support([attachment], provider=media_provider("typesafe"), model="jev-latest")


@pytest.mark.parametrize(
    ("media", "message"),
    [
        (Image.from_bytes(png_bytes(64, 64)), "between 280 and 1568 pixels, not 64x64"),
        (Image.from_bytes(png_bytes(280, 1600)), "not 280x1600"),
        (Image.from_bytes(b"GIF89a" + b"\x00" * 16), "PNG and JPEG images, not image/gif"),
    ],
)
def test_jev_rejects_images_outside_typesafe_limits(media, message):
    attachment = MediaAttachment(name="photo", media=media)
    with pytest.raises(MediaError, match=message):
        check_media_support([attachment], provider=media_provider("typesafe"), model="jev-latest")


def test_jev_rejects_images_over_16_mib(monkeypatch):
    monkeypatch.setattr(request_media, "_JEV_IMAGE_BYTES", 10)
    attachment = MediaAttachment(name="photo", media=Image.from_bytes(png_bytes()))
    with pytest.raises(MediaError, match="16 MiB"):
        check_media_support([attachment], provider=media_provider("typesafe"), model="jev-latest")


def test_image_size_reads_png_and_jpeg_headers():
    assert image_size(png_bytes(300, 400)) == (300, 400)
    assert image_size(jpeg_header(640, 480)) == (640, 480)
    assert image_size(b"\xff\xd8\x00") is None
    assert image_size(b"\xff\xd8" + b"\x00" * 12) is None
    assert image_size(b"GIF89a") is None


def test_jev_candidate_trace_includes_image_summary(workspace, monkeypatch):
    from kedi.candidates import candidate_scope, span_trace

    source = (
        SOURCE.replace(
            ">> The receipt", "@read() -> bool:\n  > optimize: check_image:\n    >> The receipt"
        )
        .replace("\nThe check", "\n    The check")
        .replace("\n= `check.legible`", "\n  = `check.legible`\n= `read()`")
    )
    monkeypatch.setattr("tests.test_media_decision_models.SOURCE", source)
    locator = "kedi:group:main:read.check_image"
    with candidate_scope({locator: "Inspect carefully"}), span_trace(locator) as trace:
        result, client = _run(monkeypatch, "pydantic", "image(receipt.png)")
    assert result is True
    assert "Inspect carefully" in str(client.calls[0][0])
    (call,) = trace.calls
    assert call.output == "{'check': {'legible': True}}"
    assert "Inspect carefully" in call.prompt
    (image,) = call.media
    assert image.kind == "image" and image.size == len(png_bytes())


def _gepa_receipt(monkeypatch, adapter_name, parameter, image):
    from kedi.optimization.services import MetricFactory

    source = (
        SOURCE.format(adapter=adapter_name, image=image)
        .replace(
            ">> The receipt",
            f"@read({parameter}) -> bool:\n  > optimize: check_image:\n    >> The receipt",
        )
        .replace("\nThe check", "\n    The check")
        .replace("\n= `check.legible`", "\n  = `check.legible`")
    )
    program = parse_program(
        source
        + """
@eval: read:
  > data: rows:
    = `[]`
  > metric: legible(rows):
    = `read(rows)`
"""
    )
    client = Client()
    cls = PydanticAdapter if adapter_name == "pydantic" else LangChainAdapter
    model = (
        TypeSafeModel(client=client)
        if adapter_name == "pydantic"
        else TypeSafeChatModel(client=client)
    )
    monkeypatch.setattr(cls, "_resolve_model", lambda self, name, package_model=None: model)
    rt = compile_program(program, adapter=cls(model))
    proc = program.procedures[0]
    metric = MetricFactory(rt).create_metric(program.evals[0].metrics[0], proc, "rows")
    return rt, proc, metric, client


@pytest.mark.parametrize("adapter_name", ["pydantic", "langchain"])
def test_gepa_jev_image_without_token_override(workspace, monkeypatch, adapter_name):
    from kedi.optimization.config import OptimizerConfig
    from kedi.optimization.gepa_adapter import KediGEPAAdapter
    from kedi.reporter import NullReporter

    rt, proc, metric, client = _gepa_receipt(
        monkeypatch, adapter_name, "x: int", "image(receipt.png)"
    )
    key = "kedi:group:main:read.check_image"
    adapter = KediGEPAAdapter(
        proc.optimize_spans[0], key, {}, metric, OptimizerConfig(), NullReporter()
    )
    try:
        result = metric(1, None)
        assert result[0] == 1, result
        batch = adapter.evaluate([(1, None)], {key: "Inspect carefully"}, True)
        assert batch.scores == [1], batch.trajectories
        assert len(client.calls) == 2
        assert "Inspect carefully" in str(client.calls[1][0])
    finally:
        rt.artifacts.close()


@pytest.mark.parametrize("adapter_name", ["pydantic", "langchain"])
@pytest.mark.parametrize("failure", ["403", "redirect", "无法读取"])
def test_gepa_redacts_failed_media_downloads(workspace, monkeypatch, adapter_name, failure):
    import asyncio
    from types import SimpleNamespace

    import httpx2
    from pydantic_ai import _ssrf

    from kedi.optimization.config import OptimizerConfig
    from kedi.optimization.gepa import GEPAOptimizer
    from kedi.optimization.gepa_adapter import KediGEPAAdapter
    from kedi.reporter import NullReporter

    async def forbidden(url, **kwargs):
        if failure == "redirect":
            url = "https://cdn.example.com/asset?signature=REDIRECTED#DOWNLOAD"
        elif failure != "403":
            raise ValueError(f"图片{url}无法读取")
        response = httpx2.Response(403, request=httpx2.Request("GET", url))
        return await _ssrf._read_final_response(response, None)

    prompts = []

    def reflect(*, prompt):
        prompts.append(prompt)
        return "```Check the receipt```"

    monkeypatch.setattr("pydantic_ai.models.safe_download", forbidden)
    monkeypatch.setattr(
        "kedi.optimization.reflection.build_adapter",
        lambda *args, **kwargs: SimpleNamespace(invoke_sync=reflect),
    )
    rt, proc, metric, client = _gepa_receipt(monkeypatch, adapter_name, "photo: Image", "photo")
    photo = Image.from_url("https://example.com/invoice.png?token=SECRET#PRIVATE")
    config = OptimizerConfig(
        max_metric_calls=3, reflection_minibatch_size=1, reflection_model="fake"
    )
    key = "kedi:group:main:read.check_image"
    rows = [(photo, None)]
    adapter = KediGEPAAdapter(proc.optimize_spans[0], key, {}, metric, config, NullReporter())
    try:
        batch = adapter.evaluate(rows, {key: ""}, True)
        assert batch.scores == [0]
        (step,) = batch.trajectories
        optimizer = GEPAOptimizer(config, rt, workspace / "receipt.kedi", NullReporter())
        optimizer.optimize_procedure(
            "read", proc.params, {}, proc.optimize_spans, rows, None, metric
        )
        assert prompts and not client.calls
        diagnostic = "403" if failure == "redirect" else failure
        for text in [step.calls[0].error, step.feedback, *prompts]:
            assert diagnostic in text
            assert "REDIRECTED" not in text and "DOWNLOAD" not in text
            assert "image/png" in text
            assert "SECRET" not in text and "PRIVATE" not in text and "invoice.png" not in text
        for prompt in prompts:
            outputs, feedback = prompt.split("## Feedback")
            assert diagnostic in outputs and diagnostic in feedback
    finally:
        asyncio.run(rt.aclose())
