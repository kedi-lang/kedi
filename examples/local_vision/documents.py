"""Run pdf_receipt.kedi on the receipt PDFs, sending each model what it can read.

    python examples/local_vision/documents.py --cloud google/gemini-3.5-flash-lite --delay 5
    python examples/local_vision/documents.py --local http://127.0.0.1:8092/v1

The cloud model reads PDFs, so it gets each PDF itself. The local model reads only images:
this script renders the PDF's page to a PNG first, with pypdfium2, and the program receives
that image. Rendering is preprocessing, done here before the call, not by the model.
Run make_pdfs.py first.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

import kedi
from kedi.agent_adapter import PydanticAdapter
from kedi.media import Document, Image, Media
from kedi.model_normalization import normalize_for_pydantic_ai

sys.path.insert(0, str(Path(__file__).parent))
from compare import CountingModel, score_failure  # noqa: E402

HERE = Path(__file__).parent
FIELDS = ("merchant", "items", "total")
SCALE = 2  # 144 dpi: the page is 300 x 260 points


@kedi.bind(file=HERE / "pdf_receipt.kedi")
def read_receipt(source: Media) -> Any: ...


def render_page(path: Path) -> Image:
    """The PDF's first page as a PNG, for a model that reads only images."""

    import pypdfium2 as pdfium

    page = pdfium.PdfDocument(path)[0]
    buffer = io.BytesIO()
    page.render(scale=SCALE).to_pil().save(buffer, format="PNG")
    return Image.from_bytes(buffer.getvalue(), "image/png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--local", metavar="URL", help="an OpenAI-compatible server's /v1 URL")
    backend.add_argument("--cloud", help="a provider/model id, run explicitly for comparison")
    parser.add_argument("--local-model", default="qwen3-vl-2b", help="the served model name")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between requests")
    args = parser.parse_args()

    if args.local:
        provider = OpenAIProvider(base_url=args.local, api_key="local")
        model = CountingModel(OpenAIChatModel(args.local_model, provider=provider))
    else:
        model = CountingModel(normalize_for_pydantic_ai(args.cloud))
    truth = json.loads((HERE / "receipts" / "truth.json").read_text())
    rows = []
    with kedi.context(adapter=PydanticAdapter(model), model=None):
        for run in range(args.repeat):
            for key, expected in truth.items():
                if rows and args.delay:
                    time.sleep(args.delay)
                path = HERE / "receipts" / f"{key}.pdf"
                started = time.perf_counter()
                source: Media = render_page(path) if args.local else Document.from_path(path)
                prepared = time.perf_counter()
                try:
                    receipt = read_receipt(source).model_dump()
                except Exception as error:  # noqa: BLE001 - the report counts failures
                    row = score_failure(error) | {"fields": dict.fromkeys(FIELDS, False)}
                else:
                    fields = {name: receipt[name] == expected[name] for name in FIELDS}
                    row = {"valid": True, "receipt": receipt, "fields": fields}
                rows.append(
                    row
                    | {
                        "run": run + 1,
                        "receipt_key": key,
                        "sent": "rendered page (PNG)" if args.local else "PDF",
                        "render_s": round(prepared - started, 3),
                        "seconds": round(time.perf_counter() - prepared, 3),
                    }
                )
    total = len(rows)
    answered = [row for row in rows if not row.get("runtime_failure")]
    times = sorted(row["seconds"] for row in answered)
    renders = sorted(row["render_s"] for row in rows)
    report = {
        "model": args.cloud or f"{args.local_model} at {args.local}",
        "sent": rows[0]["sent"],
        "runtime_failures": f"{total - len(answered)}/{total}",
        "schema_valid": f"{sum(row['valid'] for row in rows)}/{total}",
        **{name: f"{sum(row['fields'][name] for row in rows)}/{total}" for name in FIELDS},
        "all_right": f"{sum(all(row['fields'].values()) for row in rows)}/{total}",
        "median_s": times[len(times) // 2] if times else None,
        "median_render_s": renders[len(renders) // 2],
        "rows": rows,
    }
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    name = "documents_cloud" if args.cloud else "documents_local"
    (out / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for key in ("model", "sent", "runtime_failures", "schema_valid", *FIELDS, "all_right"):
        print(f"{key}: {report[key]}")
    print(f"median_s: {report['median_s']}, median_render_s: {report['median_render_s']}")
    for row in rows:
        if row["run"] == 1 and not all(row["fields"].values()):
            print(f"{row['receipt_key']}: {row.get('error') or row['receipt']}")


if __name__ == "__main__":
    main()
