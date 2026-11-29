"""Write each receipt as a one-page PDF with a text layer, deterministically.

    python examples/local_vision/make_pdfs.py

The text comes from receipts/truth.json, so a PDF says exactly what its image shows. The PDFs
use Helvetica, one of PDF's standard fonts, so no font is embedded and no package is needed.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
WIDTH, HEIGHT, LEADING = 300, 260, 22


def escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def receipt_pdf(lines: list[str]) -> bytes:
    """A PDF page that prints ``lines`` from the top, one per row."""

    rows = [
        f"1 0 0 1 24 {HEIGHT - 40 - row * LEADING} Tm ({escape(line)}) Tj"
        for row, line in enumerate(lines)
    ]
    stream = ("BT /F1 14 Tf " + " ".join(rows) + " ET").encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {WIDTH} {HEIGHT}] "
        "/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".encode("ascii"),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def main() -> None:
    truth = json.loads((HERE / "receipts" / "truth.json").read_text())
    for key, receipt in truth.items():
        (HERE / "receipts" / f"{key}.pdf").write_bytes(receipt_pdf(receipt["text"].splitlines()))
    print(f"wrote {len(truth)} PDFs to {HERE / 'receipts'}")


if __name__ == "__main__":
    main()
