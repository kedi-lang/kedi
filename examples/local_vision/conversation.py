"""Run follow_up.kedi on pairs of receipts, locally or explicitly on a cloud model.

    python examples/local_vision/conversation.py --local http://127.0.0.1:8092/v1
    python examples/local_vision/conversation.py --cloud google/gemini-3.5-flash-lite --delay 5

Each conversation reads the first receipt, asks two follow-up questions about it, then rebinds
the image to the second receipt and reads that. Every answer is scored against
receipts/truth.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

import kedi
from kedi.agent_adapter import PydanticAdapter
from kedi.media import Image
from kedi.model_normalization import normalize_for_pydantic_ai

sys.path.insert(0, str(Path(__file__).parent))
from compare import CountingModel, score_failure  # noqa: E402

HERE = Path(__file__).parent
PAIRS = (("cafe", "books"), ("pharmacy", "garage"), ("bakery", "hardware"))
FIELDS = ("receipt", "priciest", "count", "other")


@kedi.bind(file=HERE / "follow_up.kedi")
def conversation(first: Image, second: Image) -> dict[str, Any]: ...


def photo(key: str) -> Image:
    return Image.from_bytes((HERE / "receipts" / f"{key}.png").read_bytes(), "image/png")


def read_right(receipt: Any, truth: dict[str, Any]) -> bool:
    return (
        receipt.merchant.strip().upper() == truth["merchant"]
        and abs(receipt.total - truth["total"]) < 0.005
    )


def score(result: dict[str, Any], first: dict[str, Any], second: dict[str, Any]) -> dict[str, bool]:
    priciest = max(first["items"], key=lambda item: item["price"])["name"]
    return {
        "receipt": read_right(result["receipt"], first),
        "priciest": result["priciest"].strip().strip(".").lower() == priciest.lower(),
        "count": result["count"] == len(first["items"]),
        "other": read_right(result["other"], second),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--local", metavar="URL", help="an OpenAI-compatible server's /v1 URL")
    backend.add_argument("--cloud", help="a provider/model id, run explicitly for comparison")
    parser.add_argument("--local-model", default="qwen3-vl-2b", help="the served model name")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between conversations")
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
            for first, second in PAIRS:
                if rows and args.delay:
                    time.sleep(args.delay)
                started = time.perf_counter()
                try:
                    result = conversation(photo(first), photo(second))
                except Exception as error:  # noqa: BLE001 - the report counts failures
                    row = score_failure(error) | {"fields": dict.fromkeys(FIELDS, False)}
                else:
                    row = {
                        "valid": True,
                        "answers": {
                            "receipt": result["receipt"].model_dump(),
                            "priciest": result["priciest"],
                            "count": result["count"],
                            "other": result["other"].model_dump(),
                        },
                        "fields": score(result, truth[first], truth[second]),
                    }
                rows.append(
                    row
                    | {
                        "run": run + 1,
                        "pair": f"{first}/{second}",
                        "seconds": round(time.perf_counter() - started, 3),
                    }
                )
    total = len(rows)
    answered = [row for row in rows if not row.get("runtime_failure")]
    times = sorted(row["seconds"] for row in answered)
    answers = {
        pair: {
            json.dumps(row.get("answers"), sort_keys=True)
            for row in answered
            if row["pair"] == pair
        }
        for pair in {row["pair"] for row in rows}
    }
    report = {
        "model": args.cloud or f"{args.local_model} at {args.local}",
        "conversations": len(PAIRS),
        "repeats": args.repeat,
        "runtime_failures": f"{total - len(answered)}/{total}",
        **{name: f"{sum(row['fields'][name] for row in rows)}/{total}" for name in FIELDS},
        "all_right": f"{sum(all(row['fields'].values()) for row in rows)}/{total}",
        "consistent_conversations": (
            f"{sum(len(found) == 1 for found in answers.values())}/{len(answers)}"
        ),
        "median_s": times[len(times) // 2] if times else None,
        "rows": rows,
    }
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    name = "conversation_cloud" if args.cloud else "conversation_local"
    (out / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for key in ("model", "runtime_failures", *FIELDS, "all_right", "consistent_conversations"):
        print(f"{key}: {report[key]}")
    print(f"median_s: {report['median_s']}")
    for row in rows:
        if row["run"] == 1 and not all(row["fields"].values()):
            print(f"{row['pair']}: {row.get('error') or row['answers']}")


if __name__ == "__main__":
    main()
