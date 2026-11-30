"""Speak the fixed sentence set through Kedi with a local model, and measure it.

    python examples/local_speech/run.py --lang tr                     # EMA Lightning, Turkish
    python examples/local_speech/run.py --lang tr --speaker antalia   # Antalia-2 Mini, Turkish
    python examples/local_speech/run.py --lang en                     # Phonon 31m, English

Recordings and measurements go to ``examples/local_speech/out/<speaker>/``: ``tr`` (EMA
Lightning), ``antalia`` or ``en``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import resource
import sys
import time
import wave
from pathlib import Path

import kedi
from kedi.agent_adapter import LangChainAdapter
from kedi.media import Audio

sys.path.insert(0, str(Path(__file__).parent))
from speech_models import SYNTHESIS_SECONDS, Antalia, EmaLightning, Phonon, load  # noqa: E402

HERE = Path(__file__).parent

SPEAKERS = {
    "tr": {"ema": ("tr", EmaLightning), "antalia": ("antalia", Antalia)},
    "en": {"phonon": ("en", Phonon)},
}
"""Per language, each speaker's load key (also its output folder) and model."""


@kedi.bind(file=HERE / "speak.kedi")
def speak(sentence: str) -> Audio: ...


def peak_rss_mb() -> float:
    """Peak resident memory of this process: ru_maxrss is bytes on macOS and KiB on Linux."""

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("tr", "en"), required=True)
    parser.add_argument("--speaker", help="tr: ema (default) or antalia; en: phonon")
    parser.add_argument("--repeat", type=int, default=2, help="runs over the whole set")
    args = parser.parse_args()
    speakers = SPEAKERS[args.lang]
    speaker = args.speaker or next(iter(speakers))
    if speaker not in speakers:
        parser.error(f"--speaker for {args.lang} is one of: {', '.join(speakers)}")
    key, model_class = speakers[speaker]

    sentences = (HERE / f"sentences_{args.lang}.txt").read_text(encoding="utf-8").splitlines()
    out = HERE / "out" / key
    out.mkdir(parents=True, exist_ok=True)
    cold_load = load(key)
    model = model_class()
    rows = []
    with kedi.context(adapter=LangChainAdapter(model), model=None):
        for run in range(args.repeat):
            for index, sentence in enumerate(sentences, start=1):
                started = time.perf_counter()
                audio = speak(sentence)
                call = time.perf_counter() - started
                assert audio.data is not None and audio.media_type == "audio/wav"
                (out / f"{index:02}.wav").write_bytes(audio.data)
                with wave.open(io.BytesIO(audio.data)) as recording:
                    rate = recording.getframerate()
                    duration = recording.getnframes() / rate
                rows.append(
                    {
                        "run": run + 1,
                        "sentence": index,
                        "text": sentence,
                        "sample_rate": rate,
                        "duration_s": round(duration, 3),
                        "synthesis_s": round(SYNTHESIS_SECONDS[-1], 3),
                        "kedi_call_s": round(call, 3),
                        "real_time_factor": round(SYNTHESIS_SECONDS[-1] / duration, 3),
                        "sha256": hashlib.sha256(audio.data).hexdigest()[:16],
                    }
                )
    repeatable = all(
        len({row["sha256"] for row in rows if row["sentence"] == index}) == 1
        for index in range(1, len(sentences) + 1)
    )
    report = {
        "language": args.lang,
        "model": type(model).__name__,
        "platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "cold_load_s": round(cold_load, 2),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "repeatable_with_seed": repeatable,
        "recordings": rows,
    }
    (out / "measurements.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        f"{type(model).__name__}: cold load {report['cold_load_s']} s, peak RSS {report['peak_rss_mb']} MB"
    )
    for row in rows:
        print(
            f"run {row['run']} #{row['sentence']}: {row['duration_s']:5.2f} s audio, "
            f"synthesis {row['synthesis_s']:.2f} s (RTF {row['real_time_factor']:.2f}), "
            f"Kedi call {row['kedi_call_s']:.2f} s"
        )
    print(f"Same audio on every run: {repeatable}. Recordings: {out}")


if __name__ == "__main__":
    main()
