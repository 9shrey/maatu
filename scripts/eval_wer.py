"""Word error rate of the STT stage on the public test sets (see scripts/fetch_data.py).

  python scripts/eval_wer.py mucs_hien csfleurs_hien --lang manifest
  python scripts/eval_wer.py csfleurs_hien fleurs_kn --lang auto     # decode with detected language

Language ID (Kannada vs Hindi, from the same encoder pass) is scored in every run.

Writes results/wer_<set>[_auto].json (summary) and data/hyps/<set>[_auto].jsonl (per utterance).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from maatu.metrics import Score  # noqa: E402


def load_segment(row: dict) -> np.ndarray:
    path = ROOT / row["audio"]
    info = sf.info(path)
    start = int((row.get("start") or 0) * info.samplerate)
    stop = int(row["end"] * info.samplerate) if row.get("end") is not None else None
    audio, sr = sf.read(path, dtype="float32", start=start, stop=stop, always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly

        g = np.gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
    return audio


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--lang", default="manifest", help="'manifest' (use the set's language), 'auto', or a code")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    from maatu.stt import DEFAULT_REPO, IndicConformerSTT

    stt = IndicConformerSTT(threads=a.threads)
    stt.warmup()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "data" / "hyps").mkdir(parents=True, exist_ok=True)
    for name in a.sets:
        rows = [json.loads(line) for line in open(ROOT / "data" / "manifests" / f"{name}.jsonl", encoding="utf-8")]
        if a.limit:
            rows = rows[: a.limit]
        suffix = "" if a.lang == "manifest" else f"_{a.lang}"
        score, lid_ok, audio_s, compute_s = Score(), 0, 0.0, 0.0
        with open(ROOT / "data" / "hyps" / f"{name}{suffix}.jsonl", "w", encoding="utf-8") as hf:
            for i, row in enumerate(rows):
                audio = load_segment(row)
                lang = row["lang"] if a.lang == "manifest" else a.lang
                t0 = time.perf_counter()
                logits, _, _ = stt.encode(audio)              # encoder once ...
                scores = stt.lang_scores(logits)              # ... language ID from the same logits
                detected = max(scores, key=lambda k: scores[k])
                text, _ = stt.decode(logits, detected if lang == "auto" else lang)
                compute_s += time.perf_counter() - t0
                audio_s += len(audio) / 16000
                score.add(row["text"], text)
                lid_ok += detected == row["lang"]
                hf.write(json.dumps({"id": row["id"], "ref": row["text"], "hyp": text, "lang": detected},
                                    ensure_ascii=False) + "\n")
                if (i + 1) % 200 == 0:
                    s = score.summary()
                    print(f"{name}: {i + 1}/{len(rows)} wer={s['wer']:.3f} twer={s['twer']:.3f}", flush=True)
        out = {"set": name, "model": DEFAULT_REPO, "decoding": "greedy CTC", "lang_mode": a.lang,
               **score.summary(), "audio_hours": round(audio_s / 3600, 3),
               "rtf_cpu": round(compute_s / audio_s, 4), "threads": a.threads,
               "synthetic": bool(rows and rows[0].get("synthetic")),
               "lid_accuracy_kn_vs_hi": round(lid_ok / max(len(rows), 1), 4)}
        (ROOT / "results" / f"wer_{name}{suffix}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
