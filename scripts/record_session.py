"""Record a real multi-turn call against a running server, for the web demo's replay mode.

  python scripts/record_session.py --out web/replay/session.json

The caller's audio is real test-set speech (CS-FLEURS Hindi-English, CC BY-NC 4.0; FLEURS
Kannada, CC BY 4.0); everything the page shows on replay (transcripts, replies, the reply
audio, latencies) is what the server actually produced during the recording.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from maatu.client import conversation  # noqa: E402

DEFAULT = ["csfleurs_hien:hin_1791_AD", "fleurs_kn:auto", "csfleurs_hien:hin_1889_AD"]


def pick(spec: str) -> tuple[str, dict]:
    name, _, uid = spec.partition(":")
    rows = [json.loads(line) for line in open(ROOT / "data" / "manifests" / f"{name}.jsonl", encoding="utf-8")]
    if uid == "auto":
        rows = [r for r in rows if 3.0 <= sf.info(ROOT / r["audio"]).duration <= 6.0]
        return name, rows[0]
    return name, next(r for r in rows if r["id"] == uid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--out", default=str(ROOT / "web" / "replay" / "session.json"))
    ap.add_argument("--utts", nargs="*", default=DEFAULT)
    a = ap.parse_args()
    utts, meta = [], []
    for spec in a.utts:
        name, row = pick(spec)
        audio, sr = sf.read(ROOT / row["audio"], dtype="float32", always_2d=True)
        utts.append(audio.mean(axis=1))
        meta.append({"set": name, "id": row["id"], "reference": row["text"]})
    rec = asyncio.run(conversation(a.url, utts, {"lang": "auto"}))
    rec["utterances"] = meta
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False))
    ms = [e["ev"].get("e2e_ms") for e in rec["events"] if e["ev"]["type"] == "turn_metrics"]
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB): {len(utts)} turns, e2e ms {ms}")


if __name__ == "__main__":
    main()
