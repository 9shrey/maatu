"""End-to-end latency: stream real test utterances to a running maatu server in real time and
time speech end -> first reply audio, from the caller's side, with the server's breakdown.

  python scripts/bench_latency.py --name gpu_default --n 40
  python scripts/bench_latency.py --name gpu_no_spec --n 40 --no-speculative

Utterances: real speech from CS-FLEURS Hindi-English (code-mixed) and FLEURS Kannada, 2-7 s
long (conversational turn length), fixed seed. Each utterance is a fresh session (no history),
one caller at a time. Writes results/latency_<name>.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from maatu.client import call  # noqa: E402
from maatu.vad import SileroVAD, last_voiced_sample  # noqa: E402

SETS = {"csfleurs_hien": "hi", "fleurs_kn": "kn"}


def pick(n: int, seed: int, min_s: float, max_s: float) -> list[dict]:
    per = {}
    for name in SETS:
        rows = [json.loads(line) for line in open(ROOT / "data" / "manifests" / f"{name}.jsonl", encoding="utf-8")]
        ok = []
        for r in rows:
            dur = sf.info(ROOT / r["audio"]).duration
            if min_s <= dur <= max_s:
                ok.append({**r, "set": name, "duration": dur})
        random.Random(seed).shuffle(ok)
        per[name] = ok
    out, i = [], 0
    while len(out) < n:  # alternate sets
        name = list(SETS)[i % len(SETS)]
        if per[name]:
            out.append(per[name].pop())
        i += 1
    return out


def pct(xs: list[float], q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return round(float(np.percentile(xs, q)), 1)


def summarize(turns: list[dict]) -> dict:
    keys = ["client_e2e_ms", "e2e_ms", "endpoint_ms", "stt_ms", "llm_ttft_ms", "llm_first_chunk_ms",
            "tts_first_ms", "hold_ms"]
    out = {"turns": len(turns)}
    for k in keys:
        vals = [t.get(k) for t in turns if t.get(k) is not None]
        if vals:
            out[k] = {"p50": pct(vals, 50), "p95": pct(vals, 95), "mean": round(float(np.mean(vals)), 1)}
    e2e = [t["client_e2e_ms"] for t in turns if t.get("client_e2e_ms") is not None]
    out["under_1s"] = round(sum(x < 1000 for x in e2e) / max(len(e2e), 1), 3)
    stalls = [t["stall_ms"] for t in turns if t.get("client_e2e_ms") is not None]
    if stalls:
        out["stall_ms"] = {"p50": pct(stalls, 50), "p95": pct(stalls, 95),
                           "turns_with_stall": round(sum(x > 50 for x in stalls) / len(stalls), 3)}
    for k in ("stt_rtf", "tts_rtf"):
        vals = [t[k] for t in turns if t.get(k)]
        if vals:
            out[k] = {"p50": round(float(np.median(vals)), 3), "mean": round(float(np.mean(vals)), 3)}
    out["no_reply"] = sum(t.get("client_e2e_ms") is None for t in turns)
    return out


async def run(a) -> None:
    utts = pick(a.n, a.seed, a.min_s, a.max_s)
    vad = SileroVAD()
    cfg = {"lang": a.lang, "speculative": not a.no_speculative, "eager_first_chunk": not a.no_eager,
           "tts_streaming": not a.no_tts_streaming, "partials": not a.no_partials,
           "hangover_ms": a.hangover_ms, "first_max_words": a.first_words}
    turns = []
    for i, u in enumerate(utts):
        audio, sr = sf.read(ROOT / u["audio"], dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        assert sr == 16000, sr
        end = last_voiced_sample(audio, vad)
        r = await call(a.url, audio, end, cfg)
        m = r.turn_metrics[-1] if r.turn_metrics else {}
        errs = [e.get("message") for e in r.events if e["type"] == "error"]
        t = {"id": u["id"], "set": u["set"], "audio_s": round(u["duration"], 2),
             "client_e2e_ms": round(r.e2e_ms, 1) if r.e2e_ms is not None else None,
             "stall_ms": round(r.stall_s * 1e3, 1), "reply_audio_s": round(r.audio_s, 2),
             **{k: m.get(k) for k in ("e2e_ms", "endpoint_ms", "stt_ms", "llm_ttft_ms", "llm_first_chunk_ms",
                                      "tts_first_ms", "hold_ms", "stt_rtf", "tts_rtf", "lang", "transcript",
                                      "reply", "audio_out_s", "speculative")},
             "timeline_ms": m.get("timeline_ms"), "errors": errs}
        turns.append(t)
        print(f"[{i + 1}/{len(utts)}] {u['set']:14s} {u['duration']:4.1f}s  e2e={t['client_e2e_ms']} ms "
              f"(stt {t['stt_ms']}, llm->chunk {t['llm_first_chunk_ms']}, tts {t['tts_first_ms']}, "
              f"hold {t['hold_ms']}) {errs[:1]}", flush=True)
        await asyncio.sleep(a.gap_s)
    out = {"name": a.name, "config": cfg, "url": a.url, "notes": a.notes,
           "date": time.strftime("%Y-%m-%d %H:%M"), "summary": summarize(turns),
           "by_set": {s: summarize([t for t in turns if t["set"] == s]) for s in SETS}, "turns": turns}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"latency_{a.name}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out["summary"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--max-s", type=float, default=7.0)
    ap.add_argument("--lang", default="auto")
    ap.add_argument("--hangover-ms", type=int, default=480)
    ap.add_argument("--first-words", type=int, default=3)
    ap.add_argument("--no-speculative", action="store_true")
    ap.add_argument("--no-eager", action="store_true")
    ap.add_argument("--no-tts-streaming", action="store_true")
    ap.add_argument("--no-partials", action="store_true")
    ap.add_argument("--gap-s", type=float, default=0.5)
    ap.add_argument("--notes", default="")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
