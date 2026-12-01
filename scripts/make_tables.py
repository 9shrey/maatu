"""Regenerate the README tables from results/*.json (between <!-- table:x --> markers).

  python scripts/make_tables.py            # rewrite README.md in place
  python scripts/make_tables.py --print    # print the tables only
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"


def load(name: str) -> dict | None:
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def ms(x) -> str:
    return "–" if x is None else f"{x:,.0f}"


def table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


WER_SETS = [
    ("wer_mucs_hien.json", "MUCS 2021 Hindi-English test, per segment", "real lectures"),
    ("wer_mucs_hien.json#rec", "MUCS 2021 Hindi-English test, per recording", "real lectures"),
    ("wer_csfleurs_hien.json", "CS-FLEURS Hindi-English read", "real, read"),
    ("wer_fleurs_kn.json", "FLEURS Kannada (monolingual)", "real, read"),
    ("wer_csfleurs_kaen.json", "CS-FLEURS Kannada-English", "**synthetic** (MMS-TTS)"),
]


def wer_table() -> str:
    rows = []
    for key, label, kind in WER_SETS:
        fname, _, sub = key.partition("#")
        d = load(fname)
        if not d:
            continue
        s = d.get("recording_level") if sub == "rec" else d
        if s is None:
            continue
        native = "hi" if "hi_words" in s and s.get("hi_words", 0) >= s.get("kn_words", 0) else "kn"
        n_utt = f"{d['utterances']:,}" if sub != "rec" else f"{s['recordings']} recordings"
        rows.append([label, kind, n_utt, f"{d.get('audio_hours', 0):.2f}", pct(s["wer"]), pct(s["twer"]),
                     pct(s.get(f"{native}_err")), pct(s.get("en_err")) if s.get("en_words") else "–",
                     pct(s.get("en_terr")) if s.get("en_words") else "–",
                     pct(d.get("lid_accuracy_kn_vs_hi")) if sub != "rec" else "–"])
    return table(["test set", "speech", "size", "hours", "WER", "translit-aware WER",
                  "Indic-script words wrong", "English words wrong (exact)", "English words wrong (translit-aware)",
                  "language ID (kn vs hi)"], rows, "ll" + "r" * 8)


LAT_RUNS = [
    ("latency_gpu.json", "**default**: LLM + TTS on GPU, STT on CPU, speculative start, first chunk after 3 words, streamed vocoder"),
    ("latency_gpu_no_spec.json", "no speculative start (turn starts at the endpoint)"),
    ("latency_gpu_words6.json", "first chunk after 6 words instead of 3"),
    ("latency_gpu_no_eager.json", "no eager first chunk (wait for a full sentence)"),
    ("latency_gpu_no_tts_stream.json", "no streamed vocoder (synthesise each chunk whole)"),
    ("latency_gpu_cpu_tts.json", "TTS on CPU instead of GPU"),
    ("latency_gpu_hang320.json", "endpoint after 320 ms of silence instead of 480"),
    ("latency_cpu.json", "everything on CPU (nanoserve fp32 on 4 threads)"),
]


def latency_table() -> str:
    rows = []
    for fname, label in LAT_RUNS:
        d = load(fname)
        if not d:
            continue
        s = d["summary"]
        def g(k, q="p50", s=s):
            return (s.get(k) or {}).get(q)
        st = s.get("stall_ms") or {}
        rows.append([label, str(s["turns"]), ms(g("client_e2e_ms")), ms(g("client_e2e_ms", "p95")),
                     pct(s.get("under_1s")), ms(g("stt_ms")), ms(g("llm_first_chunk_ms")), ms(g("tts_first_ms")),
                     ms(g("hold_ms")), pct(st.get("turns_with_stall"))])
    return table(["configuration", "turns", "p50 ms", "p95 ms", "under 1 s", "STT", "LLM to first chunk",
                  "TTS first audio", "held for endpoint", "replies with a gap"], rows)


def by_lang_table() -> str:
    d = load("latency_gpu.json")
    if not d:
        return ""
    rows = []
    for name, label in (("csfleurs_hien", "Hindi-English"), ("fleurs_kn", "Kannada")):
        s = d["by_set"].get(name)
        if not s:
            continue
        def g(k, q="p50", s=s):
            return (s.get(k) or {}).get(q)
        rows.append([label, str(s["turns"]), ms(g("client_e2e_ms")), ms(g("client_e2e_ms", "p95")),
                     pct(s.get("under_1s")), ms(g("llm_ttft_ms")), ms(g("llm_first_chunk_ms"))])
    return table(["language", "turns", "p50 ms", "p95 ms", "under 1 s", "LLM first token", "LLM to first chunk"], rows)


def stages_table() -> str:
    rows = []
    for fname, label in (("stages_cpu.json", "CPU"), ("stages_gpu.json", "GPU")):
        d = load(fname)
        if not d:
            continue
        if "stt" in d and label == "CPU":
            s = d["stt"]
            rows.append(["STT (IndicConformer-600M int8, ONNX Runtime)", f"CPU, {s['threads']} threads",
                         f"{s['ms']['p50']:.0f} ms per {s['audio_s']['p50']:.1f} s utterance", f"{s['rtf']:.3f}"])
        if "tts" in d:
            t = d["tts"]
            for lang in ("kn", "hi", "en"):
                if lang in t:
                    x = t[lang]
                    dev = "GPU" if str(t["device"]).startswith("cuda") else "CPU, 4 threads"
                    rows.append([f"TTS (MMS-TTS VITS, {lang})", dev,
                                 f"first audio {x['first_audio_ms']['p50']:.0f} ms, whole sentence {x['whole_sentence_ms']['p50']:.0f} ms",
                                 f"{x['rtf_whole']:.3f}"])
        if "llm" in d:
            for lang in ("kn", "hi", "en"):
                if lang in d["llm"]:
                    x = d["llm"][lang]
                    rows.append([f"LLM (Qwen2.5-0.5B on nanoserve, {lang} prompt)",
                                 "GPU, fp16" if label == "GPU" else "CPU fp32, 4 threads",
                                 f"first token {x['ttft_ms']['p50']:.0f} ms, {x['decode_tok_s']:.0f} tok/s",
                                 "–"])
        if "vad" in d and label == "CPU":
            rows.append(["VAD (Silero, ONNX)", "CPU, 1 thread", f"{d['vad']['ms_per_32ms_window']:.2f} ms per 32 ms window",
                         f"{d['vad']['ms_per_32ms_window'] / 32:.3f}"])
    return table(["stage", "device", "cost", "real-time factor"], rows, "llll")


def tokens_table() -> str:
    d = load("stages_cpu.json") or load("stages_dev.json")
    if not d or "tokens" not in d:
        return ""
    t = d["tokens"]
    names = {"en": "English", "hi": "Hindi", "kn": "Kannada"}
    rows = [[names[k], f"{t[k]['words']:,}", f"{t[k]['tokens_per_word']:.2f}",
             f"{t[k]['tokens_per_word'] / t['en']['tokens_per_word']:.1f}x"] for k in ("en", "hi", "kn") if k in t]
    return table(["words from the test references", "words", "Qwen2.5 tokens per word", "vs English"], rows)


def vram_table() -> str:
    d = load("vram_gpu.json")
    if not d:
        return ""
    names = {"llm": "nanoserve: Qwen2.5-0.5B fp16 weights, 4,096-token KV pool (48 MiB), CUDA context",
             "maatu": "maatu server: MMS-TTS x3 languages (fp32) on GPU, CUDA context"}
    idle, after = d.get("idle", {}), d.get("after_bench", {})
    rows = []
    for k, label in names.items():
        rows.append([label, ms(idle.get("per_process_mib", {}).get(k)), ms(after.get("per_process_mib", {}).get(k))])
    other_i = sum(v for k, v in idle.get("per_process_mib", {}).items() if k.startswith("other"))
    other_a = sum(v for k, v in after.get("per_process_mib", {}).items() if k.startswith("other"))
    rows.append(["desktop (compositor, browser, editor)", ms(other_i), ms(other_a)])
    named_i = sum(idle.get("per_process_mib", {}).values())
    named_a = sum(after.get("per_process_mib", {}).values())
    rows.append(["not attributed to any process (driver)", ms(idle.get("gpu_used_mib", 0) - named_i),
                 ms(after.get("gpu_used_mib", 0) - named_a)])
    rows.append(["**GPU total in use** (of 4,096)", ms(idle.get("gpu_used_mib")), ms(after.get("gpu_used_mib"))])
    return table(["process", "MiB at start", "MiB after 240 turns"], rows)


TABLES = {"vram": vram_table, "wer": wer_table, "latency": latency_table, "bylang": by_lang_table, "stages": stages_table,
          "tokens": tokens_table}


def main() -> None:
    out = {k: f() for k, f in TABLES.items()}
    if "--print" in sys.argv:
        for k, v in out.items():
            print(f"## {k}\n{v}\n")
        return
    readme = ROOT / "README.md"
    text = readme.read_text()
    for k, v in out.items():
        text = re.sub(rf"(<!-- table:{k} -->\n)(?:.*?\n)?(<!-- /table:{k} -->)",
                      lambda m, v=v: m.group(1) + (v + "\n" if v else "") + m.group(2), text, flags=re.S)
    readme.write_text(text)
    print("README tables updated")


if __name__ == "__main__":
    main()
