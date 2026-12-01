"""Per-stage cost, each stage measured alone (warm, back-to-back), so stage numbers are not
mixed up with contention from the others.

  python scripts/bench_stages.py --name cpu --tts-device cpu
  python scripts/bench_stages.py --name gpu --tts-device cuda --llm-url http://127.0.0.1:8000/v1

  stt   IndicConformer on 30 real 2-7 s utterances: ms per utterance and real-time factor
  tts   MMS-TTS on reply-length sentences: time to first audio (streamed) and real-time factor
  llm   TTFT and decode rate through the OpenAI-compatible endpoint, Hindi/Kannada/English prompts
  vad   Silero cost per 32 ms window
  tokens  Qwen2.5 tokenizer: tokens per word for each language (why Indic replies are slower)

Writes results/stages_<name>.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# reply-length sentences in the shape the LLM produces (written for this benchmark)
TTS_SENTENCES = {
    "kn": ["ನಮಸ್ಕಾರ, ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?",
           "ನಾಳೆ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಸ್ವಲ್ಪ ಮಳೆ ಬರುವ ಸಾಧ್ಯತೆ ಇದೆ.",
           "ಮೆಟ್ರೋ ಬೆಳಿಗ್ಗೆ ಐದು ಗಂಟೆಯಿಂದ ಶುರುವಾಗುತ್ತದೆ.",
           "ನಿಮ್ಮ appointment ನಾಳೆ ಹತ್ತು ಗಂಟೆಗೆ confirm ಆಗಿದೆ."],
    "hi": ["नमस्ते, मैं आपकी क्या मदद कर सकता हूँ?",
           "कल सुबह डॉक्टर का appointment दस बजे है।",
           "आपका phone बार बार hang हो रहा है तो उसे एक बार restart कीजिए।",
           "मेट्रो सुबह पाँच बजे से चलती है।"],
    "en": ["Hello, how can I help you today?",
           "Your appointment is confirmed for ten tomorrow morning.",
           "The metro starts running at five in the morning.",
           "Please restart your phone once and try again."],
}
LLM_PROMPTS = {
    "kn": ["ನಮಸ್ಕಾರ, ನಾಳೆ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಮಳೆ ಬರುತ್ತಾ?", "ನನಗೆ ಒಂದು ಒಳ್ಳೆ ದೋಸೆ ಹೋಟೆಲ್ suggest ಮಾಡಿ"],
    "hi": ["नमस्ते, मुझे कल सुबह doctor का appointment book करना है", "मेरा phone बार बार hang हो रहा है, क्या करूँ?"],
    "en": ["How do I reach Majestic from Whitefield by metro?", "What should I carry for a day trip to Nandi Hills?"],
}


def stats(xs: list[float]) -> dict:
    a = np.asarray(xs, dtype=float)
    return {"p50": round(float(np.median(a)), 1), "p95": round(float(np.percentile(a, 95)), 1),
            "mean": round(float(a.mean()), 1)}


def bench_stt(n: int, threads: int) -> dict:
    from maatu.stt import IndicConformerSTT

    rows = [json.loads(line) for line in open(ROOT / "data/manifests/csfleurs_hien.jsonl", encoding="utf-8")]
    audios = []
    for r in rows:
        a, _ = sf.read(ROOT / r["audio"], dtype="float32")
        if 2.0 <= len(a) / 16000 <= 7.0:
            audios.append(a)
        if len(audios) == n:
            break
    stt = IndicConformerSTT(threads=threads)
    stt.warmup()
    stt.transcribe(audios[0], "hi")
    ms, rtf, parts = [], [], {"frontend": [], "encoder": [], "ctc": [], "decode": []}
    for a in audios:
        t0 = time.perf_counter()
        tr = stt.transcribe(a, "auto")
        dt = (time.perf_counter() - t0) * 1e3
        ms.append(dt)
        rtf.append(dt / 1e3 / (len(a) / 16000))
        for k in parts:
            parts[k].append(tr.timings_ms[k])
    durs = [len(a) / 16000 for a in audios]
    return {"device": "cpu (onnxruntime int8)", "threads": threads, "utterances": len(audios),
            "audio_s": stats(durs), "ms": stats(ms), "rtf": round(float(np.mean(rtf)), 3),
            "parts_ms_mean": {k: round(float(np.mean(v)), 1) for k, v in parts.items()},
            "ms_per_audio_s": round(float(np.sum(ms) / np.sum(durs)), 1)}


def bench_tts(device: str, threads: int) -> dict:
    import torch

    from maatu.tts import MMSTTS

    tts = MMSTTS(device=device, threads=threads)
    tts.warmup()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    out = {"device": device}
    for lang, sents in TTS_SENTENCES.items():
        first, full, rtf_s, rtf_f = [], [], [], []
        for _ in range(3):
            for s in sents:
                t0 = time.perf_counter()
                pieces = []
                for p in tts.stream(s, lang):
                    if not pieces:
                        first.append((time.perf_counter() - t0) * 1e3)
                    pieces.append(p)
                dt = time.perf_counter() - t0
                dur = sum(len(p) for p in pieces) / 16000
                rtf_s.append(dt / dur)
                t0 = time.perf_counter()
                sp = tts.synthesize(s, lang)
                full.append((time.perf_counter() - t0) * 1e3)
                rtf_f.append(full[-1] / 1e3 / sp.duration_s)
        out[lang] = {"first_audio_ms": stats(first), "whole_sentence_ms": stats(full),
                     "rtf_streamed": round(float(np.mean(rtf_s)), 3), "rtf_whole": round(float(np.mean(rtf_f)), 3)}
    if device.startswith("cuda"):
        out["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        out["weights_mib"] = round(sum(p.numel() * p.element_size() for m in tts.models.values()
                                       for p in m.parameters()) / 2**20 + sum(
            p.numel() * p.element_size() for v in tts.vocoders.values() for p in v.parameters()) / 2**20)
    return out


async def bench_llm(url: str, model: str, reps: int) -> dict:
    from tokenizers import Tokenizer

    from maatu.llm import ChatLLM, LLMConfig, build_messages

    tok = Tokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    llm = ChatLLM(LLMConfig(base_url=url, model=model, max_tokens=64, temperature=0.0))
    await llm.warmup()
    out = {"url": url, "model": model}
    for lang, prompts in LLM_PROMPTS.items():
        ttft, rate, ntok = [], [], []
        for _ in range(reps):
            for p in prompts:
                msgs = build_messages(llm.cfg, [], p, lang)
                t0 = time.perf_counter()
                first, text = None, ""
                async for d in llm.stream(msgs):
                    if first is None:
                        first = time.perf_counter()
                    text += d
                t1 = time.perf_counter()
                n = len(tok.encode(text).ids)
                ttft.append((first - t0) * 1e3)
                if n > 1:
                    rate.append((n - 1) / (t1 - first))
                ntok.append(n)
        out[lang] = {"ttft_ms": stats(ttft), "decode_tok_s": round(float(np.mean(rate)), 1),
                     "reply_tokens_mean": round(float(np.mean(ntok)), 1)}
    await llm.aclose()
    return out


def bench_vad() -> dict:
    from maatu.vad import WINDOW, SileroVAD

    vad = SileroVAD()
    x = np.random.default_rng(0).normal(0, 0.05, WINDOW * 500).astype(np.float32)
    vad.probs(x[: WINDOW * 20])
    t0 = time.perf_counter()
    vad.probs(x)
    return {"ms_per_32ms_window": round((time.perf_counter() - t0) * 1e3 / 500, 3)}


def bench_tokens() -> dict:
    from tokenizers import Tokenizer

    from maatu.text import char_script, normalize_for_wer

    tok = Tokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    words = {"hi": [], "kn": [], "en": []}
    for name in ("csfleurs_hien", "fleurs_kn"):
        for line in open(ROOT / f"data/manifests/{name}.jsonl", encoding="utf-8"):
            for w in normalize_for_wer(json.loads(line)["text"]).split():
                s = next((char_script(c) for c in w if char_script(c)), None)
                if s in words:
                    words[s].append(w)
    out = {}
    for s, ws in words.items():
        n = sum(len(tok.encode(" " + w, add_special_tokens=False).ids) for w in ws)
        out[s] = {"words": len(ws), "tokens_per_word": round(n / max(len(ws), 1), 2)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--only", nargs="*", default=["stt", "tts", "llm", "vad", "tokens"])
    ap.add_argument("--tts-device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--llm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    path = ROOT / "results" / f"stages_{a.name}.json"
    out = json.loads(path.read_text()) if path.exists() else {"name": a.name}
    if "vad" in a.only:
        out["vad"] = bench_vad()
    if "tokens" in a.only:
        out["tokens"] = bench_tokens()
    if "stt" in a.only:
        out["stt"] = bench_stt(a.n, a.threads)
    if "tts" in a.only:
        out["tts"] = bench_tts(a.tts_device, a.threads)
    if "llm" in a.only:
        out["llm"] = asyncio.run(bench_llm(a.llm_url, a.llm_model, a.reps))
    out["date"] = time.strftime("%Y-%m-%d %H:%M")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
