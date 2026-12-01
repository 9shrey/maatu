"""Speech-to-text with AI4Bharat IndicConformer-600M (multilingual, 22 Indian languages).

The weights are the int8 dynamically-quantised ONNX copy of ai4bharat/indic-conformer-600m-
multilingual (MIT). The upstream repo ships `trust_remote_code` Python and a TorchScript
feature extractor; this module re-implements both (log-mel frontend in numpy, greedy CTC) so
that nothing downloaded is executed as code, and so the frontend is visible and testable.

Model layout: log-mel (80 bins, 10 ms hop) -> conformer encoder (8x subsampling, so one
output frame per 80 ms) -> one CTC projection over a joint 5,633-token vocabulary
(22 languages x 256 tokens + blank). Each language decodes under its own 257-entry mask.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 16000
N_FFT = 512
HOP = 160
WIN = 400
N_MELS = 80
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24
NORM_EPS = 1e-5
FRAME_S = 0.08
BLANK = 256
DEFAULT_REPO = "yashwork-byte/indic-conformer-600m-int8-onnx"


# ----------------------------------------------------------------------------- frontend
def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    """Slaney mel scale (librosa default, htk=False): linear below 1 kHz, log above."""
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz, logstep = 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz, logstep = 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS,
                   fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """(n_fft//2+1, n_mels) Slaney-normalised triangular filters, as librosa.filters.mel."""
    fmax = fmax or sr / 2
    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_pts = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_pts)
    ramps = mel_pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    w = np.maximum(0, np.minimum(lower, upper))
    w *= (2.0 / (mel_pts[2:n_mels + 2] - mel_pts[:n_mels]))[:, None]
    return w.T.astype(np.float32)


_FB = mel_filterbank()
_WINDOW = np.zeros(N_FFT, dtype=np.float64)
_WINDOW[(N_FFT - WIN) // 2:(N_FFT - WIN) // 2 + WIN] = np.hanning(WIN)  # symmetric Hann, centred


def log_mel(audio: np.ndarray) -> np.ndarray:
    """NeMo AudioToMelSpectrogramPreprocessor (eval mode) in numpy: pre-emphasis, centred STFT
    (reflect pad), power spectrum, Slaney mel, log, per-utterance per-feature normalisation.
    Returns (1, 80, T) float32 with T = len(audio)//160 + 1."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("mono audio expected")
    n = len(x)
    x = x - PREEMPH * np.concatenate([[0.0], x[:-1]])
    x = np.pad(x, N_FFT // 2, mode="reflect") if n > N_FFT // 2 else np.pad(x, N_FFT // 2)
    n_frames = 1 + n // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * _WINDOW
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=-1)) ** 2  # (T, 257)
    feats = np.log(power.astype(np.float32) @ _FB + LOG_GUARD).T  # (80, T)
    mean = feats.mean(axis=1, keepdims=True)
    var = ((feats - mean) ** 2).sum(axis=1, keepdims=True) / max(n_frames - 1, 1)
    std = np.sqrt(np.maximum(var, 5.9604644775390625e-08))
    return ((feats - mean) / (std + NORM_EPS)).astype(np.float32)[None]


# ----------------------------------------------------------------------------- model
@dataclass
class Transcript:
    text: str
    lang: str
    confidence: float          # mean per-frame max posterior under the chosen language
    audio_s: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    lang_scores: dict[str, float] = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        return sum(self.timings_ms.values()) / 1000 / max(self.audio_s, 1e-9)


def resolve_model_dir(repo_or_dir: str = DEFAULT_REPO) -> Path:
    p = Path(repo_or_dir).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_or_dir, allow_patterns=[
        "assets/encoder.onnx", "assets/ctc_decoder.onnx", "assets/vocab.json",
        "assets/language_masks.json", "config.json", "README.md"]))


class IndicConformerSTT:
    """Greedy-CTC IndicConformer. Not thread-safe per call ordering, but ONNX Runtime sessions
    are; the server serialises STT calls on one worker thread anyway."""

    def __init__(self, model_dir: str = DEFAULT_REPO, threads: int | None = None,
                 languages: tuple[str, ...] = ("kn", "hi"), device: str = "cpu"):
        import onnxruntime as ort

        d = resolve_model_dir(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or int(os.environ.get("MAATU_STT_THREADS", "4"))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        if device.startswith("cuda"):  # needs the onnxruntime-gpu build instead of onnxruntime
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("STT on cuda needs onnxruntime-gpu (pip install onnxruntime-gpu)")
            prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.device = device
        self.encoder = ort.InferenceSession(str(d / "assets" / "encoder.onnx"), opts, providers=prov)
        self.ctc = ort.InferenceSession(str(d / "assets" / "ctc_decoder.onnx"), opts, providers=prov)
        vocab = json.loads((d / "assets" / "vocab.json").read_text())
        masks = json.loads((d / "assets" / "language_masks.json").read_text())
        self.languages = tuple(languages)
        self.vocab = {k: vocab[k] for k in self.languages}
        # masks are boolean over the joint 5,633-token vocabulary; keep the selected indices
        self.masks = {k: np.flatnonzero(np.asarray(masks[k], dtype=bool)) for k in self.languages}

    # -- pieces, exposed for the benchmark's per-stage timing
    def encode(self, audio: np.ndarray, run_options=None) -> tuple[np.ndarray, int, dict[str, float]]:
        """`run_options` (onnxruntime.RunOptions) lets another thread abort a running pass by
        setting `terminate = True`; the server uses it to kill a stale partial transcript."""
        t0 = time.perf_counter()
        feats = log_mel(audio)
        t1 = time.perf_counter()
        out, lens = self.encoder.run(["outputs", "encoded_lengths"], {
            "audio_signal": feats, "length": np.array([feats.shape[-1]], dtype=np.int64)}, run_options)
        t2 = time.perf_counter()
        logits = self.ctc.run(["logprobs"], {"encoder_output": out}, run_options)[0][0]  # (T', 5633)
        t3 = time.perf_counter()
        n = int(lens[0])
        return logits[:n], n, {"frontend": (t1 - t0) * 1e3, "encoder": (t2 - t1) * 1e3,
                               "ctc": (t3 - t2) * 1e3}

    def _lang_logprobs(self, logits: np.ndarray, lang: str) -> np.ndarray:
        z = logits[:, self.masks[lang]].astype(np.float64)
        z = z - z.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    def decode(self, logits: np.ndarray, lang: str) -> tuple[str, float]:
        lp = self._lang_logprobs(logits, lang)
        best = lp.argmax(axis=-1)
        conf = float(np.exp(lp.max(axis=-1)).mean()) if len(lp) else 0.0
        keep = np.ones(len(best), dtype=bool)
        keep[1:] = best[1:] != best[:-1]
        toks = [int(t) for t in best[keep] if t != BLANK]
        vocab = self.vocab[lang]
        return "".join(vocab[t] for t in toks).replace("▁", " ").strip(), conf

    def lang_scores(self, logits: np.ndarray) -> dict[str, float]:
        """Language-ID score per candidate: mean over non-blank frames of the joint
        (unmasked) log-mass that the CTC head puts on that language's tokens. The encoder and
        CTC head run once; scoring a language is one masked logsumexp."""
        z = logits.astype(np.float64)
        z = z - z.max(axis=-1, keepdims=True)
        log_total = np.log(np.exp(z).sum(axis=-1))
        scores = {}
        for lang in self.languages:
            m = self.masks[lang][:BLANK]  # non-blank tokens of this language
            scores[lang] = np.log(np.exp(z[:, m]).sum(axis=-1)) - log_total
        # frames where every language is near-silent (blank dominates) carry no evidence
        stacked = np.stack([scores[k] for k in self.languages])
        informative = stacked.max(axis=0) > np.log(0.1)
        if informative.any():
            return {k: float(scores[k][informative].mean()) for k in self.languages}
        return {k: float(scores[k].mean()) for k in self.languages}

    def transcribe(self, audio: np.ndarray, lang: str = "auto", run_options=None) -> Transcript:
        audio = np.asarray(audio, dtype=np.float32)
        logits, n, tm = self.encode(audio, run_options)
        t0 = time.perf_counter()
        scores: dict[str, float] = {}
        if lang == "auto":
            scores = self.lang_scores(logits)
            lang = max(scores, key=lambda k: scores[k])
        text, conf = self.decode(logits, lang)
        tm["decode"] = (time.perf_counter() - t0) * 1e3
        return Transcript(text, lang, conf, len(audio) / SR, tm, scores)

    def warmup(self) -> None:
        self.transcribe(np.zeros(SR, dtype=np.float32), lang=self.languages[0])
