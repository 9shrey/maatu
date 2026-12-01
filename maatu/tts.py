"""Text-to-speech with Meta MMS-TTS (VITS, one small model per language).

MMS-TTS is non-autoregressive (a whole chunk in one forward pass), ~36M parameters per
language, and fast enough on CPU that TTS can stay off the 4 GB GPU. Its weaknesses are
measured in the README: one voice per language (a different speaker for each), no
punctuation in the vocabulary, and no code-mixing inside one model. Code-mixed text is
therefore cut into script runs and each run is spoken by the matching language's model.

Weights: facebook/mms-tts-{kan,hin,eng}, CC BY-NC 4.0 (non-commercial).
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from .numbers import spell_numbers
from .text import DEVANAGARI, KANNADA, LATIN, dominant_script, script_runs

REPOS = {KANNADA: "facebook/mms-tts-kan", DEVANAGARI: "facebook/mms-tts-hin", LATIN: "facebook/mms-tts-eng"}
SR = 16000
GAP_S = 0.06  # silence inserted between script runs


@dataclass
class Speech:
    audio: np.ndarray  # float32 mono at SR
    sample_rate: int
    text: str
    runs: list[tuple[str, str]]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sample_rate

    @property
    def rtf(self) -> float:
        return self.timings_ms.get("synth", 0.0) / 1000 / max(self.duration_s, 1e-9)


_KEEP = {
    KANNADA: re.compile(r"[^ಀ-೿\s'-]"),
    DEVANAGARI: re.compile(r"[^ऀ-ॿ\s'-]"),
    LATIN: re.compile(r"[^a-z\s'-]"),
}


def clean_run(text: str, lang: str) -> str:
    text = spell_numbers(text, lang)
    if lang == LATIN:
        text = text.lower()
    text = text.replace("।", " ").replace("॥", " ")
    text = _KEEP[lang].sub(" ", text)
    return re.sub(r"\s+", " ", text).strip(" -'")


HOP = 256          # waveform samples per latent frame (upsample rates 8*8*2*2)
CONTEXT = 16       # latent frames of context each side of a chunk: makes chunked == full
FIRST_FRAMES = 24  # first chunk: 24 frames = 384 ms of audio, so playback starts early
CHUNK_FRAMES = 128  # later chunks: 2 s of audio, so the 2*CONTEXT overlap costs ~25%


def _latent_only_cls():
    from torch import nn

    class LatentOnly(nn.Module):
        """Stand-in for VitsModel.decoder: lets the model run text encoder, duration predictor
        and flow, and hands back the latent spectrogram instead of vocoding it."""

        def forward(self, spectrogram, speaker_embeddings=None):
            return spectrogram.new_zeros(spectrogram.shape[0], 1, 1)

    return LatentOnly



class MMSTTS:
    """`synthesize` returns a whole chunk of speech; `stream` yields it in pieces as the
    HiFi-GAN vocoder (about 95% of VITS compute) works through the latent left to right."""

    def __init__(self, device: str = "cpu", threads: int | None = None,
                 languages: tuple[str, ...] = (KANNADA, DEVANAGARI, LATIN), seed: int = 0):
        import torch

        self.torch = torch
        self.device = device
        self.seed = seed
        if device == "cpu":
            torch.set_num_threads(threads or int(os.environ.get("MAATU_TTS_THREADS", "4")))
        self.models: dict[str, object] = {}
        self.vocoders: dict[str, object] = {}
        self.tokenizers: dict[str, object] = {}
        self._lock = threading.Lock()
        for lang in languages:
            self._load(lang)

    def _load(self, lang: str) -> None:
        from transformers import AutoTokenizer, VitsModel

        repo = REPOS[lang]
        self.tokenizers[lang] = AutoTokenizer.from_pretrained(repo)
        model = VitsModel.from_pretrained(repo, use_safetensors=True).to(self.device).eval()
        self.vocoders[lang] = model.decoder
        model.decoder = _latent_only_cls()()
        self.models[lang] = model

    def latent(self, text: str, lang: str):
        """(1, 192, T) latent spectrogram for one single-script run, or None if empty."""
        torch = self.torch
        inputs = self.tokenizers[lang](text, return_tensors="pt").to(self.device)
        if inputs["input_ids"].shape[-1] <= 1:
            return None
        torch.manual_seed(self.seed)  # VITS samples its noise from the global RNG
        with torch.inference_mode():
            return self.models[lang](**inputs).spectrogram

    def vocode(self, spec, lang: str, start: int = 0, end: int | None = None,
               context: int = CONTEXT) -> np.ndarray:
        """Waveform for latent frames [start, end), computed from frames widened by `context`
        on each side and trimmed back, so concatenated chunks equal one full pass."""
        T = spec.shape[-1]
        end = T if end is None else min(end, T)
        lo, hi = max(0, start - context), min(T, end + context)
        with self.torch.inference_mode():
            w = self.vocoders[lang](spec[:, :, lo:hi])[0, 0]
        w = w.float().cpu().numpy()
        off = (start - lo) * HOP
        return w[off:off + (end - start) * HOP]

    def _synth_run(self, text: str, lang: str) -> np.ndarray:
        spec = self.latent(text, lang)
        if spec is None:
            return np.zeros(0, dtype=np.float32)
        return self.vocode(spec, lang, context=0)

    def synthesize(self, text: str, lang: str | None = None) -> Speech:
        """Speak `text`. `lang` is the matrix language (the reply language); runs in other
        scripts use their own voice. Unknown characters are dropped."""
        t0 = time.perf_counter()
        runs = self.runs(text, lang)
        t1 = time.perf_counter()
        pieces: list[np.ndarray] = []
        gap = np.zeros(int(GAP_S * SR), dtype=np.float32)
        with self._lock:
            for i, (voice, run) in enumerate(runs):
                if i:
                    pieces.append(gap)
                pieces.append(self._synth_run(run, voice))
        t2 = time.perf_counter()
        audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        return Speech(audio, SR, text, runs, {"normalize": (t1 - t0) * 1e3, "synth": (t2 - t1) * 1e3})

    def runs(self, text: str, lang: str | None = None) -> list[tuple[str, str]]:
        matrix = lang or dominant_script(text)
        out = []
        for script, run in script_runs(text, default=matrix):
            voice = script if script in self.models else matrix
            cleaned = clean_run(run, voice)
            if cleaned:
                out.append((voice, cleaned))
        return out

    def stream(self, text: str, lang: str | None = None, first_frames: int = FIRST_FRAMES,
               chunk_frames: int = CHUNK_FRAMES) -> Iterator[np.ndarray]:
        """Yield float32 audio pieces for `text`. The first piece covers `first_frames` latent
        frames; later pieces `chunk_frames`. Holds the model lock per piece, not per text, so a
        cancelled turn releases the CPU/GPU within one chunk."""
        gap = np.zeros(int(GAP_S * SR), dtype=np.float32)
        for i, (voice, run) in enumerate(self.runs(text, lang)):
            with self._lock:
                spec = self.latent(run, voice)
            if spec is None:
                continue
            if i:
                yield gap
            T = spec.shape[-1]
            a, size = 0, first_frames
            while a < T:
                b = min(T, a + size)
                if T - b < size // 2:  # do not leave a tiny tail chunk
                    b = T
                with self._lock:
                    piece = self.vocode(spec, voice, a, b)
                yield piece  # outside the lock: the consumer may take its time
                a, size = b, chunk_frames

    def warmup(self) -> None:
        for lang, sample in ((KANNADA, "ನಮಸ್ಕಾರ"), (DEVANAGARI, "नमस्ते"), (LATIN, "hello")):
            if lang in self.models:
                self.synthesize(sample, lang)
