"""Silero VAD (ONNX, run with numpy) plus a turn-endpointing state machine.

The model scores 32 ms windows (512 samples at 16 kHz) and keeps an LSTM state between calls,
so one `SileroVAD` instance belongs to one audio stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

SR = 16000
WINDOW = 512  # samples per VAD window (32 ms)
CONTEXT = 64  # samples of left context the v5 model expects in front of each window


def _model_path() -> Path:
    """The MIT-licensed ONNX file bundled with the `silero-vad` package (located without
    importing the package, which would pull in torch)."""
    import importlib.util

    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("pip install silero-vad (for its ONNX model file)")
    return Path(list(spec.submodule_search_locations)[0]) / "data" / "silero_vad.onnx"


class SileroVAD:
    def __init__(self, path: str | Path | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path or _model_path()), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        """Speech probability for one 512-sample float32 window in [-1, 1]."""
        if window.shape != (WINDOW,):
            raise ValueError(f"expected {WINDOW} samples, got {window.shape}")
        x = np.concatenate([self._context, window[None, :].astype(np.float32)], axis=1)
        out, self._state = self.session.run(None, {"input": x, "state": self._state,
                                                   "sr": np.array(SR, dtype=np.int64)})
        self._context = x[:, -CONTEXT:]
        return float(out[0, 0])

    def probs(self, audio: np.ndarray) -> np.ndarray:
        """Score a whole clip window by window (trailing partial window dropped)."""
        self.reset()
        n = len(audio) // WINDOW
        return np.array([self(audio[i * WINDOW:(i + 1) * WINDOW]) for i in range(n)], dtype=np.float32)


def last_voiced_sample(audio: np.ndarray, vad: SileroVAD | None = None, threshold: float = 0.5) -> int:
    """End (exclusive, in samples) of the last window the VAD calls speech, or 0 if none.
    Used by the benchmark to define "speech end" for a test utterance."""
    p = (vad or SileroVAD()).probs(audio)
    idx = np.nonzero(p >= threshold)[0]
    return int((idx[-1] + 1) * WINDOW) if len(idx) else 0


class Event(str, Enum):
    SPEECH_START = "speech_start"
    PAUSE = "pause"            # silence long enough to start speculative work
    RESUME = "resume"          # speech came back after a PAUSE: cancel speculation
    SPEECH_END = "speech_end"  # endpoint confirmed: the turn is over


@dataclass
class EndpointConfig:
    threshold: float = 0.5        # prob >= threshold: speech
    neg_threshold: float = 0.35   # prob < neg_threshold: silence (hysteresis between the two)
    min_speech_ms: int = 96       # speech must last this long to open a turn (3 windows)
    pause_ms: int = 160           # silence before a PAUSE event (speculative start)
    hangover_ms: int = 480        # silence before SPEECH_END (turn is over)
    preroll_ms: int = 256         # audio kept from before speech start
    max_utterance_s: float = 20.0  # force an endpoint on very long turns


@dataclass
class Endpointer:
    """Feeds VAD probabilities, emits turn events and tracks utterance boundaries in samples.

    Times are in samples of the input stream (stream time), so the logic is deterministic and
    testable without a clock. The server maps stream time to wall time.
    """

    cfg: EndpointConfig = field(default_factory=EndpointConfig)
    in_speech: bool = False
    paused: bool = False
    speech_run: int = 0     # consecutive speech windows while idle
    silence_run: int = 0    # consecutive non-speech windows while in speech
    pos: int = 0            # samples consumed so far
    start: int = 0          # utterance start (incl. preroll), samples
    last_voiced_end: int = 0  # end of the last speech window, samples

    def _ms(self, windows: int) -> float:
        return windows * WINDOW * 1000 / SR

    def update(self, prob: float) -> list[Event]:
        ev: list[Event] = []
        c = self.cfg
        self.pos += WINDOW
        if not self.in_speech:
            if prob >= c.threshold:
                self.speech_run += 1
                if self._ms(self.speech_run) >= c.min_speech_ms:
                    self.in_speech = True
                    self.paused = False
                    self.silence_run = 0
                    first = self.pos - self.speech_run * WINDOW
                    self.start = max(0, first - int(c.preroll_ms * SR / 1000))
                    self.last_voiced_end = self.pos
                    ev.append(Event.SPEECH_START)
            else:
                self.speech_run = 0
            return ev

        if prob >= c.threshold or (prob >= c.neg_threshold and self.silence_run == 0):
            self.last_voiced_end = self.pos
            if self.paused:
                ev.append(Event.RESUME)
                self.paused = False
            self.silence_run = 0
        else:
            self.silence_run += 1
            sil_ms = self._ms(self.silence_run)
            if not self.paused and sil_ms >= c.pause_ms:
                self.paused = True
                ev.append(Event.PAUSE)
            if sil_ms >= c.hangover_ms:
                ev.append(Event.SPEECH_END)
                self._close()
                return ev
        if (self.pos - self.start) / SR >= c.max_utterance_s:
            if not self.paused:
                ev.append(Event.PAUSE)
            ev.append(Event.SPEECH_END)
            self._close()
        return ev

    def _close(self) -> None:
        self.in_speech = False
        self.paused = False
        self.speech_run = 0
        self.silence_run = 0
