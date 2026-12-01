"""Fakes for the three models, so the pipeline and server can be tested without weights."""
import asyncio
import os

import numpy as np
import pytest

from maatu.llm import LLMConfig
from maatu.stt import Transcript


def pytest_collection_modifyitems(config, items):
    if os.environ.get("MAATU_MODEL_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="needs model downloads; set MAATU_MODEL_TESTS=1")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)


class EnergyVAD:
    """Stand-in for Silero: speech iff the window is louder than -40 dBFS."""

    def __init__(self, *a, **k):
        pass

    def reset(self):
        pass

    def __call__(self, window):
        return 1.0 if float(np.sqrt(np.mean(window ** 2))) > 0.01 else 0.0


class FakeSTT:
    def __init__(self, text="नमस्ते दुनिया", lang="hi"):
        self.text, self.lang, self.calls = text, lang, 0

    def transcribe(self, audio, lang="auto", run_options=None):
        self.calls += 1
        return Transcript(self.text, self.lang if lang == "auto" else lang, 0.9, len(audio) / 16000,
                          {"encoder": 1.0}, {})


class FakeTTS:
    sample_rate = 16000

    def __init__(self, piece_s=0.5, pieces=2):
        self.piece = np.full(int(piece_s * 16000), 0.1, dtype=np.float32)
        self.pieces = pieces
        self.texts = []

    def stream(self, text, lang=None):
        self.texts.append(text)
        for _ in range(self.pieces):
            yield self.piece

    def synthesize(self, text, lang=None):
        class S:
            audio = np.concatenate([self.piece] * self.pieces)
        self.texts.append(text)
        return S()


class FakeLLM:
    def __init__(self, reply="ठीक है, मैं मदद करता हूँ। और कुछ?", delay=0.0, fail=False):
        self.cfg = LLMConfig(base_url="http://fake/v1")
        self.reply, self.delay, self.fail = reply, delay, fail
        self.started = self.cancelled = 0
        self.messages = []

    async def stream(self, messages):
        self.started += 1
        self.messages.append(messages)
        if self.fail:
            raise RuntimeError("LLM server returned 500: boom")
        try:
            for w in self.reply.split(" "):
                await asyncio.sleep(self.delay)
                yield w + " "
        except asyncio.CancelledError:
            self.cancelled += 1
            raise

    async def warmup(self):
        pass

    async def aclose(self):
        pass


def tone(seconds, amp=0.3, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds, sr=16000):
    return np.zeros(int(seconds * sr), dtype=np.float32)
