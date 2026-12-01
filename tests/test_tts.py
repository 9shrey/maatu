"""Chunked vocoding must reproduce a single full vocoder pass (tested with a small stand-in
HiFi-GAN: dilated convs over latent frames, then 256x upsampling)."""
import threading

import numpy as np
import pytest
import torch
from torch import nn

from maatu.tts import CONTEXT, HOP, MMSTTS, clean_run


class FakeVocoder(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(
            nn.Conv1d(192, 16, 7, padding=3), nn.LeakyReLU(0.1),
            nn.Conv1d(16, 16, 3, padding=3, dilation=3), nn.LeakyReLU(0.1),  # receptive field +-6
            nn.ConvTranspose1d(16, 1, HOP, stride=HOP),
        )

    def forward(self, spec, g=None):
        return self.net(spec)


class FakeVits:
    def __call__(self, input_ids=None, **_):
        class Out:
            pass
        o = Out()
        g = torch.Generator().manual_seed(int(input_ids.sum()))
        o.spectrogram = torch.randn(1, 192, 5 * input_ids.shape[-1], generator=g)
        return o


class FakeTok:
    def __call__(self, text, return_tensors="pt"):
        class Enc(dict):
            def to(self, device):
                return self
        return Enc(input_ids=torch.tensor([[ord(c) % 50 for c in text]]))


def fake_tts():
    t = MMSTTS.__new__(MMSTTS)
    t.torch, t.device, t.seed, t._lock = torch, "cpu", 0, threading.Lock()
    t.models = {k: FakeVits() for k in ("kn", "hi", "en")}
    t.tokenizers = {k: FakeTok() for k in ("kn", "hi", "en")}
    t.vocoders = {k: FakeVocoder().eval() for k in ("kn", "hi", "en")}
    return t


def test_chunked_vocoding_equals_full_pass():
    t = fake_tts()
    spec = t.latent("ನಮಸ್ಕಾರ ಬೆಂಗಳೂರು", "kn")
    full = t.vocode(spec, "kn", context=0)
    pieces = list(t.stream("ನಮಸ್ಕಾರ ಬೆಂಗಳೂರು", "kn", first_frames=7, chunk_frames=20))
    assert len(pieces) > 2
    assert len(pieces[0]) == 7 * HOP              # small first piece: fast first audio
    np.testing.assert_allclose(np.concatenate(pieces), full, atol=1e-5)


def test_chunks_without_context_would_click():
    t = fake_tts()
    spec = t.latent("hello there friend", "en")
    full = t.vocode(spec, "en", context=0)
    cut = np.concatenate([t.vocode(spec, "en", a, a + 10, context=0) for a in range(0, spec.shape[-1], 10)])
    assert np.abs(cut - full).max() > 1e-3          # so CONTEXT matters
    assert CONTEXT >= 6


def test_runs_route_scripts_to_voices_and_spell_numbers():
    t = fake_tts()
    # digits join the run they follow, so "train 6" is read by the English voice
    assert t.runs("आपकी train 6 बजे है", "hi") == [("hi", "आपकी"), ("en", "train six"), ("hi", "बजे है")]
    assert t.runs("6 बजे train है", "hi") == [("hi", "छह बजे"), ("en", "train"), ("hi", "है")]


@pytest.mark.parametrize("text,lang,out", [
    ("Hello, World! 2", "en", "hello world two"),
    ("ನಮಸ್ಕಾರ!!", "kn", "ನಮಸ್ಕಾರ"),
    ("नमस्ते। 5", "hi", "नमस्ते पाँच"),
])
def test_clean_run(text, lang, out):
    assert clean_run(text, lang) == out
