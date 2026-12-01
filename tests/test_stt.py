"""STT frontend and decoding logic, without downloading the 650 MB model."""
from pathlib import Path

import numpy as np
import pytest

from maatu.stt import BLANK, IndicConformerSTT, log_mel, mel_filterbank

FIX = Path(__file__).parent / "fixtures" / "logmel_ref.npz"


def test_log_mel_matches_ai4bharat_torchscript_frontend():
    # reference produced once by the model's own preprocessor.ts (see README)
    ref = np.load(FIX)
    out = log_mel(ref["audio"])
    assert out.shape == ref["feats"].shape == (1, 80, len(ref["audio"]) // 160 + 1)
    assert np.abs(out - ref["feats"]).max() < 5e-4


def test_mel_filterbank_shape_and_coverage():
    fb = mel_filterbank()
    assert fb.shape == (257, 80)
    assert (fb >= 0).all()
    assert (fb.sum(axis=0) > 0).all()   # every mel band has support


def _fake_stt(vocab_size=257, langs=("kn", "hi")):
    stt = IndicConformerSTT.__new__(IndicConformerSTT)
    stt.languages = langs
    joint = len(langs) * 256 + 1
    stt.masks = {}
    stt.vocab = {}
    for i, lang in enumerate(langs):
        idx = list(range(i * 256, (i + 1) * 256)) + [joint - 1]  # blank shared, last
        stt.masks[lang] = np.array(idx)
        stt.vocab[lang] = [f"▁{lang}{t}" if t % 2 == 0 else f"{lang}{t}" for t in range(256)] + ["<b>"]
    return stt, joint


def test_ctc_greedy_decode_collapses_repeats_and_blanks():
    stt, joint = _fake_stt()
    seq = [2, 2, BLANK, 3, BLANK, BLANK, 4, 4]   # local (masked) ids for "hi"
    logits = np.full((len(seq), joint), -10.0, dtype=np.float32)
    for t, tok in enumerate(seq):
        logits[t, stt.masks["hi"][tok]] = 10.0
    text, conf = stt.decode(logits, "hi")
    assert text == "hi2hi3 hi4"
    assert conf > 0.99


def test_language_id_prefers_language_with_more_mass():
    stt, joint = _fake_stt()
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1, size=(20, joint)).astype(np.float32)
    logits[:, stt.masks["kn"][:256]] += 3.0  # Kannada tokens get more mass
    scores = stt.lang_scores(logits)
    assert scores["kn"] > scores["hi"]


@pytest.mark.models
def test_real_model_transcribes_silence_to_nothing():
    stt = IndicConformerSTT()
    tr = stt.transcribe(np.zeros(16000, dtype=np.float32), "hi")
    assert tr.text == ""
