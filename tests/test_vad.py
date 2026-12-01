import numpy as np

from maatu.vad import SR, WINDOW, EndpointConfig, Endpointer, Event, SileroVAD

MS_PER_WINDOW = WINDOW * 1000 / SR  # 32 ms


def run(probs, cfg=None):
    ep = Endpointer(cfg or EndpointConfig())
    events = []
    for i, p in enumerate(probs):
        for ev in ep.update(p):
            events.append((i, ev))
    return ep, events


def windows(ms):
    return int(np.ceil(ms / MS_PER_WINDOW))


def test_speech_start_needs_min_speech():
    ep, ev = run([0, 0, 0.9, 0.9])            # 2 windows = 64 ms < 96 ms
    assert ev == []
    ep, ev = run([0, 0, 0.9, 0.9, 0.9])
    assert ev == [(4, Event.SPEECH_START)]


def test_preroll_and_start_index():
    cfg = EndpointConfig(preroll_ms=64)
    ep, ev = run([0] * 10 + [0.9] * 3, cfg)
    first_speech_sample = 10 * WINDOW
    assert ep.start == first_speech_sample - 2 * WINDOW


def test_pause_then_end_with_hangover():
    cfg = EndpointConfig(pause_ms=160, hangover_ms=480)
    probs = [0.9] * 10 + [0.0] * windows(480)
    ep, ev = run(probs, cfg)
    kinds = [e for _, e in ev]
    assert kinds == [Event.SPEECH_START, Event.PAUSE, Event.SPEECH_END]
    (i_pause, _), (i_end, _) = ev[1], ev[2]
    assert (i_pause - 9) * MS_PER_WINDOW >= 160
    assert (i_end - 9) * MS_PER_WINDOW >= 480
    assert ep.last_voiced_end == 10 * WINDOW
    assert not ep.in_speech


def test_resume_after_pause_cancels_and_continues():
    probs = [0.9] * 5 + [0.0] * windows(200) + [0.9] * 3 + [0.0] * windows(480)
    _, ev = run(probs)
    assert [e for _, e in ev] == [Event.SPEECH_START, Event.PAUSE, Event.RESUME, Event.PAUSE,
                                  Event.SPEECH_END]


def test_hysteresis_keeps_speech_through_dips():
    # 0.4 is below threshold but above neg_threshold: no silence counted mid-speech
    probs = [0.9] * 5 + [0.4] * 20 + [0.9] * 2
    ep, ev = run(probs)
    assert [e for _, e in ev] == [Event.SPEECH_START]
    assert ep.silence_run == 0


def test_max_utterance_forces_endpoint():
    cfg = EndpointConfig(max_utterance_s=1.0, preroll_ms=0)
    _, ev = run([0.9] * 40, cfg)
    kinds = [e for _, e in ev]
    assert kinds[:3] == [Event.SPEECH_START, Event.PAUSE, Event.SPEECH_END]
    assert ev[2][0] * MS_PER_WINDOW >= 1000 - MS_PER_WINDOW  # forced at ~1 s of speech


def test_silero_scores_silence_low():
    vad = SileroVAD()
    p = vad.probs(np.zeros(SR, dtype=np.float32))
    assert len(p) == SR // WINDOW and p.max() < 0.2
