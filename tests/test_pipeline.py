import asyncio
import struct

import numpy as np
from conftest import EnergyVAD, FakeLLM, FakeSTT, FakeTTS, silence, tone

from maatu.pipeline import Engines, PipelineConfig, Session


class Recorder:
    def __init__(self):
        self.events, self.audio = [], []

    def emit(self, ev):
        self.events.append(ev)

    def send_audio(self, turn, pcm):
        self.audio.append((turn, pcm))

    def types(self):
        return [e["type"] for e in self.events]


def make(cfg=None, llm=None, tts=None, stt=None):
    rec = Recorder()
    eng = Engines(stt or FakeSTT(), tts or FakeTTS(), llm or FakeLLM())
    s = Session(eng, cfg or PipelineConfig(), rec.emit, rec.send_audio)
    s.vad = EnergyVAD()
    return s, rec, eng


async def feed(s, audio, chunk=320):
    for i in range(0, len(audio), chunk):
        await s.feed(audio[i:i + chunk])


async def settle(s):
    if s.turn and s.turn.task:
        try:
            await asyncio.wait_for(asyncio.shield(s.turn.task), 5)
        except asyncio.CancelledError:
            pass


def test_full_turn_without_speculation():
    async def go():
        s, rec, eng = make(PipelineConfig(speculative=False, partials=False))
        await feed(s, np.concatenate([silence(0.3), tone(1.0), silence(0.7)]))
        await settle(s)
        return s, rec, eng

    s, rec, eng = asyncio.run(go())
    t = rec.types()
    assert t.index("final") < t.index("assistant_delta") < t.index("turn_metrics")
    m = [e for e in rec.events if e["type"] == "turn_metrics"][0]
    assert m["speculative"] is False and m["e2e_ms"] >= 0
    assert m["transcript"] == "नमस्ते दुनिया"
    assert rec.audio and all(turn == m["turn"] for turn, _ in rec.audio)
    # history records the exchange for the next turn
    assert s.history[0] == {"role": "user", "content": "नमस्ते दुनिया"}


def test_speculative_turn_holds_audio_until_endpoint():
    async def go():
        cfg = PipelineConfig(partials=False)  # pause 160 ms, hangover 480 ms
        s, rec, eng = make(cfg)
        await feed(s, np.concatenate([tone(1.0), silence(0.25)]))  # PAUSE, not yet END
        await asyncio.sleep(0.2)          # fake models finish the whole turn meanwhile
        held_audio, held_types = list(rec.audio), rec.types()
        await feed(s, silence(0.4))       # reach the hangover: SPEECH_END releases it
        await settle(s)
        return s, rec, held_audio, held_types

    s, rec, held_audio, held_types = asyncio.run(go())
    assert held_audio == [] and "final" not in held_types
    m = [e for e in rec.events if e["type"] == "turn_metrics"][0]
    assert m["speculative"] is True
    assert m["timeline_ms"]["stt_start"] < m["timeline_ms"]["endpoint"]  # STT ran during the hangover
    assert m["hold_ms"] > 0
    assert s.stats["speculative_started"] == 1 and s.stats["speculative_cancelled"] == 0


def test_resume_after_pause_discards_speculative_turn():
    async def go():
        llm = FakeLLM(delay=0.01)
        s, rec, eng = make(PipelineConfig(partials=False), llm=llm)
        await feed(s, np.concatenate([tone(0.6), silence(0.25), tone(0.5), silence(0.7)]))
        await settle(s)
        return s, rec

    s, rec = asyncio.run(go())
    assert s.stats["speculative_started"] == 2
    assert s.stats["speculative_cancelled"] == 1
    assert rec.types().count("turn_metrics") == 1
    assert rec.types().count("final") == 1


def test_barge_in_interrupts_speaking_assistant():
    async def go():
        tts = FakeTTS(piece_s=2.0, pieces=2)   # 4 s of reply audio per chunk
        s, rec, eng = make(PipelineConfig(partials=False), tts=tts)
        await feed(s, np.concatenate([tone(0.8), silence(0.7)]))
        await settle(s)
        first_turn = s.turn.id
        assert s._bot_active()               # reply audio is still "playing"
        await feed(s, tone(0.3))             # caller talks over it
        return s, rec, first_turn

    s, rec, first_turn = asyncio.run(go())
    interrupts = [e for e in rec.events if e["type"] == "interrupt"]
    assert interrupts and interrupts[0]["turn"] == first_turn
    assert s.stats["barge_ins"] == 1


def test_llm_failure_reports_error_and_session_survives():
    async def go():
        s, rec, eng = make(PipelineConfig(speculative=False, partials=False), llm=FakeLLM(fail=True))
        await feed(s, np.concatenate([tone(0.6), silence(0.7)]))
        await settle(s)
        eng.llm.fail = False
        await feed(s, np.concatenate([tone(0.6), silence(0.7)]))
        await settle(s)
        return rec

    rec = asyncio.run(go())
    assert "error" in rec.types()
    assert rec.types().count("turn_metrics") >= 1


def test_partials_emitted_while_speaking():
    async def go():
        s, rec, eng = make(PipelineConfig(speculative=False, partial_interval_ms=200))
        for i in range(0, 16000 * 2, 320):
            await s.feed(tone(2.0)[i:i + 320])
            await asyncio.sleep(0)
        await asyncio.sleep(0.05)
        return rec

    rec = asyncio.run(go())
    assert "partial" in rec.types()


def test_audio_frames_are_pcm16():
    from maatu.pipeline import pcm16
    b = pcm16(np.array([0.0, 1.0, -1.0, 2.0], dtype=np.float32))
    assert struct.unpack("<4h", b) == (0, 32767, -32767, 32767)
