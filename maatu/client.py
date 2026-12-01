"""Scripted caller for the WebSocket server: streams real audio at real-time pace, then
silence, and measures end-to-end latency from the caller's side.

"Speech end" is the moment the caller sent the last sample that the offline VAD marks as
speech (computed on the clean file before streaming). Latency is the time from then until
the first byte of the reply audio arrives. Both clocks are this process's perf_counter, so no
clock sync with the server is needed.
"""
from __future__ import annotations

import asyncio
import json
import struct
import time
from dataclasses import dataclass, field

import numpy as np

SR = 16000
FRAME = 320  # 20 ms, as the browser client sends


@dataclass
class CallResult:
    speech_end_sent: float | None = None
    first_audio: float | None = None
    events: list[dict] = field(default_factory=list)
    audio_s: float = 0.0
    turn_metrics: list[dict] = field(default_factory=list)
    stall_s: float = 0.0   # silence inside the reply: a frame arrived after the previous one finished playing
    _play_end: float | None = None

    @property
    def e2e_ms(self) -> float | None:
        if self.speech_end_sent is None or self.first_audio is None:
            return None
        return (self.first_audio - self.speech_end_sent) * 1e3


def to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


async def call(url: str, audio: np.ndarray, speech_end_sample: int, config: dict | None = None,
               lead_silence_s: float = 0.5, trail_silence_s: float = 4.0, realtime: bool = True,
               wait_reply_s: float = 30.0) -> CallResult:
    """Stream `audio` (float32, 16 kHz) to the server and wait for the reply to finish."""
    import websockets

    res = CallResult()
    stream = np.concatenate([np.zeros(int(lead_silence_s * SR), np.float32), audio,
                             np.zeros(int(trail_silence_s * SR), np.float32)])
    end_sample = int(lead_silence_s * SR) + speech_end_sample
    done = asyncio.Event()

    async with websockets.connect(url, max_size=2**23) as ws:
        await ws.send(json.dumps({"type": "start", **(config or {})}))
        ready = json.loads(await ws.recv())
        assert ready["type"] == "ready", ready

        async def reader():
            async for msg in ws:
                now = time.perf_counter()
                if isinstance(msg, bytes):
                    dur = (len(msg) - 4) / 2 / SR
                    if res.first_audio is None:
                        res.first_audio = now
                    elif res._play_end is not None and now > res._play_end:
                        res.stall_s += now - res._play_end
                    res._play_end = max(res._play_end or now, now) + dur
                    res.audio_s += dur
                    continue
                ev = json.loads(msg)
                ev["_t"] = now
                res.events.append(ev)
                if ev["type"] == "turn_metrics":
                    res.turn_metrics.append(ev)
                    done.set()
                elif ev["type"] == "error":
                    done.set()

        rtask = asyncio.create_task(reader())
        t0 = time.perf_counter()
        for i in range(0, len(stream), FRAME):
            if realtime:
                delay = t0 + i / SR - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
            await ws.send(to_pcm16(stream[i:i + FRAME]))
            if res.speech_end_sent is None and i + FRAME >= end_sample:
                res.speech_end_sent = time.perf_counter()
            if done.is_set() and i / SR > lead_silence_s + len(audio) / SR + 1.0:
                break
        try:
            await asyncio.wait_for(done.wait(), wait_reply_s)
        except TimeoutError:
            pass
        # let trailing audio arrive
        await asyncio.sleep(0.2)
        rtask.cancel()
    return res


async def conversation(url: str, utterances: list[np.ndarray], config: dict | None = None,
                       gap_after_reply_s: float = 1.0, max_wait_s: float = 30.0) -> dict:
    """Hold a multi-turn call: speak each utterance in real time, then keep streaming silence
    until the reply has finished playing (by its audio length) plus `gap_after_reply_s`.
    Returns a recording: the caller's audio, every server event and every reply audio frame,
    each stamped with seconds since the call started (used by the web demo's replay mode)."""
    import base64

    import websockets

    events: list[dict] = []
    frames: list[dict] = []
    sent: list[np.ndarray] = []
    state = {"metrics": 0, "reply_end": 0.0}
    async with websockets.connect(url, max_size=2**23) as ws:
        await ws.send(json.dumps({"type": "start", **(config or {})}))
        t0 = time.perf_counter()
        events.append({"t": 0.0, "ev": json.loads(await ws.recv())})

        async def reader():
            async for msg in ws:
                t = time.perf_counter() - t0
                if isinstance(msg, bytes):
                    dur = (len(msg) - 4) / 2 / SR
                    state["reply_end"] = max(state["reply_end"], t) + dur
                    frames.append({"t": round(t, 4), "turn": struct.unpack("<I", msg[:4])[0],
                                   "pcm16": base64.b64encode(msg[4:]).decode()})
                else:
                    ev = json.loads(msg)
                    events.append({"t": round(t, 4), "ev": ev})
                    if ev["type"] in ("turn_metrics", "error"):
                        state["metrics"] += 1

        rtask = asyncio.create_task(reader())
        n_sent = 0

        async def send(chunk: np.ndarray) -> None:
            nonlocal n_sent
            delay = t0 + n_sent / SR - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            await ws.send(to_pcm16(chunk))
            sent.append(chunk)
            n_sent += len(chunk)

        silence = np.zeros(FRAME, np.float32)
        for _ in range(int(0.5 * SR / FRAME)):
            await send(silence)
        for i, utt in enumerate(utterances):
            for j in range(0, len(utt), FRAME):
                await send(utt[j:j + FRAME])
            waited = 0.0
            while (state["metrics"] <= i or time.perf_counter() - t0 < state["reply_end"] + gap_after_reply_s) \
                    and waited < max_wait_s:
                await send(silence)
                waited += FRAME / SR
        await asyncio.sleep(0.3)
        rtask.cancel()
    audio = np.concatenate(sent)
    return {"sample_rate": SR, "caller_pcm16": base64.b64encode(to_pcm16(audio)).decode(),
            "events": events, "frames": frames, "config": config or {}}
