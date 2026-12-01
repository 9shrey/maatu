"""The turn-taking pipeline: microphone audio in, events and speech audio out.

One `Session` per caller. Audio is scored by the VAD in 32 ms windows as it arrives; the
`Endpointer` turns scores into SPEECH_START / PAUSE / RESUME / SPEECH_END. A turn is

    STT (final transcript) -> LLM token stream -> sentence segmenter -> TTS -> audio out

and its stages overlap: TTS speaks the first clause while the LLM is still writing the second,
and the vocoder streams inside a clause. With `speculative=True` a turn starts at PAUSE
(160 ms of silence) instead of SPEECH_END (480 ms): STT and the LLM run during the rest of
the hangover, audio is held until the endpoint is confirmed, and the turn is thrown away if
the caller resumes speaking. Speech that starts while the assistant is talking cancels the
turn (barge-in): the LLM stream is closed and the client is told to drop queued audio.

All timestamps are `time.perf_counter()` on the server. "speech end" is the arrival time of
the audio chunk holding the last voiced VAD window.
"""
from __future__ import annotations

import asyncio
import itertools
import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .llm import ChatLLM, build_messages
from .text import SentenceSegmenter, dominant_script
from .vad import SR, WINDOW, EndpointConfig, Endpointer, Event, SileroVAD

log = logging.getLogger("maatu")


@dataclass
class PipelineConfig:
    lang: str = "auto"                # "auto" (kn/hi by STT language ID) or a fixed code
    endpoint: EndpointConfig = field(default_factory=EndpointConfig)
    partials: bool = True             # partial transcripts while the caller speaks
    partial_interval_ms: int = 640
    partial_min_ms: int = 1000        # language ID on less audio than this is unreliable
    speculative: bool = True          # start the turn at PAUSE, release audio at SPEECH_END
    eager_first_chunk: bool = True    # first TTS chunk may end at a comma
    first_max_words: int = 3          # ... or after this many words (limit doubles per chunk)
    tts_streaming: bool = True        # chunked vocoder inside a TTS chunk
    tail_pad_ms: int = 96             # audio kept after the last voiced window for STT


class Engines:
    """Models shared by every session. STT and TTS each run on one worker thread, so a session
    never runs two passes of the same model at once and CPU threads are not oversubscribed."""

    def __init__(self, stt, tts, llm: ChatLLM):
        self.stt, self.tts, self.llm = stt, tts, llm
        self.stt_pool = ThreadPoolExecutor(1, thread_name_prefix="stt")
        self.tts_pool = ThreadPoolExecutor(1, thread_name_prefix="tts")
        self._partial_opts = None

    # partial transcripts can be aborted mid-pass (ONNX Runtime terminate flag), so a final
    # transcript never queues behind a stale partial
    def _partial(self, audio: np.ndarray, lang: str):
        import onnxruntime as ort

        opts = ort.RunOptions()
        self._partial_opts = opts
        try:
            return self.stt.transcribe(audio, lang, run_options=opts)
        except Exception:
            if opts.terminate:
                return None
            raise
        finally:
            self._partial_opts = None

    def cancel_partial(self) -> None:
        opts = self._partial_opts
        if opts is not None:
            opts.terminate = True

    async def transcribe(self, audio: np.ndarray, lang: str, partial: bool = False):
        loop = asyncio.get_running_loop()
        if partial:
            return await loop.run_in_executor(self.stt_pool, self._partial, audio, lang)
        self.cancel_partial()
        return await loop.run_in_executor(self.stt_pool, self.stt.transcribe, audio, lang)

    def shutdown(self) -> None:
        self.stt_pool.shutdown(wait=False, cancel_futures=True)
        self.tts_pool.shutdown(wait=False, cancel_futures=True)


def pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


_turn_ids = itertools.count(1)


@dataclass
class Turn:
    id: int
    audio: np.ndarray
    speculative: bool
    t: dict[str, float] = field(default_factory=dict)
    released: asyncio.Event = field(default_factory=asyncio.Event)
    held: list[dict] = field(default_factory=list)
    task: asyncio.Task | None = None
    transcript: str = ""
    lang: str = ""
    reply: str = ""
    spoken: list[str] = field(default_factory=list)
    audio_out_s: float = 0.0
    done: bool = False
    info: dict = field(default_factory=dict)


class Session:
    def __init__(self, engines: Engines, cfg: PipelineConfig | None = None,
                 emit: Callable[[dict], None] = lambda ev: None,
                 send_audio: Callable[[int, bytes], None] = lambda turn, pcm: None,
                 clock: Callable[[], float] = time.perf_counter):
        self.e = engines
        self.cfg = cfg or PipelineConfig()
        self.emit, self.send_audio, self.clock = emit, send_audio, clock
        self.vad = SileroVAD()
        self.ep = Endpointer(self.cfg.endpoint)
        self.pending = np.zeros(0, dtype=np.float32)
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0
        self.arrivals: deque[tuple[int, float]] = deque()
        self.turn: Turn | None = None
        self.history: list[dict] = []
        self.speaking_until = 0.0
        self.partial_task: asyncio.Task | None = None
        self.last_partial_pos = 0
        self.utt_id = 0
        self.stats = {"turns": 0, "speculative_started": 0, "speculative_cancelled": 0,
                      "barge_ins": 0, "partials": 0}
        self.vad_ms = 0.0

    # ------------------------------------------------------------------ audio in
    async def feed(self, samples: np.ndarray, t_arrival: float | None = None) -> None:
        """Push float32 16 kHz mono samples (any length)."""
        t_arrival = self.clock() if t_arrival is None else t_arrival
        samples = np.asarray(samples, dtype=np.float32)
        self.buf = np.concatenate([self.buf, samples])
        self.arrivals.append((self.buf_start + len(self.buf), t_arrival))
        self.pending = np.concatenate([self.pending, samples])
        while len(self.pending) >= WINDOW:
            w, self.pending = self.pending[:WINDOW], self.pending[WINDOW:]
            t0 = time.perf_counter()
            p = self.vad(w)
            self.vad_ms += (time.perf_counter() - t0) * 1e3
            for ev in self.ep.update(p):
                await self._on_event(ev)
            self._maybe_partial()
        if not self.ep.in_speech:
            self._trim()

    def _trim(self) -> None:
        keep_from = self.ep.pos - int(self.cfg.endpoint.preroll_ms * SR / 1000) - 2 * WINDOW
        cut = keep_from - self.buf_start
        if cut > 0:
            self.buf = self.buf[cut:]
            self.buf_start += cut
        while len(self.arrivals) > 2 and self.arrivals[1][0] <= self.buf_start:
            self.arrivals.popleft()

    def _slice(self, a: int, b: int) -> np.ndarray:
        return self.buf[max(0, a - self.buf_start):max(0, b - self.buf_start)].copy()

    def arrival_of(self, sample: int) -> float:
        """Wall time at which the chunk containing absolute sample index `sample` arrived."""
        for end, t in self.arrivals:
            if end >= sample:
                return t
        return self.arrivals[-1][1] if self.arrivals else self.clock()

    # ------------------------------------------------------------------ events
    def _bot_active(self) -> bool:
        t = self.turn
        return t is not None and t.released.is_set() and (not t.done or self.clock() < self.speaking_until)

    async def _on_event(self, ev: Event) -> None:
        ep = self.ep
        if ev is Event.SPEECH_START:
            self.utt_id += 1
            self.last_partial_pos = ep.pos
            if self._bot_active():
                self.stats["barge_ins"] += 1
                self._cancel_turn(interrupt=True)
            self.emit({"type": "vad", "state": "speech_start"})
        elif ev is Event.PAUSE:
            self._cancel_partial()
            if self.cfg.speculative:
                self._start_turn(speculative=True)
        elif ev is Event.RESUME:
            if self.turn is not None and not self.turn.released.is_set():
                self.stats["speculative_cancelled"] += 1
                self._cancel_turn(interrupt=False)
        elif ev is Event.SPEECH_END:
            self._cancel_partial()
            now = self.clock()
            held = self.turn is not None and not self.turn.released.is_set()
            if not held:  # speculation off (or nothing to confirm): start the turn now
                self._start_turn(speculative=False)
            turn = self.turn
            turn.t["endpoint"] = now
            self._release(turn)
            self.emit({"type": "vad", "state": "speech_end"})

    def _start_turn(self, speculative: bool) -> None:
        ep = self.ep
        end = ep.last_voiced_end + int(self.cfg.tail_pad_ms * SR / 1000)
        audio = self._slice(ep.start, end)
        turn = Turn(next(_turn_ids), audio, speculative)
        turn.t["speech_end"] = self.arrival_of(ep.last_voiced_end)
        turn.t["turn_start"] = self.clock()
        if speculative:
            self.stats["speculative_started"] += 1
        self.turn = turn
        turn.task = asyncio.create_task(self._run_turn(turn))

    def _release(self, turn: Turn) -> None:
        turn.released.set()
        for ev in turn.held:
            self.emit(ev)
        turn.held.clear()

    def _cancel_turn(self, interrupt: bool) -> None:
        turn = self.turn
        if turn is None:
            return
        if turn.task is not None and not turn.task.done():
            turn.task.cancel()
        if interrupt:
            self.emit({"type": "interrupt", "turn": turn.id})
            self.speaking_until = 0.0
            if turn.transcript:
                self.history += [{"role": "user", "content": turn.transcript},
                                 {"role": "assistant", "content": " ".join(turn.spoken) or "..."}]
        self.turn = None

    def _cancel_partial(self) -> None:
        if self.partial_task is not None and not self.partial_task.done():
            self.e.cancel_partial()
            self.partial_task.cancel()
        self.partial_task = None

    def _maybe_partial(self) -> None:
        ep = self.ep
        if not (self.cfg.partials and ep.in_speech and not ep.paused):
            return
        if self.partial_task is not None and not self.partial_task.done():
            return
        if (ep.pos - self.last_partial_pos) * 1000 / SR < self.cfg.partial_interval_ms:
            return
        if (ep.pos - ep.start) * 1000 / SR < self.cfg.partial_min_ms:
            return
        self.last_partial_pos = ep.pos
        audio, utt = self._slice(ep.start, ep.pos), self.utt_id
        self.partial_task = asyncio.create_task(self._partial(audio, utt))

    async def _partial(self, audio: np.ndarray, utt: int) -> None:
        lang = self.cfg.lang
        tr = await self.e.transcribe(audio, lang, partial=True)
        if tr is not None and utt == self.utt_id and self.ep.in_speech and tr.text:
            self.stats["partials"] += 1
            self.emit({"type": "partial", "text": tr.text, "lang": tr.lang})

    # ------------------------------------------------------------------ the turn
    def _out(self, turn: Turn, ev: dict) -> None:
        if turn.released.is_set():
            self.emit(ev)
        else:
            turn.held.append(ev)

    async def _run_turn(self, turn: Turn) -> None:
        t = turn.t
        try:
            t["stt_start"] = self.clock()
            tr = await self.e.transcribe(turn.audio, self.cfg.lang)
            t["stt_end"] = self.clock()
            turn.transcript, turn.lang = tr.text.strip(), tr.lang
            turn.info.update(stt_ms=sum(tr.timings_ms.values()), stt_audio_s=tr.audio_s,
                             stt_conf=tr.confidence, lang_scores=tr.lang_scores)
            self._out(turn, {"type": "final", "turn": turn.id, "text": turn.transcript, "lang": tr.lang,
                             "confidence": round(tr.confidence, 3)})
            if not turn.transcript:
                await turn.released.wait()
                return
            reply_lang = tr.lang if self.cfg.lang == "auto" else self.cfg.lang
            msgs = build_messages(self.e.llm.cfg, self.history, turn.transcript, reply_lang)
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._produce(turn, msgs, queue))
                tg.create_task(self._speak(turn, queue, reply_lang))
            self.history += [{"role": "user", "content": turn.transcript},
                             {"role": "assistant", "content": turn.reply}]
            self.stats["turns"] += 1
        except asyncio.CancelledError:
            turn.info["cancelled"] = True
            raise
        except Exception as exc:  # surface model/server errors to the client, keep the session
            log.exception("turn %s failed", turn.id)
            self._out(turn, {"type": "error", "turn": turn.id, "message": str(exc)[:300]})
        finally:
            turn.done = True
            if turn.released.is_set() and not turn.info.get("cancelled"):
                self.emit(self.metrics(turn))

    async def _produce(self, turn: Turn, msgs: list[dict], queue: asyncio.Queue) -> None:
        t = turn.t
        seg = SentenceSegmenter(eager_first=self.cfg.eager_first_chunk, first_max_words=self.cfg.first_max_words)
        t["llm_request"] = self.clock()
        n = 0
        try:
            async for delta in self.e.llm.stream(msgs):
                n += 1
                if "llm_first_token" not in t:
                    t["llm_first_token"] = self.clock()
                turn.reply += delta
                self._out(turn, {"type": "assistant_delta", "turn": turn.id, "text": delta})
                for chunk in seg.push(delta):
                    if "first_chunk" not in t:
                        t["first_chunk"] = self.clock()
                    await queue.put(chunk)
            for chunk in seg.flush():
                if "first_chunk" not in t:
                    t["first_chunk"] = self.clock()
                await queue.put(chunk)
        finally:
            t["llm_done"] = self.clock()
            turn.info["llm_deltas"] = n
            await queue.put(None)

    async def _speak(self, turn: Turn, queue: asyncio.Queue, lang: str) -> None:
        t = turn.t
        loop = asyncio.get_running_loop()
        tts = self.e.tts
        synth_s = 0.0
        while (chunk := await queue.get()) is not None:
            matrix = dominant_script(chunk, default=lang)
            if self.cfg.tts_streaming:
                gen = tts.stream(chunk, matrix)
            else:
                gen = iter([(await loop.run_in_executor(self.e.tts_pool, tts.synthesize, chunk, matrix)).audio])
            first_piece_of_chunk = True
            while True:
                t0 = time.perf_counter()
                piece = await loop.run_in_executor(self.e.tts_pool, next, gen, None)
                synth_s += time.perf_counter() - t0
                if piece is None:
                    break
                if "tts_first_audio" not in t:
                    t["tts_first_audio"] = self.clock()
                if not turn.released.is_set():
                    await turn.released.wait()
                now = self.clock()
                if "first_audio_sent" not in t:
                    t["first_audio_sent"] = now
                    self.speaking_until = now
                self.send_audio(turn.id, pcm16(piece))
                dur = len(piece) / tts_sr(tts)
                turn.audio_out_s += dur
                self.speaking_until = max(self.speaking_until, now) + dur
                if first_piece_of_chunk:
                    turn.spoken.append(chunk)
                    first_piece_of_chunk = False
        t["last_audio_sent"] = self.clock()
        turn.info["tts_synth_s"] = synth_s

    # ------------------------------------------------------------------ metrics
    def metrics(self, turn: Turn) -> dict:
        t = turn.t
        base = t.get("speech_end", 0.0)
        rel = {k: round((v - base) * 1e3, 1) for k, v in t.items()}

        def d(a: str, b: str) -> float | None:
            return round((t[b] - t[a]) * 1e3, 1) if a in t and b in t else None

        return {
            "type": "turn_metrics", "turn": turn.id, "speculative": turn.speculative,
            "transcript": turn.transcript, "lang": turn.lang, "reply": turn.reply,
            "e2e_ms": rel.get("first_audio_sent"),
            "endpoint_ms": rel.get("endpoint"),
            "stt_ms": d("stt_start", "stt_end"),
            "llm_ttft_ms": d("llm_request", "llm_first_token"),
            "llm_first_chunk_ms": d("llm_request", "first_chunk"),
            "tts_first_ms": d("first_chunk", "tts_first_audio"),
            "hold_ms": d("tts_first_audio", "first_audio_sent"),
            "audio_out_s": round(turn.audio_out_s, 3),
            "tts_rtf": round(turn.info.get("tts_synth_s", 0) / turn.audio_out_s, 3) if turn.audio_out_s else None,
            "stt_rtf": round(turn.info["stt_ms"] / 1e3 / turn.info["stt_audio_s"], 3) if turn.info.get("stt_audio_s") else None,
            "timeline_ms": rel, "info": {k: v for k, v in turn.info.items() if k != "lang_scores"},
        }


def tts_sr(tts) -> int:
    return getattr(tts, "sample_rate", 16000)
