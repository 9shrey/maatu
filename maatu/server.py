"""WebSocket server: browser microphone in, transcripts + speech out.

Protocol on /ws
  client -> server  text   {"type": "start", "lang": "auto"|"kn"|"hi", "speculative": bool, ...}
                    binary 16 kHz mono PCM16 little-endian, any frame size
  server -> client  text   JSON events: ready, vad, partial, final, assistant_delta,
                           interrupt, turn_metrics, error
                    binary 4-byte little-endian turn id + 16 kHz mono PCM16 speech
The turn id lets the client drop audio from a turn it was told to interrupt.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import struct
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .llm import ChatLLM, LLMConfig
from .pipeline import Engines, PipelineConfig, Session
from .vad import EndpointConfig

log = logging.getLogger("maatu")
WEB = Path(__file__).resolve().parent.parent / "web"


def load_engines(stt_threads: int = 4, tts_device: str = "cpu", tts_threads: int = 4,
                 llm_cfg: LLMConfig | None = None, stt_device: str = "cpu") -> Engines:
    from .stt import IndicConformerSTT
    from .tts import MMSTTS

    t0 = time.perf_counter()
    stt = IndicConformerSTT(threads=stt_threads, device=stt_device)
    stt.warmup()
    t1 = time.perf_counter()
    tts = MMSTTS(device=tts_device, threads=tts_threads)
    tts.warmup()
    t2 = time.perf_counter()
    log.warning("models ready: STT (%s) %.1fs, TTS (%s) %.1fs", stt_device, t1 - t0, tts_device, t2 - t1)
    return Engines(stt, tts, ChatLLM(llm_cfg))


def session_config(msg: dict) -> PipelineConfig:
    ep = EndpointConfig()
    for k in ("hangover_ms", "pause_ms", "min_speech_ms"):
        if k in msg:
            setattr(ep, k, int(msg[k]))
    cfg = PipelineConfig(endpoint=ep)
    if msg.get("lang") in ("auto", "kn", "hi"):
        cfg.lang = msg["lang"]
    for k in ("speculative", "partials", "eager_first_chunk", "tts_streaming"):
        if k in msg:
            setattr(cfg, k, bool(msg[k]))
    if "first_max_words" in msg:
        cfg.first_max_words = max(0, int(msg["first_max_words"]))
    return cfg


def build_app(engines_factory=None) -> FastAPI:
    state: dict = {}

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        engines = (engines_factory or load_engines)()
        state["engines"] = engines
        try:
            await engines.llm.warmup()
            log.warning("LLM reachable at %s", engines.llm.cfg.base_url)
        except Exception as exc:  # the demo still runs STT; turns will report the error
            log.warning("LLM warm-up failed (%s): %s", engines.llm.cfg.base_url, exc)
        yield
        await engines.llm.aclose()
        engines.shutdown()

    app = FastAPI(lifespan=lifespan)
    if WEB.is_dir():
        app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    async def index():
        return FileResponse(WEB / "index.html")

    @app.get("/health")
    async def health():
        e = state.get("engines")
        return JSONResponse({"ok": e is not None, "llm": e.llm.cfg.base_url if e else None,
                             "llm_model": e.llm.cfg.model if e else None})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        out: asyncio.Queue = asyncio.Queue()

        def emit(ev: dict) -> None:
            out.put_nowait(json.dumps(ev, ensure_ascii=False))

        def send_audio(turn: int, pcm: bytes) -> None:
            out.put_nowait(struct.pack("<I", turn) + pcm)

        async def sender():
            while True:
                item = await out.get()
                if isinstance(item, str):
                    await ws.send_text(item)
                else:
                    await ws.send_bytes(item)

        sender_task = asyncio.create_task(sender())
        session: Session | None = None
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    if session is None:
                        session = Session(state["engines"], PipelineConfig(), emit, send_audio)
                    t = time.perf_counter()
                    pcm = np.frombuffer(msg["bytes"], dtype="<i2").astype(np.float32) / 32768.0
                    await session.feed(pcm, t)
                elif msg.get("text"):
                    data = json.loads(msg["text"])
                    if data.get("type") == "start":
                        if session is not None and session.turn is not None:
                            session._cancel_turn(interrupt=True)
                        session = Session(state["engines"], session_config(data), emit, send_audio)
                        emit({"type": "ready", "sample_rate_in": 16000,
                              "sample_rate_out": getattr(state["engines"].tts, "sample_rate", 16000),
                              "config": {"lang": session.cfg.lang, "speculative": session.cfg.speculative,
                                         "hangover_ms": session.cfg.endpoint.hangover_ms}})
                    elif data.get("type") == "stats" and session is not None:
                        emit({"type": "stats", **session.stats, "vad_ms": round(session.vad_ms, 1)})
        except WebSocketDisconnect:
            pass
        finally:
            if session is not None and session.turn is not None and session.turn.task:
                session.turn.task.cancel()
            await asyncio.sleep(0)
            sender_task.cancel()

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="maatu voice agent server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--llm-url", default=os.environ.get("MAATU_LLM_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--llm-model", default=os.environ.get("MAATU_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--stt-threads", type=int, default=4)
    ap.add_argument("--stt-device", default="cpu")
    ap.add_argument("--tts-device", default="cpu")
    ap.add_argument("--tts-threads", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    llm_cfg = LLMConfig(base_url=a.llm_url, model=a.llm_model, max_tokens=a.max_tokens)

    import uvicorn

    app = build_app(lambda: load_engines(a.stt_threads, a.tts_device, a.tts_threads, llm_cfg, a.stt_device))
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", ws_max_size=2**22)


if __name__ == "__main__":
    main()
