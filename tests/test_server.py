import json
import struct

import numpy as np
import pytest
from conftest import EnergyVAD, FakeLLM, FakeSTT, FakeTTS, silence, tone
from fastapi.testclient import TestClient

import maatu.pipeline as pipeline
from maatu.pipeline import Engines
from maatu.server import build_app, session_config


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(pipeline, "SileroVAD", EnergyVAD)
    app = build_app(lambda: Engines(FakeSTT(), FakeTTS(), FakeLLM()))
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["ok"] is True


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "maatu" in r.text


def test_websocket_round_trip(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "lang": "hi", "speculative": True}))
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["config"]["lang"] == "hi"
        audio = np.concatenate([silence(0.2), tone(0.8), silence(0.8)])
        for i in range(0, len(audio), 320):
            ws.send_bytes((audio[i:i + 320] * 32767).astype("<i2").tobytes())
        events, frames = [], []
        while True:
            msg = ws.receive()
            if msg.get("bytes") is not None:
                frames.append(msg["bytes"])
                continue
            ev = json.loads(msg["text"])
            events.append(ev)
            if ev["type"] == "turn_metrics":
                break
        types = [e["type"] for e in events]
        assert "final" in types and "assistant_delta" in types
        turn = events[-1]["turn"]
        assert frames and all(struct.unpack("<I", f[:4])[0] == turn for f in frames)
        assert all((len(f) - 4) % 2 == 0 for f in frames)


def test_session_config_parsing():
    cfg = session_config({"lang": "kn", "speculative": False, "hangover_ms": 640, "lang_bad": 1})
    assert cfg.lang == "kn" and cfg.speculative is False and cfg.endpoint.hangover_ms == 640
    assert session_config({"lang": "xx"}).lang == "auto"
