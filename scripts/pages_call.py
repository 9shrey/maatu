"""Write the GitHub Pages copy of the recorded call.

The page draws the call before anyone presses play, so it needs the transcript and timings (the events) and the
shape of both voices, but not the 2.4 MB of audio. This keeps the events, drops the audio and adds a waveform
envelope for the caller and for maatu's replies.

    python scripts/pages_call.py web/replay/session.json site/static/replay/call.json

Replies are laid out the way the page plays them: each turn's frames back to back from the first frame's time.
Standard library only, so the Pages workflow needs no installs.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from array import array

DT = 0.05  # seconds per envelope value


def pcm16(b64: str) -> array:
    a = array("h")
    a.frombytes(base64.b64decode(b64))
    if sys.byteorder == "big":
        a.byteswap()
    return a


def envelope(samples: array, sr: int, n: int) -> list[int]:
    """Peak level per DT bucket on a decibel scale, -60 dBFS to 0 mapped to 0-100. A linear scale would hide the
    Kannada test sentence, which was recorded about 30 dB quieter than the Hindi ones."""
    step = int(sr * DT)
    out = []
    for i in range(n):
        peak = max((abs(x) for x in samples[i * step:(i + 1) * step]), default=0)
        db = 20 * math.log10(peak / 32768) if peak else -120.0
        out.append(round(100 * min(1.0, max(0.0, (db + 60) / 57))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session", help="the full recording, e.g. web/replay/session.json")
    ap.add_argument("out", help="where to write call.json")
    args = ap.parse_args()

    with open(args.session, encoding="utf-8") as f:
        d = json.load(f)
    sr = d["sample_rate"]
    caller = pcm16(d["caller_pcm16"])
    reply = array("h", bytes(2 * len(caller)))
    by_turn: dict[int, list[dict]] = {}
    for fr in sorted(d["frames"], key=lambda f: f["t"]):
        by_turn.setdefault(fr["turn"], []).append(fr)
    for frames in by_turn.values():
        pos = round(frames[0]["t"] * sr)
        for fr in frames:
            pcm = pcm16(fr["pcm16"])
            if pos + len(pcm) > len(reply):
                reply.extend(bytes(2 * (pos + len(pcm) - len(reply))))
            reply[pos:pos + len(pcm)] = pcm
            pos += len(pcm)
    duration = max(len(caller), len(reply)) / sr
    n = int(duration / DT) + 1

    out = {k: v for k, v in d.items() if k not in ("caller_pcm16", "frames")}
    out["wave"] = {"dt": DT, "duration": round(duration, 3),
                   "caller": envelope(caller, sr, n), "reply": envelope(reply, sr, n)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {args.out}: {duration:.1f} s, {n} envelope values per voice")


if __name__ == "__main__":
    main()
