"""Start / stop the local stack (LLM server + maatu server), tracking PIDs in data/pids/.

  python scripts/stack.py start --llm nanoserve --llm-device cuda --tts-device cuda
  python scripts/stack.py start --llm nanoserve --llm-device cpu --tts-device cpu
  python scripts/stack.py start --llm external --llm-url https://api.example.com/v1
  python scripts/stack.py stop

nanoserve runs from its own checkout and virtualenv (NANOSERVE_DIR, default
~/Documents/Codes/nanoserve, or `git clone https://github.com/9shrey/nanoserve`).
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIDS = ROOT / "data" / "pids"
LOGS = ROOT / "data" / "logs"


def _wait(url: str, timeout: float, proc: subprocess.Popen, log: Path) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            sys.exit(f"process exited early; see {log}:\n" + log.read_text()[-2000:])
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    sys.exit(f"timed out waiting for {url}; see {log}")


def _spawn(name: str, cmd: list[str], cwd: Path, env: dict | None = None) -> tuple[subprocess.Popen, Path]:
    PIDS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.log"
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                            env={**os.environ, **(env or {})}, start_new_session=True)
    (PIDS / f"{name}.pid").write_text(str(proc.pid))
    return proc, log


def start(a) -> None:
    llm_url = a.llm_url
    if a.llm == "nanoserve":
        ns = Path(os.environ.get("NANOSERVE_DIR", Path.home() / "Documents" / "Codes" / "nanoserve"))
        py = ns / ".venv" / "bin" / "python"
        cmd = [str(py if py.exists() else sys.executable), str(ROOT / "scripts" / "serve_llm.py"),
               "--device", a.llm_device, "--port", str(a.llm_port), "--num-kv-blocks", str(a.kv_blocks)]
        if a.llm_device == "cpu":
            cmd += ["--threads", str(a.llm_threads)]
        proc, log = _spawn("llm", cmd, ns, {"PYTHONPATH": str(ns)})
        _wait(f"http://127.0.0.1:{a.llm_port}/health", 300, proc, log)
        llm_url = f"http://127.0.0.1:{a.llm_port}/v1"
        print(f"LLM up: {llm_url} ({log})")
    cmd = [sys.executable, "-m", "maatu.server", "--port", str(a.port), "--llm-url", llm_url,
           "--tts-device", a.tts_device, "--stt-device", a.stt_device, "--stt-threads", str(a.stt_threads),
           "--tts-threads", str(a.tts_threads)]
    if a.llm_model:
        cmd += ["--llm-model", a.llm_model]
    proc, log = _spawn("maatu", cmd, ROOT)
    _wait(f"http://127.0.0.1:{a.port}/health", 300, proc, log)
    print(f"maatu up: http://127.0.0.1:{a.port} ({log})")


def stop(_a=None) -> None:
    for f in sorted(PIDS.glob("*.pid")) if PIDS.exists() else []:
        pid = int(f.read_text())
        try:
            os.killpg(pid, signal.SIGTERM)  # own session: kills the server and its children only
            print(f"stopped {f.stem} (pid {pid})")
        except ProcessLookupError:
            pass
        f.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--llm", choices=["nanoserve", "external"], default="nanoserve")
    s.add_argument("--llm-url", default="http://127.0.0.1:8000/v1")
    s.add_argument("--llm-model", default="")
    s.add_argument("--llm-device", default="cuda")
    s.add_argument("--llm-port", type=int, default=8000)
    s.add_argument("--llm-threads", type=int, default=4)
    s.add_argument("--kv-blocks", type=int, default=256)
    s.add_argument("--tts-device", default="cpu")
    s.add_argument("--stt-device", default="cpu")
    s.add_argument("--stt-threads", type=int, default=4)
    s.add_argument("--tts-threads", type=int, default=4)
    s.add_argument("--port", type=int, default=8765)
    sub.add_parser("stop")
    a = ap.parse_args()
    if a.cmd == "start":
        start(a)
    else:
        stop()


if __name__ == "__main__":
    main()
