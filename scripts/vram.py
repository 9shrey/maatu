"""GPU memory per process of the running stack (nvidia-smi), mapped to names via data/pids/.

  python scripts/vram.py --name gpu [--after-bench]

Writes results/vram_<name>.json. nvidia-smi's per-process number includes the CUDA context
(~300 MB per process on this card), which is why it is larger than torch's allocated bytes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--after-bench", action="store_true")
    a = ap.parse_args()
    names = {int(p.read_text()): p.stem for p in (ROOT / "data" / "pids").glob("*.pid")}
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True).stdout
    total = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True).stdout.split(",")
    procs = {}
    for line in q.strip().splitlines():
        pid, mib = (int(x) for x in line.split(","))
        procs[names.get(pid, f"other:{pid}")] = mib
    key = "after_bench" if a.after_bench else "idle"
    path = ROOT / "results" / f"vram_{a.name}.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out[key] = {"per_process_mib": procs, "gpu_used_mib": int(total[0]), "gpu_total_mib": int(total[1])}
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out[key]))


if __name__ == "__main__":
    main()
