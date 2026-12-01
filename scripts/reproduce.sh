#!/usr/bin/env bash
# Reproduce every number in the README. CPU parts always run; the GPU part runs when
# nvidia-smi works. Needs nanoserve checked out next to this repo (or NANOSERVE_DIR) with
# its own .venv. About 1.6 GB of test data and ~3 GB of model weights are downloaded.
set -euo pipefail
cd "$(dirname "$0")/.."
export NANOSERVE_DIR="${NANOSERVE_DIR:-$(cd .. && pwd)/nanoserve}"
trap 'python scripts/stack.py stop' EXIT

python scripts/fetch_data.py
python scripts/eval_wer.py mucs_hien csfleurs_hien fleurs_kn csfleurs_kaen
python scripts/score_hyps.py mucs_hien
python scripts/bench_stages.py --name cpu --only vad tokens stt tts --tts-device cpu

# everything on CPU
python scripts/stack.py start --llm-device cpu --tts-device cpu
python scripts/bench_stages.py --name cpu --only llm
python scripts/bench_latency.py --name cpu --n 40
python scripts/stack.py stop

if nvidia-smi >/dev/null 2>&1; then
  python scripts/stack.py start --llm-device cuda --tts-device cuda
  python scripts/vram.py --name gpu
  python scripts/bench_stages.py --name gpu --only llm
  python scripts/bench_latency.py --name gpu --n 40
  python scripts/bench_latency.py --name gpu_no_spec --n 40 --no-speculative
  python scripts/bench_latency.py --name gpu_no_eager --n 40 --no-eager
  python scripts/bench_latency.py --name gpu_no_tts_stream --n 40 --no-tts-streaming
  python scripts/bench_latency.py --name gpu_hang320 --n 40 --hangover-ms 320
  python scripts/vram.py --name gpu --after-bench
  python scripts/stack.py stop
  python scripts/bench_stages.py --name gpu --only tts --tts-device cuda
  python scripts/stack.py start --llm-device cuda --tts-device cpu
  python scripts/bench_latency.py --name gpu_cpu_tts --n 40
  python scripts/stack.py stop
fi
python scripts/make_tables.py
