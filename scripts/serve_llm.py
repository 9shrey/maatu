"""Launch nanoserve (github.com/9shrey/nanoserve) as maatu's LLM server, with the knobs a
co-located voice pipeline needs and nanoserve's own CLI does not expose:

  --num-kv-blocks   fixed KV pool instead of "80% of free GPU memory", so STT/TTS fit beside it
  --device cpu      CPU fallback (fp32), used for development while CUDA is unavailable

Run with nanoserve's environment:
  ~/Documents/Codes/nanoserve/.venv/bin/python scripts/serve_llm.py --num-kv-blocks 64
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-kv-blocks", type=int, default=256, help="16 tokens per block")
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (cpu device)")
    a = ap.parse_args()

    import torch
    import uvicorn
    from nanoserve.engine import EngineConfig, LLMEngine
    from nanoserve.model import Qwen2Model, resolve_model_dir
    from nanoserve.server import build_app
    from tokenizers import Tokenizer

    if a.threads:
        torch.set_num_threads(a.threads)
    cuda = a.device.startswith("cuda")
    dtype = torch.float16 if cuda else torch.float32
    mdir = resolve_model_dir(a.model)
    cfg = EngineConfig(model=str(mdir), dtype=dtype, num_kv_blocks=a.num_kv_blocks,
                       max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_num_batched_tokens,
                       max_model_len=a.max_model_len, use_skinny_gemm=cuda)
    t0 = time.perf_counter()
    model = Qwen2Model(mdir, device=a.device, dtype=dtype, use_skinny_gemm=cuda,
                       max_position=cfg.max_model_len + 1)
    engine = LLMEngine(cfg, model=model)
    if cuda:
        engine.warmup()
        mem = torch.cuda.max_memory_allocated() / 2**20
        where = f"GPU {torch.cuda.get_device_name()}, peak allocated {mem:.0f} MiB"
    else:
        where = f"CPU fp32, {torch.get_num_threads()} threads"
    tok = Tokenizer.from_file(str(Path(mdir) / "tokenizer.json"))
    print(f"nanoserve ready in {time.perf_counter() - t0:.1f}s: KV {engine.kv_capacity_tokens} tokens "
          f"({engine.kv.nbytes / 2**20:.0f} MiB), {where}", flush=True)
    uvicorn.run(build_app(engine, tok, a.model), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
