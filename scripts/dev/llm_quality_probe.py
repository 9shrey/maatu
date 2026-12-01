"""Quick probe: does a small open LLM answer coherently in Kannada / Hindi? (dev only)"""
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
repo, dtype = sys.argv[1], getattr(torch, sys.argv[2] if len(sys.argv) > 2 else "float32")
tok = AutoTokenizer.from_pretrained(repo)
m = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, use_safetensors=True).eval()
SYS = ("You are a helpful voice assistant for people in Bengaluru. Reply in one or two short "
       "sentences, in the same language as the user. Do not use lists or markdown.")
prompts = ["ನಮಸ್ಕಾರ, ನಾಳೆ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಮಳೆ ಬರುತ್ತಾ?",
           "ನನಗೆ ಒಂದು ಒಳ್ಳೆ ದೋಸೆ ಹೋಟೆಲ್ suggest ಮಾಡಿ",
           "नमस्ते, मुझे कल सुबह doctor का appointment book करना है",
           "मेरा phone बार बार hang हो रहा है, क्या करूँ?",
           "Can you tell me how to reach Majestic from Whitefield by metro?"]
for p in prompts:
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": p}]
    kw = {"enable_thinking": False} if "Qwen3" in repo else {}
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", **kw)
    if not isinstance(ids, torch.Tensor):
        ids = ids["input_ids"]
    t = time.perf_counter()
    out = m.generate(ids, max_new_tokens=60, do_sample=False)
    dt = time.perf_counter() - t
    print(f"[{dt:.1f}s] {p}\n  -> {tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()}", flush=True)
