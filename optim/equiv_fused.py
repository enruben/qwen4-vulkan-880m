#!/usr/bin/env python3
"""Equivalencia greedy por ids de token (gate/up fusionados frente al original).
3 prompts (prosa corta, código, handoff/prompt8k.txt), /completion con ids, 128 tokens, temp 0, n_probs 10.
Uso: equiv_fused.py configs/X.json out.json [ref.json]"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B
from handoff import post

HERE = os.path.dirname(os.path.abspath(__file__))
TPL = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PROMPTS = [
    ("prosa", TPL.format("Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.")),
    ("codigo", TPL.format("Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.")),
    ("8k", open(os.path.join(HERE, "handoff/prompt8k.txt")).read()),
]

cfg = json.load(open(sys.argv[1])); out = sys.argv[2]
ref = sys.argv[3] if len(sys.argv) > 3 else None
cfg["name"] += "-eqf"
p = B.launch(cfg); srv = B.Srv(cfg.get("port", 8090))
t0 = time.monotonic()
try:
    while not srv.healthy():
        if p.poll() is not None or time.monotonic() - t0 > 900:
            raise RuntimeError("server did not become healthy")
        time.sleep(1)
    res = {}
    for name, text in PROMPTS:
        ids = post(srv, "/tokenize", {"content": text, "add_special": False})[0]["tokens"]
        d, wall = post(srv, "/completion", {"prompt": ids, "n_predict": 128, "temperature": 0, "top_k": 1, "seed": 1,
                                            "cache_prompt": False, "n_probs": 10, "return_tokens": True})
        probs = d.get("completion_probabilities", [])
        res[name] = dict(n_prompt=len(ids), tokens=d.get("tokens", []), text=d["content"],
                         first_top=[(x.get("id"), x.get("logprob")) for x in (probs[0].get("top_logprobs", []) if probs else [])],
                         logprobs=[x.get("logprob") for x in probs], timings=d["timings"])
        print(f"{name}: {len(ids)} tok prompt, {len(res[name]['tokens'])} generados, first {res[name]['first_top'][:3]}", flush=True)
finally:
    B.stop(p)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
if ref:
    R = json.load(open(ref))
    for name in R:
        a, b = R[name], res[name]
        same = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), min(len(a["tokens"]), len(b["tokens"])))
        eq_ids = a["tokens"] == b["tokens"]
        dtop = max((abs(x[1] - y[1]) for x, y in zip(a["first_top"], b["first_top"])), default=None)
        same_top_ids = [x[0] for x in a["first_top"]] == [y[0] for y in b["first_top"]]
        dlp = [abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]) if x is not None and y is not None]
        print(f"{name}: ids {'IGUALES' if eq_ids else f'DIFIEREN desde {same}'} ({len(a['tokens'])}/{len(b['tokens'])}); "
              f"1.er token top-10 ids {'iguales' if same_top_ids else 'distintos'}, max |dlogprob| {dtop}; "
              f"logprob elegido: max |d| {max(dlp) if dlp else None} en {len(dlp)} tokens")
print("hecho", out)
