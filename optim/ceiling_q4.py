#!/usr/bin/env python3
"""Bytes por token de decode de Qwen4-35B-A3B, desde las cabeceras GGUF. Uso: ceiling_q4.py shard1.gguf [shard2.gguf]"""
import os, sys, re, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py"))
from gguf import GGUFReader
groups = collections.defaultdict(lambda: [0, 0, set()])
meta = {}
for path in sys.argv[1:]:
    r = GGUFReader(path)
    for k, f in r.fields.items():
        if any(s in k for s in ("expert", "block_count", "embedding_length", "context_length", "head_count", "vocab", "engram", "attention.", "ssm", "nextn")):
            try:
                v = f.contents()
            except Exception:
                continue
            if not isinstance(v, list) or len(v) < 8:
                meta[k] = v
    for t in r.tensors:
        n = re.sub(r"blk\.\d+\.", "blk.N.", t.name)
        g = groups[n]; g[0] += 1; g[1] += int(t.n_bytes); g[2].add(t.tensor_type.name)
for k in sorted(meta): print(f"{k} = {meta[k]}")
print()
tot = 0
for n, (c, b, ty) in sorted(groups.items(), key=lambda x: -x[1][1]):
    tot += b; print(f"{n:55s} x{c:3d} {b/1e9:8.3f} GB  {','.join(sorted(ty))}")
print(f"TOTAL {tot/1e9:.2f} GB")
