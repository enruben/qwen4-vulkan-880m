#!/usr/bin/env python3
"""Equivalencia greedy: genera N tokens con temp 0 para 4 prompts y guarda/compara el texto.
Uso: equiv_q4.py configs/X.json out.json [ref.json] [ENV=VAL ...]"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B
cfg = json.load(open(sys.argv[1])); out = sys.argv[2]
ref = sys.argv[3] if len(sys.argv) > 3 and not "=" in sys.argv[3] else None
for kv in [a for a in sys.argv[3:] if "=" in a]:
    k, v = kv.split("=", 1); cfg["env"] = dict(cfg["env"], **{k: v})
cfg["name"] += "-eq"
P = B.PROMPTS[:3] + ["Explica en castellano qué es una red de estado recurrente y por qué es barata en contexto largo."]
p = B.launch(cfg); srv = B.Srv(cfg.get("port", 8090))
while not srv.healthy():
    time.sleep(1)
res = []
for q in P:
    r = srv.chat([{"role": "user", "content": q}], 256, reasoning_effort="none", temperature=0.0, top_k=1)
    res.append(r["text"])
B.stop(p)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
if ref:
    R = json.load(open(ref))
    for i, (a, b) in enumerate(zip(R, res)):
        n = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None)
        print(f"prompt {i}: {'IGUAL' if a == b else f'DIFIERE en el carácter {n} de {len(a)}/{len(b)}'}")
        if a != b and n is not None:
            print("   ref:", repr(a[max(0, n-40):n+40])); print("   new:", repr(b[max(0, n-40):n+40]))
print("hecho", out)
