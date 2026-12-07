#!/usr/bin/env python3
"""Equivalencia greedy en contexto largo: documento de needles de L tokens, temp 0, 128 tokens.
Uso: eq_long.py configs/X.json out.json [L] [ENV=VAL ...]  (guarda texto y aceptación del draft)"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B
cfg = json.load(open(sys.argv[1])); out = sys.argv[2]
L = int(sys.argv[3]) if len(sys.argv) > 3 and "=" not in sys.argv[3] else 16384
for kv in [a for a in sys.argv[3:] if "=" in a]:
    k, v = kv.split("=", 1); cfg["env"] = dict(cfg["env"], **{k: v})
cfg["name"] += "-eqlong"
p = B.launch(cfg); srv = B.Srv(cfg.get("port", 8090))
while not srv.healthy():
    time.sleep(1)
prompt, codes = B.document(L, seed=L)
r = srv.chat([{"role": "user", "content": prompt}], 128, reasoning_effort="none", temperature=0.0, top_k=1)
B.stop(p)
t = r["t"]
res = {"text": r["text"], "accept": round(t["draft_n_accepted"] / t["draft_n"], 3) if t.get("draft_n") else None,
       "dec": t["predicted_per_second"], "needles": sum(c in r["text"] for c in codes)}
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print(out, "accept", res["accept"], "dec", round(res["dec"], 2), "needles", res["needles"])
