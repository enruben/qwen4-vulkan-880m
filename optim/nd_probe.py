#!/usr/bin/env python3
"""No determinismo del prefill: un servidor, N prefills del documento de L tokens sin caché, 1 token con logprobs.
Uso: nd_probe.py configs/X.json [N] [L] [ENV=VAL ...]. Imprime el top-3 de cada corrida; distintos = no determinista."""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B
cfg = json.load(open(sys.argv[1]))
args = [a for a in sys.argv[2:] if "=" not in a]
N = int(args[0]) if args else 3
L = int(args[1]) if len(args) > 1 else 16384
for kv in [a for a in sys.argv[2:] if "=" in a]:
    k, v = kv.split("=", 1); cfg["env"] = dict(cfg["env"], **{k: v})
cfg["name"] += "-ndprobe"
p = B.launch(cfg); srv = B.Srv(cfg.get("port", 8090))
while not srv.healthy():
    time.sleep(1)
prompt, codes = B.document(L, seed=L)
outs = []
for i in range(N):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": 1, "temperature": 0.0,
            "top_k": 1, "reasoning_effort": "none", "logprobs": True, "top_logprobs": 3, "cache_prompt": False, "stream": False}
    req = urllib.request.Request(srv.base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    lp = d["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    s = " | ".join(f"{e['token']!r}:{e['logprob']:.7f}" for e in lp)
    outs.append(s)
    print(f"  run {i+1}: {s}", flush=True)
B.stop(p)
print("  DETERMINISTA" if len(set(outs)) == 1 else f"  VARÍA ({len(set(outs))} distintos de {N})")
