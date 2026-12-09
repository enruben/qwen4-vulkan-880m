#!/usr/bin/env python3
"""Perfil por grafo del decode con MTP: lanza la config con GGML_VK_PERF_LOGGER (cada grafo), pide N tokens y para.
Clasifica cada grafo (objetivo con GATED_DELTA_NET, MTP con eh_proj) y su n de tokens. Suma GPU por clase y por op.
Uso: prof_decode.py configs/X.json [N] [CTX] (CTX: documento de CTX tokens como prompt, como el bench largo)"""
import json, os, re, sys, time, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B
cfg = json.load(open(sys.argv[1])); N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 0
cfg["name"] += "-decprof" + (f"-{CTX}" if CTX else ""); cfg["env"] = dict(cfg["env"], GGML_VK_PERF_LOGGER="1", GGML_VK_PERF_LOGGER_FREQUENCY="1")
p = B.launch(cfg); srv = B.Srv(cfg.get("port", 8090))
while not srv.healthy():
    time.sleep(1)
srv.chat([{"role": "user", "content": "Say hello."}], 4, reasoning_effort="none")
log = os.path.join(B.HERE, "logs", cfg["name"] + ".server.log")
mark = len(open(log, errors="replace").read())
prompt = B.document(CTX, seed=CTX)[0] if CTX else B.PROMPTS[2]
r = srv.chat([{"role": "user", "content": prompt}], N, **({"reasoning_effort": "none"} if CTX else {}))
time.sleep(2); B.stop(p)
t = r["t"]
txt = open(log, errors="replace").read()[mark:]
cls_ms, cls_n = collections.Counter(), collections.Counter()
ops = collections.defaultdict(collections.Counter)
ops_n = collections.defaultdict(collections.Counter)
for b in txt.split("Vulkan Timings:")[1:]:
    body = b.split("Total time")[0]
    if "GATED_DELTA_NET" in body:
        m = re.search(r"m=248320 n=(\d+)", body); c = f"objetivo n={m.group(1) if m else '?'}"
    elif "m=2048 n=" in body and "k=4096" in body:
        m = re.search(r"m=2048 n=(\d+) k=4096", body); c = f"mtp n={m.group(1) if m else '?'}"
    else:
        c = "otro"
    s = 0.0
    for l in body.strip().splitlines():
        m = re.match(r"(.+?): (\d+) x ([\d.]+) (us|ms)", l.strip())
        if m:
            v = int(m.group(2)) * float(m.group(3)) * (1000 if m.group(4) == "ms" else 1); s += v
            k = re.sub(r" dst\(.*", "", m.group(1)).strip(" ,"); ops[c][k] += v; ops_n[c][k] += int(m.group(2))
    cls_ms[c] += s; cls_n[c] += 1
gpu = sum(cls_ms.values())
print(f"{cfg['name']}: {t['predicted_n']} tokens en {t['predicted_ms']:.0f} ms ({t['predicted_per_second']:.2f} tok/s con logger) | "
      f"draft_n {t.get('draft_n')} aceptados {t.get('draft_n_accepted')} | GPU {gpu/1000:.0f} ms ({gpu/1000/t['predicted_n']:.2f} ms/token)")
for c, v in cls_ms.most_common():
    print(f"== {c}: {cls_n[c]} grafos, {v/1000:.0f} ms, {v/cls_n[c]/1000:.2f} ms/grafo, {v/1000/t['predicted_n']:.2f} ms/token")
    for k, w in ops[c].most_common(int(os.environ.get("PROF_TOP", "40"))):
        print(f"   {w/cls_n[c]/1000:7.3f} ms/grafo {ops_n[c][k]/cls_n[c]:6.1f} x/grafo  {k[:110]}")
    print(f"   despachos por grafo: {sum(ops_n[c].values())/cls_n[c]:.0f}")
