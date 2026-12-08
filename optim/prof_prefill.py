#!/usr/bin/env python3
"""Perfil por op del prefill: lanza la config con GGML_VK_PERF_LOGGER (cada grafo), manda un documento de L tokens
con max_tokens 1 y para. Suma todos los bloques del log por op. Uso: prof_prefill.py configs/X.json [L] [INC]
Con INC > 0 manda después el mismo documento más INC tokens (prefill incremental sobre la caché, como el t2 del bench
agéntico) y perfila las dos peticiones por separado. Con COOL_PHASE_C espera a que la RAM se enfríe antes de cada una."""
import json, os, re, sys, time, collections, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B
cfg = json.load(open(sys.argv[1])); L = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
INC = int(sys.argv[3]) if len(sys.argv) > 3 else 0
cfg["name"] += "-ppprof"; cfg["env"] = dict(cfg["env"], GGML_VK_PERF_LOGGER="1", GGML_VK_PERF_LOGGER_FREQUENCY="1")
p = B.launch(cfg); srv = B.Srv(cfg.get("port", 8090))
while not srv.healthy():
    time.sleep(1)
srv.chat([{"role": "user", "content": "Say hello."}], 4, reasoning_effort="none")
log = os.path.join(B.HERE, "logs", cfg["name"] + ".server.log")


def profile(label, content):
    res = {}; B.cool_phase(res, label)
    mark = len(open(log, errors="replace").read())
    r = srv.chat([{"role": "user", "content": content}], 1, reasoning_effort="none")
    time.sleep(2)
    txt = open(log, errors="replace").read()[mark:]
    tot, cnt = collections.Counter(), collections.Counter(); nblk = 0
    for b in txt.split("Vulkan Timings:")[1:]:
        nblk += 1
        for l in b.split("Total time")[0].strip().splitlines():
            m = re.match(r"(.+?): (\d+) x ([\d.]+) (us|ms)", l.strip())
            if m:
                k = re.sub(r" dst\(.*", "", m.group(1)).strip(" ,")
                k = re.sub(r" (batch|n)=\d+", "", k)
                tot[k] += int(m.group(2)) * float(m.group(3)) * (1000 if m.group(4) == "ms" else 1); cnt[k] += int(m.group(2))
    s = sum(tot.values()); t = r["t"]
    print(f"{cfg['name']} {label}: prompt_n {t['prompt_n']} (cache {t.get('cache_n', 0)}) prompt_ms {t['prompt_ms']:.0f} "
          f"({t['prompt_per_second']:.1f} tok/s) | GPU {s/1000:.0f} ms en {nblk} grafos | RAM {res[f'ram_{label}']}")
    for k, v in tot.most_common(int(os.environ.get("PPPROF_TOP", "40"))):
        print(f"{v/1000:9.1f} ms {v/s*100:5.1f}%  x{cnt[k]:6d}  {k[:110]}")
    print(flush=True)


prompt, _ = B.document(L, seed=99)
profile("frio", prompt)
if INC:
    extra, _ = B.document(INC, seed=100)
    profile("inc", prompt + "\n\n" + extra)
B.stop(p)
