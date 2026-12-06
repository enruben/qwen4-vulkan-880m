#!/usr/bin/env python3
"""¿Muestrea bien? Pide tokens a temp 1 con post_sampling_probs y compara p(elegido) con su esperanza.
Uso: sample_check.py config.json. Imprime: n, media p(elegido), media sum p^2 sobre top-20, fracción p<0.001."""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B
cfg = json.load(open(sys.argv[1])); p = B.launch(cfg); base = f"http://127.0.0.1:{cfg.get('port', 8090)}"
for _ in range(300):
    try: urllib.request.urlopen(base + "/health", timeout=2).read(); break
    except Exception: time.sleep(1)
sel, exp, low, n = 0.0, 0.0, 0, 0
for i, pr in enumerate(B.PROMPTS):
    body = {"prompt": pr + "\n", "n_predict": 120, "n_probs": 20, "post_sampling_probs": True, "seed": 100 + i, "temperature": 1.0}
    d = json.load(urllib.request.urlopen(urllib.request.Request(base + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    for c in d.get("completion_probabilities", []):
        ps = c.get("prob", 1.0); tops = [t["prob"] for t in c.get("top_probs", [])]
        sel += ps; exp += sum(t * t for t in tops); low += ps < 0.001; n += 1
B.stop(p)
print(f"{cfg['name']}: n {n}  media p(elegido) {sel/n:.3f}  media sum p^2 (top20) {exp/n:.3f}  frac p<0.001 {low/n:.3f}")
