#!/usr/bin/env python3
"""Lanza la config, pide 300 tokens sin tools y para. Para leer el GGML_VK_PERF_LOGGER del log del servidor."""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B
cfg = json.load(open(sys.argv[1])); p = B.launch(cfg); srv = B.Srv(cfg.get("port", 8090))
for _ in range(300):
    try: urllib.request.urlopen(srv.base + "/health", timeout=2).read(); break
    except Exception: time.sleep(1)
r = srv.chat([{"role": "user", "content": B.PROMPTS[2]}], 300)
print("dec", r["t"]["predicted_per_second"]); B.stop(p)
