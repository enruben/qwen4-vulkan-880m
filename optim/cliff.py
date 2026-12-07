#!/usr/bin/env python3
"""Umbral de ~49K: decode y GTT usada (frente a ttm pages_limit) con prompts de 40K a 53K en un mismo servidor.
Uso: python3 cliff.py configs/X.json [doc_tokens,...] > logs/cliff.txt
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B

D = "/sys/class/drm/card1/device"
cfg = json.load(open(sys.argv[1]))
sizes = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "47400,54600,59300,62900").split(",")]
gtt = lambda: int(open(f"{D}/mem_info_gtt_used").read()) // 2**20
lim = int(open("/sys/module/ttm/parameters/pages_limit").read()) // 256
srv = B.Srv(cfg.get("port", 8090))
p = B.launch(cfg)
try:
    while not srv.healthy():
        if p.poll() is not None:
            sys.exit("el servidor murió")
        time.sleep(1)
    print(f"{time.strftime('%T')} sano: GTT {gtt()} MiB, límite TTM {lim} MiB", flush=True)
    short = [{"role": "user", "content": "Write a C function that parses a CSV line into fields, handling quoted fields. Only the code."}]
    for n in sizes:
        cool = float(os.environ.get("COOL_C", "0"))
        tw = time.monotonic()
        while cool and B.ram_c() > cool and time.monotonic() - tw < 1200:
            time.sleep(5)
        doc, _ = B.document(n, seed=n)
        for tag, msgs in (("largo", [{"role": "user", "content": doc + "\nWrite a long summary of the document's themes."}]),
                          ("corto", short)):
            g0 = gtt()
            logpath = os.path.join(B.HERE, "logs", cfg["name"] + ".server.log")
            sz = os.path.getsize(logpath)
            r = srv.chat(msgs, 192, reasoning_effort="none", temperature=0.0)  # greedy: misma salida y aceptación
            t = r["t"]
            ap = B.acc_per_pos(logpath, sz) or {}
            steps = ap.get("steps") or max(1, t['predicted_n'] - t.get('draft_n_accepted', 0))
            print(f"{time.strftime('%T')} {n} {tag}: prompt {t['prompt_n']} pp {t['prompt_per_second']:.1f} | "
                  f"dec {t['predicted_per_second']:.2f} tok/s ({t['predicted_ms'] / max(1, t['predicted_n']):.1f} ms/tok, "
                  f"acc {t.get('draft_n_accepted', 0) / max(1, t.get('draft_n', 0)):.2f}, "
                  f"{t['predicted_ms'] / steps:.1f} ms/paso, {t['predicted_n'] / steps:.2f} tok/paso) | GTT {g0} -> {gtt()} MiB | RAM {B.ram_c():.1f} °C", flush=True)
finally:
    B.stop(p)
