#!/usr/bin/env python3
"""Reloj por fase del bucle del servidor (LLAMA_SERVER_TIMINGS=1): código corto y decode tras 16K.
Uso: python3 sptime.py configs/X.json > logs/sptime-X.txt
"""
import json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B

cfg = json.load(open(sys.argv[1]))
srv = B.Srv(cfg.get("port", 8090))
logpath = os.path.join(B.HERE, "logs", cfg["name"] + ".server.log")
p = B.launch(cfg)
try:
    while not srv.healthy():
        if p.poll() is not None:
            sys.exit("el servidor murió")
        time.sleep(1)
    doc, _ = B.document(16384, seed=16384)
    cases = [("código", [{"role": "user", "content": "Write a C function that parses a CSV line into fields, handling quoted fields, plus unit tests. Only the code."}]),
             ("prosa", [{"role": "user", "content": "Escribe un ensayo largo sobre la historia de los ferrocarriles en España."}]),
             ("16K", [{"role": "user", "content": doc + "\nWrite a long summary of the document's themes."}])]
    for tag, msgs in cases:
        sz = os.path.getsize(logpath)
        r = srv.chat(msgs, 768, reasoning_effort="none")
        t = r["t"]
        lines = open(logpath, errors="replace").read()[sz:].splitlines()
        tl = [l.split("TIMINGS ", 1)[1] for l in lines if "TIMINGS " in l]
        steps = re.findall(r"steps = (\d+)", "\n".join(lines))
        print(f"{time.strftime('%T')} {tag}: dec {t['predicted_per_second']:.2f} tok/s, {t['predicted_n']} tok en {t['predicted_ms']:.0f} ms, "
              f"pasos {steps[-1] if steps else '?'}, acept {t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}", flush=True)
        for l in tl:
            print("   ", l, flush=True)
finally:
    B.stop(p)
