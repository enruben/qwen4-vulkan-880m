#!/usr/bin/env python3
"""Velocidad de decode frente a la temperatura de la RAM: decode corto greedy (misma salida, misma aceptación) entre
prefills de 16K que calientan la RAM, y luego en reposo mientras se enfría. Uso: python3 heat.py configs/X.json [ciclos]"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B

cfg = json.load(open(sys.argv[1]))
cycles = int(sys.argv[2]) if len(sys.argv) > 2 else 8
srv = B.Srv(cfg.get("port", 8090))
p = B.launch(cfg)
short = [{"role": "user", "content": "Write a C function that parses a CSV line into fields, handling quoted fields. Only the code."}]


def probe(tag):
    r0 = B.ram_c()
    r = srv.chat(short, 160, reasoning_effort="none", temperature=0.0)
    t = r["t"]
    print(f"{time.strftime('%T')} {tag}: RAM {r0:.1f} °C | dec {t['predicted_per_second']:.2f} tok/s "
          f"({t['predicted_ms'] / max(1, t['predicted_n']):.1f} ms/tok, acc {t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)})", flush=True)


try:
    while not srv.healthy():
        if p.poll() is not None:
            sys.exit("el servidor murió")
        time.sleep(1)
    probe("inicio")
    for i in range(cycles):
        doc, _ = B.document(19000, seed=7000 + i)
        r = srv.chat([{"role": "user", "content": doc + "\nReply OK."}], 2, reasoning_effort="none")
        print(f"{time.strftime('%T')} prefill {r['t']['prompt_n']} a {r['t']['prompt_per_second']:.1f} tok/s", flush=True)
        probe(f"tras prefill {i + 1}")
    for i in range(8):
        time.sleep(30)
        probe(f"reposo {30 * (i + 1)} s")
finally:
    B.stop(p)
