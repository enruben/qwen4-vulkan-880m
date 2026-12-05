#!/usr/bin/env python3
"""Aceptación MTP y decode en respuestas en castellano (sin thinking). Uso: acc_es.py configs/X.json"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B
P = ["Explica en castellano, con detalle, cómo funciona la decodificación especulativa en un modelo de lenguaje.",
     "Escribe en castellano una guía paso a paso para preparar una paella valenciana para seis personas.",
     "Redacta en castellano un correo formal a un proveedor para reclamar un pedido que llegó incompleto."]
cfg = json.load(open(sys.argv[1])); cfg["name"] += "-es"
tw = time.monotonic()
while B.ram_c() > float(os.environ.get("COOL_C", "55")) and time.monotonic() - tw < 1200:
    time.sleep(5)
c0 = B.ram_c(); p = B.launch(cfg); srv = B.Srv(cfg.get("port", 8090))
while not srv.healthy():
    time.sleep(1)
srv.chat([{"role": "user", "content": "Hola."}], 4, reasoning_effort="none")
dn = da = 0; tps = []
for q in P:
    r = srv.chat([{"role": "user", "content": q}], 400, reasoning_effort="none")
    dn += r["t"].get("draft_n", 0); da += r["t"].get("draft_n_accepted", 0); tps.append(r["t"]["predicted_per_second"])
c1 = B.ram_c(); B.stop(p)
print(f"{cfg['name']}: RAM {c0:.0f}->{c1:.0f} °C | acept {da}/{dn} = {da/max(dn,1):.3f} | tok/s {' '.join(f'{x:.2f}' for x in tps)}")
