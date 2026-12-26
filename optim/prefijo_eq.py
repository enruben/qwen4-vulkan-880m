#!/usr/bin/env python3
"""¿Cambia el texto al restaurar el prefijo en vez de calcularlo en el propio slot?

  prefijo_eq.py REQ.json OUT.json

Un agente cada vez, iGPU sola, greedy, 256 tokens, sin nada más en el servidor (sin lotes mezclados con otros slots):
  A: el slot 1 hace el prefill del prompt entero.
  S: el slot 0 hace el prefill del prefijo, se guarda, el slot 1 lo restaura y hace el prefill del resto.
Cada modo dos veces (A A S S): A frente a A da el ruido de fondo; A frente a S, el efecto de compartir.
Informa de los caracteres iguales desde el principio de cada par de textos.
"""
import json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agentes as A
import bench_llama as B
import agentes_prefijo as P


def erase(base):
    for s in range(4):
        urllib.request.urlopen(urllib.request.Request(f"{base}/slots/{s}?action=erase", data=b"{}", method="POST"), timeout=60)


def gen(base, prompt, prefix, shared):
    erase(base)
    if shared:
        A.stream(base, {"prompt": prefix, "n_predict": 0, "temperature": 0, "id_slot": 0, "cache_prompt": True})
        P.post(base, "/slots/0?action=save", {"filename": "eq.bin"})
        P.post(base, "/slots/1?action=restore", {"filename": "eq.bin"})
    _, _, text, tm = A.stream(base, {"prompt": prompt, "n_predict": 256, "temperature": 0, "top_k": 1, "ignore_eos": True,
                                     "id_slot": 1, "cache_prompt": True})
    return text, tm.get("cache_n")


def same(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n, len(a), len(b)


def main(req_path, out):
    os.makedirs(P.STATE, exist_ok=True)
    cfg = A.variant(json.load(open(P.CFG)), "M")
    cfg["name"] += "-prefijo-eq"
    cfg["args"] += ["--slot-save-path", P.STATE, "--cache-ram", "0"]
    p = B.launch(cfg)
    res = []
    try:
        srv, t0 = B.Srv(cfg.get("port", 8090)), time.monotonic()
        while not srv.healthy():
            if p.poll() is not None or time.monotonic() - t0 > 600:
                raise RuntimeError("el servidor no arrancó")
            time.sleep(1)
        prefix = P.prefix_of(srv.base, req_path)
        for i in range(4):
            prompt = P.trace(i, prefix)[0][0]
            runs = [gen(srv.base, prompt, prefix, sh) for sh in (False, False, True, True)]
            t = [r[0] for r in runs]
            r = dict(agent=i, cache=[x[1] for x in runs], AA=same(t[0], t[1]), SS=same(t[2], t[3]),
                     AS=[same(t[a], t[s]) for a in (0, 1) for s in (2, 3)], texts=t)
            res.append(r)
            P.say(f"a{i}: caché {r['cache']}; iguales desde el inicio (de {len(t[0])} caracteres): A/A {r['AA'][0]}, "
                  f"S/S {r['SS'][0]}, A/S {[x[0] for x in r['AS']]}")
            json.dump(res, open(out, "w"), indent=1)
    finally:
        B.stop(p)
        for f in os.listdir(P.STATE):
            if f.endswith(".bin"):
                os.remove(os.path.join(P.STATE, f))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
