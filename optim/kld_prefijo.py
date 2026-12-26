#!/usr/bin/env python3
"""KLD del prefijo compartido: ¿el estado que sale de restaurar un prefijo y seguir es peor que el nativo?

  kld_prefijo.py run OUT.json [docs]     # un servidor (q4-best-c32-z5-fused, -np 1), todos los estados y recorridos
  kld_prefijo.py report OUT.json

Método de kld2.py (25-dic): cada variante es un estado de los n-1 primeros tokens del documento, guardado en fichero
y restaurado; el último token y 256 de continuación (teacher forcing) se evalúan de 1 en 1, top-100.
  ref     prefill nativo del prompt entero (ub 2048).
  ref2    lo mismo otra vez: control (el recorrido debe dar KLD 0).
  c1500   prefill nativo en trozos de 1500: suelo de ruido de cambiar los límites de lote.
  share   lo que hace el proxy: prefill del 60 % inicial, guardar, borrar el slot, restaurar, prefill del resto.
"""
import json, os, statistics as st, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kld2 as K2

CFG = os.path.join(HERE, "configs", "q4-best-c32-z5-fused.json")
VARS = ["ref", "ref2", "c1500", "share"]


def build(srv, v, ids):
    if v == "share":
        p = int(0.6 * len(ids))
        K2.post(srv, "/slots/0?action=erase", {})
        K2.prefill(srv, ids[:p])
        K2.post(srv, "/slots/0?action=save", {"filename": "pfx.bin"})   # entero, con el apéndice: como el proxy
        K2.post(srv, "/slots/0?action=erase", {})
        K2.post(srv, "/slots/0?action=restore", {"filename": "pfx.bin"})
        return [K2.prefill(srv, ids[:len(ids) - 2]), K2.prefill(srv, ids[:len(ids) - 1])]
    return K2.make_state(srv, ids, 1500 if v == "c1500" else None)


def run(out, sel=None):
    docs = K2.load_docs(sel.split(",") if sel else None)
    S = json.load(open(os.path.join(K2.D, "S.json")))
    cfg = json.load(open(CFG))
    cfg["env"] = dict(cfg["env"], CTX="65536")
    tmp = os.path.join(K2.D, "cfg-prefijo.json")
    json.dump(cfg, open(tmp, "w"))
    res = {"K": K2.K, "docs": {}}
    with K2.Server(tmp) as srv:
        for doc, ids in docs.items():
            res["docs"][doc] = {"n": len(ids), "var": {}}
            for v in VARS:
                t0 = time.monotonic()
                pn = build(srv, v, ids)
                pend, nb = K2.save(srv, f"{doc}-{v}.bin")
                K2.post(srv, "/slots/0?action=erase", {})
                K2.post(srv, "/slots/0?action=restore", {"filename": f"{doc}-{v}.bin"})
                dist, bad = K2.walk(srv, ids, S[doc])
                res["docs"][doc]["var"][v] = dist
                os.remove(os.path.join(K2.STATES, f"{doc}-{v}.bin"))
                K2.say(f"{doc} {v}: {len(ids)} tokens, prompt_n {pn}, rs_pend {pend}, {len(dist)} posiciones, "
                       f"pasos con prompt_n != 1: {bad}, {time.monotonic() - t0:.0f} s")
                json.dump(res, open(out, "w"))
    for f in ("pfx.bin",):
        p = os.path.join(K2.STATES, f)
        if os.path.exists(p):
            os.remove(p)
    report(out)


def report(out):
    res = json.load(open(out))["docs"]
    print("| variante | docs | KLD media | mediana | p99 | KLD 1.er token (media) | top-1 igual |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for v in VARS[1:]:
        kls, first, same = [], [], []
        for doc, d in res.items():
            if v not in d["var"]:
                continue
            for i, (P, Q) in enumerate(zip(d["var"]["ref"], d["var"][v])):
                k = K2.kl(P, Q)
                kls.append(k); same.append(P[0][0] == Q[0][0])
                if i == 0:
                    first.append(k)
        if kls:
            s = sorted(kls)
            print(f"| {v} | {len(first)} | {st.mean(kls):.4f} | {st.median(kls):.4f} | {s[int(0.99 * len(s))]:.3f} | "
                  f"{st.mean(first):.4f} | {100 * sum(same) / len(same):.1f} % |")
    print("\npor documento (KLD media): " + "; ".join(
        f"{doc} " + " / ".join(f"{v} {st.mean(K2.kl(P, Q) for P, Q in zip(d['var']['ref'], d['var'][v])):.4f}"
                               for v in VARS[1:] if v in d["var"]) for doc, d in res.items()))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](*sys.argv[2:])
