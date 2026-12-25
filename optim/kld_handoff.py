#!/usr/bin/env python3
"""KLD del traspaso NPU (FLM) -> llama.cpp sobre muchas posiciones, frente al ruido propio del motor.

  kld_handoff.py collect CFG OUT.json VARIANT...   # un servidor; VARIANT = native | split | NAME=SNAPDIR
  kld_handoff.py report REF.json OTHER.json...      # KLD, top-1 y logprob frente a la variante native de REF

Documentos: handoff/{q2k,q8k,q16k}/ud (ids.json = prompt; native.json = continuación greedy nativa de 128 tokens, S).
Para cada variante y documento, distribución top-K del siguiente token en las posiciones n (1.er token tras el prompt)
y n+1..n+128 (forzando S, teacher forcing): una petición /completion por posición, n_predict 1, prompt cacheado, así
que cada paso evalúa 1 token sobre el estado de la variante.
  native: prefill propio de llama.cpp (ubatch de la config).
  split:  el mismo prefill en trozos de 1500 tokens (otro reparto de lotes: suelo numérico dentro del proceso).
  NAME=SNAPDIR: restaura SNAPDIR/<doc>.snap (volcado de FLM de n-1 tokens, convertido con tools/flm_state.serialize).
Con otra config (p. ej. ub 512), la variante native de ese servidor da el suelo entre configuraciones.
"""
import json, math, os, statistics as st, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import bench_llama as B

DOCS = os.environ.get("KLD_DOCS", "q2k q8k q16k").split()
K = int(os.environ.get("KLD_K", "40"))
M = int(os.environ.get("KLD_M", "128"))
SLOTS = os.path.join(HERE, "handoff", "kld-slots")


def post(srv, path, body, timeout=3600):
    req = urllib.request.Request(srv.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def step(srv, prompt):
    d = post(srv, "/completion", {"prompt": prompt, "n_predict": 1, "temperature": 0, "top_k": 1, "n_probs": K,
                                  "cache_prompt": True, "id_slot": 0})
    top = d["completion_probabilities"][0]["top_logprobs"]
    return [(x["id"], x["logprob"]) for x in top], d["timings"].get("prompt_n")


def walk(srv, ids, S):
    out, pn = [], []
    for i in range(len(S) + 1):
        t, n = step(srv, ids + S[:i])
        out.append(t); pn.append(n)
    return out, pn


def collect(cfg_path, out, *variants):
    import flm_state as C
    os.makedirs(SLOTS, exist_ok=True)
    cfg = json.load(open(cfg_path))
    cfg["args"] = list(cfg.get("args", [])) + ["--slot-save-path", SLOTS]
    cfg["name"] = cfg["name"] + "-kld"
    p = B.launch(cfg)
    srv = B.Srv(cfg.get("port", 8090))
    t0 = time.monotonic()
    while not srv.healthy():
        if p.poll() is not None or time.monotonic() - t0 > 600:
            raise RuntimeError("el servidor no arrancó")
        time.sleep(1)
    res = {"cfg": cfg["name"], "args": cfg["args"], "K": K, "docs": {}}
    try:
        for doc in DOCS:
            dd = os.path.join(HERE, "handoff", doc, "ud")
            ids = json.load(open(os.path.join(dd, "ids.json")))["p"]["ids"]
            S = json.load(open(os.path.join(dd, "native.json")))["cont"]["tokens"][:M]
            res["docs"][doc] = {"n": len(ids), "S": S, "var": {}}
            for v in variants:
                post(srv, "/slots/0?action=erase", {})
                tv = time.monotonic()
                if v == "split":
                    for k in range(1500, len(ids), 1500):
                        post(srv, "/completion", {"prompt": ids[:k], "n_predict": 0, "cache_prompt": True, "id_slot": 0})
                elif "=" in v:
                    name, snapdir = v.split("=", 1)
                    b = os.path.join(SLOTS, f"{doc}-{name}.bin")
                    C.serialize(os.path.join(snapdir, f"{doc}.snap"), ids, b)
                    post(srv, "/slots/0?action=restore", {"filename": os.path.basename(b)})
                    os.remove(b)
                name = v.split("=", 1)[0]
                dist, pn = walk(srv, ids, S)
                res["docs"][doc]["var"][name] = {"dist": dist, "prompt_n": pn}
                extra = [x for x in pn[1:] if x != 1]
                print(f"{time.strftime('%T')} {doc} {name}: {len(dist)} posiciones en {time.monotonic() - tv:.0f} s, "
                      f"prompt_n del 1.er paso {pn[0]}, pasos con prompt_n != 1: {len(extra)}", flush=True)
                json.dump(res, open(out, "w"))
    finally:
        B.stop(p)


def kl(P, Q):
    """KL(P || Q) con los top-K de cada uno; la masa fuera del top-K va a una cola común."""
    if any(l is None for _, l in P) or any(l is None for _, l in Q):
        return float("nan")   # logprob no finito (NaN en el estado): se cuenta aparte
    p = {i: math.exp(l) for i, l in P}
    q = {i: math.exp(l) for i, l in Q}
    qmin = max(1e-12, min(q.values()))
    s = 0.0
    for i, pi in p.items():
        s += pi * math.log(pi / q.get(i, qmin))
    pt, qt = max(1e-12, 1 - sum(p.values())), max(1e-12, 1 - sum(q.get(i, 0) for i in p))
    return s + pt * math.log(pt / qt)


def report(ref_path, *others):
    ref = json.load(open(ref_path))
    files = [(ref_path, ref)] + [(f, json.load(open(f))) for f in others]
    print("| fuente | variante | doc | KLD media | KLD mediana | KLD p99 | KLD 1.er token | top-1 igual | Δ logprob de S (media abs.) |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    agg = {}
    for f, r in files:
        for doc, d in r["docs"].items():
            R = ref["docs"][doc]["var"]["native"]["dist"]
            S = ref["docs"][doc]["S"]
            for v, x in d["var"].items():
                if f == ref_path and v == "native":
                    continue
                D = x["dist"]
                ks_all = [kl(a, b) for a, b in zip(R, D)]
                ks = [k for k in ks_all if k == k]
                nan = len(ks_all) - len(ks)
                top1 = sum(a[0][0] == b[0][0] for a, b in zip(R, D)) / len(D)
                lp = []
                for j, (a, b) in enumerate(zip(R[:-1], D[:-1])):
                    ta, tb = dict(a), dict(b)
                    if S[j] in ta and S[j] in tb and ta[S[j]] is not None and tb[S[j]] is not None:
                        lp.append(abs(ta[S[j]] - tb[S[j]]))
                ks_s = sorted(ks)
                tag = f"{os.path.basename(f)[:-5]}:{v}"
                if not ks:
                    print(f"| {os.path.basename(f)[:-5]} | {v} | {doc} | — | — | — | — | {top1 * 100:.0f} % | — | {nan} posiciones no finitas (todas)")
                    agg.setdefault(tag, [[], 0])[1] += nan
                    continue
                agg.setdefault(tag, [[], 0])
                agg[tag][0].extend(ks); agg[tag][1] += nan
                print(f"| {os.path.basename(f)[:-5]} | {v} | {doc} | {st.mean(ks):.4f} | {st.median(ks):.4f} | "
                      f"{ks_s[int(0.99 * (len(ks_s) - 1))]:.3f} | {ks_all[0]:.4f} | {top1 * 100:.0f} % | "
                      f"{st.mean(lp) if lp else float('nan'):.3f} |" + (f" {nan} posiciones no finitas" if nan else ""))
    print("\nMedia de los 3 documentos:")
    for tag, (ks, nan) in agg.items():
        print(f"  {tag}: KLD media {st.mean(ks):.4f}, mediana {st.median(ks):.4f} ({len(ks)} posiciones"
              + (f", {nan} no finitas" if nan else "") + ")")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(*sys.argv[2:])
    else:
        report(*sys.argv[2:])
