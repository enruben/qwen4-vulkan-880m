#!/usr/bin/env python3
"""KLD del traspaso NPU (FLM) -> llama.cpp, segunda medida independiente (25-dic). Método:

Todas las variantes son un ESTADO de los primeros n-1 tokens del documento. El último token del prompt y los M tokens
siguientes (S, continuación greedy de la referencia, teacher forcing) se evalúan siempre igual: de 1 en 1, en el mismo
servidor (q4-best-hq4, ub 2048). Así la única diferencia entre variantes es el estado de partida.
  ref      estado nativo de llama.cpp (ub 2048), guardado y restaurado.
  live     el mismo, sin pasar por fichero (control del guardar/restaurar sin apéndice).
  cNNNN    prefill nativo en trozos de NNNN tokens (otro reparto de lotes): suelo de ruido dentro del proceso.
  ub512, f32: estados nativos hechos por otro servidor (otra config) y restaurados aquí: suelo entre configuraciones.
  NAME=PATRON: fichero por documento ({doc} en el patrón); .snap = volcado de FLM (se convierte), .bin = slot de llama.

  kld2.py docs CFG                              # crea handoff/kld2/docs.json (6 documentos) con el tokenizador del servidor
  kld2.py states CFG TAG [--docs a,b] [--gen] [--live c1500,c1000] [--save-live c1500:q2k,q8k]
  kld2.py walk CFG OUT.json NAME=PATRON...      # restaura y recorre
  kld2.py report REFNAME FILE.json...           # tabla frente a REFNAME (de cualquiera de los ficheros)
  kld2.py mix TPL.bin SRC(.bin|.snap) OUT.bin PARTES   # PARTES: kv,idx,conv,ssm,ple o capas p. ej. kv:0-4 (de SRC a TPL)
"""
import json, math, os, random, statistics as st, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import bench_llama as B

D = os.path.join(HERE, "handoff", "kld2")
STATES = os.path.join(D, "states")
K = int(os.environ.get("KLD_K", "100"))
M = int(os.environ.get("KLD_M", "256"))
HEAD = "<|im_start|>user\n{q}\n"
TAIL = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def post(srv, path, body, timeout=3600):
    req = urllib.request.Request(srv.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Server:
    def __init__(self, cfg_path):
        os.makedirs(STATES, exist_ok=True)
        cfg = json.load(open(cfg_path))
        cfg["args"] = list(cfg.get("args", [])) + ["--slot-save-path", STATES]
        cfg["name"] = cfg["name"] + "-kld2"
        self.cfg = cfg

    def __enter__(self):
        self.p = B.launch(self.cfg)
        self.srv = B.Srv(self.cfg.get("port", 8090))
        t0 = time.monotonic()
        while not self.srv.healthy():
            if self.p.poll() is not None or time.monotonic() - t0 > 900:
                B.stop(self.p)
                raise RuntimeError("el servidor no arrancó")
            time.sleep(1)
        return self.srv

    def __exit__(self, *a):
        B.stop(self.p)


def say(*a):
    print(time.strftime("%T"), *a, flush=True)


def load_docs(sel=None):
    docs = json.load(open(os.path.join(D, "docs.json")))
    return {k: v["ids"] for k, v in docs.items() if not sel or k in sel}


def mkdocs(cfg):
    out = os.path.join(D, "docs.json")
    docs = {d: json.load(open(os.path.join(HERE, "handoff", d, "ud", "ids.json")))["p"] for d in ("q2k", "q8k", "q16k")}
    src = os.path.join(HERE, "..", "llama.cpp")
    rd = lambda *p: open(os.path.join(*p), errors="replace").read()
    new = {   # nombre: (pregunta, cuerpo, tokens de cuerpo)
        "q4k": ("Explica qué hace este código y señala posibles errores.\n```cpp", rd(src, "src", "llama-sampler.cpp")[20000:], 4000),
        "p12k": ("Resume este registro de experimentos: qué se adoptó, qué se rechazó y por qué.\n", rd(HERE, "PLAN.md")[:90000], 12000),
        "q32k": ("Revisa estos ficheros y explica cómo se relacionan entre sí.\n```cpp",
                 rd(src, "src", "llama-context.cpp") + "\n```\n```cpp\n" + rd(src, "src", "llama-memory-recurrent.cpp"), 30000),
    }
    with Server(cfg) as srv:
        tok = lambda s: post(srv, "/tokenize", {"content": s, "add_special": False, "parse_special": True})["tokens"]
        for name, (q, body, nb) in new.items():
            b = tok(body)
            assert len(b) >= nb, (name, len(b))
            close = "\n```" if "```" in q else ""
            ids = tok(HEAD.format(q=q)) + b[:nb] + tok(close + TAIL)
            docs[name] = {"ids": ids}
    json.dump(docs, open(out, "w"))
    say("docs:", {k: len(v["ids"]) for k, v in docs.items()})


def prefill(srv, ids):
    d = post(srv, "/completion", {"prompt": ids, "n_predict": 0, "cache_prompt": True, "id_slot": 0})
    return d["timings"].get("prompt_n")


def make_state(srv, ids, chunk=None):
    """Estado de ids[:n-1] en el slot 0: prefill nativo hasta n-2 (en trozos si chunk) y el token n-2 solo, para que el
    estado recurrente quede confirmado (rs_pend = 0) como en el volcado de FLM."""
    post(srv, "/slots/0?action=erase", {})
    n, pn = len(ids), []
    if chunk:
        for k in range(chunk, n - 2, chunk):
            pn.append(prefill(srv, ids[:k]))
    pn.append(prefill(srv, ids[:n - 2]))
    pn.append(prefill(srv, ids[:n - 1]))
    return pn


def save(srv, fname):
    import llstate as L
    post(srv, "/slots/0?action=save", {"filename": fname})
    p = os.path.join(STATES, fname)
    stt = L.parse(p)
    pend = [t.get("rs_pend") for t in stt["tensors"] if t["name"] == "recr.meta"]
    os.truncate(p, stt["payload_end"])       # sin el apéndice del servidor (estado del borrador MTP): como el de FLM
    return pend, stt["payload_end"]


def step(srv, prompt):
    d = post(srv, "/completion", {"prompt": prompt, "n_predict": 1, "temperature": 0, "top_k": 1, "n_probs": K,
                                  "cache_prompt": True, "id_slot": 0})
    top = d["completion_probabilities"][0]["top_logprobs"]
    return [(x["id"], x["logprob"]) for x in top], d["timings"].get("prompt_n")


def walk(srv, ids, S):
    out, bad = [], 0
    for i in range(len(S) + 1):
        t, n = step(srv, ids + S[:i])
        out.append(t); bad += n != 1
    return out, bad


def states(cfg, tag, *opts):
    o = dict(a.lstrip("-").split("=", 1) if "=" in a else (a.lstrip("-"), "1") for a in opts)
    docs = load_docs(o.get("docs", "").split(",") if o.get("docs") else None)
    live = [v for v in o.get("live", "").split(",") if v]
    save_live = {}
    for it in o.get("save-live", "").split(";"):
        if it:
            v, ds = it.split(":"); save_live[v] = ds.split(",")
    sp = os.path.join(D, "S.json")
    S = json.load(open(sp)) if os.path.exists(sp) else {}
    res = {"cfg": tag, "K": K, "docs": {}}
    outp = os.path.join(D, f"live-{tag}.json")
    with Server(cfg) as srv:
        for doc, ids in docs.items():
            t0 = time.monotonic()
            pn = make_state(srv, ids)
            pend, nb = save(srv, f"{doc}-{tag}.bin")
            say(f"{doc} {tag}: {len(ids)} tokens, prefill {time.monotonic() - t0:.0f} s, prompt_n {pn}, rs_pend {pend}, {nb / 1e6:.0f} MB")
            if "gen" in o and doc not in S:
                d = post(srv, "/completion", {"prompt": ids, "n_predict": M, "temperature": 0, "top_k": 1, "cache_prompt": True,
                                              "id_slot": 0, "return_tokens": True})
                S[doc] = d["tokens"]
                json.dump(S, open(sp, "w"))
                say(f"{doc}: S de {len(S[doc])} tokens: {d['content'][:80]!r}")
            for v in live:
                chunk = int(v[1:]) if v.startswith("c") else None
                t0 = time.monotonic()
                pn = make_state(srv, ids, chunk)
                if doc in save_live.get(v, []):
                    save(srv, f"{doc}-{v}.bin")
                dist, bad = walk(srv, ids, S[doc])
                res["docs"].setdefault(doc, {"n": len(ids), "var": {}})["var"][v] = dist
                say(f"{doc} {v}: {len(dist)} posiciones en {time.monotonic() - t0:.0f} s, pasos con prompt_n != 1: {bad}")
                json.dump(res, open(outp, "w"))


def resolve(pattern, doc, ids):
    """Devuelve (fichero en STATES, temporal?)."""
    import flm_state as C
    p = pattern.format(doc=doc)
    if not os.path.exists(p):
        return None, False
    if p.endswith(".snap"):
        b = os.path.join(STATES, f"tmp-{os.getpid()}.bin")
        C.serialize(p, ids, b)
        return b, True
    if os.path.dirname(os.path.abspath(p)) != os.path.abspath(STATES):
        b = os.path.join(STATES, f"tmp-{os.getpid()}.bin")
        os.symlink(os.path.abspath(p), b)
        return b, True
    return p, False


def walk_cmd(cfg, out, *variants):
    docs = load_docs(os.environ["KLD_DOCS"].split(",") if os.environ.get("KLD_DOCS") else None)
    S = json.load(open(os.path.join(D, "S.json")))
    res = json.load(open(out)) if os.path.exists(out) else {"K": K, "docs": {}}
    with Server(cfg) as srv:
        for doc, ids in docs.items():
            for v in variants:
                name, pat = v.split("=", 1)
                f, tmp = resolve(pat, doc, ids)
                if f is None:
                    continue
                t0 = time.monotonic()
                try:
                    post(srv, "/slots/0?action=erase", {})
                    post(srv, "/slots/0?action=restore", {"filename": os.path.basename(f)})
                    dist, bad = walk(srv, ids, S[doc])
                finally:
                    if tmp:
                        os.remove(f)
                res["docs"].setdefault(doc, {"n": len(ids), "var": {}})["var"][name] = dist
                say(f"{doc} {name}: {len(dist)} posiciones en {time.monotonic() - t0:.0f} s, pasos con prompt_n != 1: {bad}")
                json.dump(res, open(out, "w"))


def kl(P, Q):
    """KL(P || Q) con los top-K de cada uno; la masa fuera del top-K va a una cola común."""
    if any(l is None for _, l in P) or any(l is None for _, l in Q):
        return float("nan")
    p = {i: math.exp(l) for i, l in P}
    q = {i: math.exp(l) for i, l in Q}
    qmin = max(1e-12, min(q.values()))
    s = 0.0
    for i, pi in p.items():
        s += pi * math.log(pi / q.get(i, qmin))
    pt, qt = max(1e-12, 1 - sum(p.values())), max(1e-12, 1 - sum(q.get(i, 0) for i in p))
    return max(0.0, s + pt * math.log(pt / qt))


def report(refname, *files):
    var = {}                                   # nombre -> doc -> dist
    for f in files:
        for doc, d in json.load(open(f))["docs"].items():
            for v, dist in d["var"].items():
                var.setdefault(v, {})[doc] = dist
    R = var[refname]
    rng = random.Random(1)
    buckets = [("1.º", 0, 1), ("2–16", 1, 16), ("17–64", 16, 64), ("65–", 64, 10 ** 6)]
    print(f"Referencia: {refname}. KLD(ref || variante), top-{K} + cola.\n")
    print("| variante | docs | pos. | KLD media [IC 95 %] | mediana | p90 | p99 | top-1 igual | " + " | ".join(f"media {b[0]}" for b in buckets) + " |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|" + "---:|" * len(buckets))
    per_doc = {}
    for v, dd in var.items():
        if v == refname:
            continue
        ks, t1, bk, nan = [], [], {b[0]: [] for b in buckets}, 0
        for doc, dist in dd.items():
            if doc not in R:
                continue
            kd = [kl(a, b) for a, b in zip(R[doc], dist)]
            nan += sum(k != k for k in kd)
            ok = [k for k in kd if k == k]
            per_doc.setdefault(v, {})[doc] = (st.mean(ok) if ok else float("nan"), kd[0])
            ks += ok
            t1 += [a[0][0] == b[0][0] for a, b in zip(R[doc], dist)]
            for name, lo, hi in buckets:
                bk[name] += [k for k in kd[lo:hi] if k == k]
        if not ks:
            print(f"| {v} | {len(dd)} | 0 | — (no finitas: {nan}) |"); continue
        boot = sorted(st.mean(rng.choices(ks, k=len(ks))) for _ in range(1000))
        s = sorted(ks)
        q = lambda f: s[int(f * (len(s) - 1))]
        print(f"| {v} | {len(dd)} | {len(ks)} | {st.mean(ks):.4f} [{boot[25]:.4f}–{boot[974]:.4f}] | {st.median(ks):.4f} | {q(.9):.3f} | "
              f"{q(.99):.3f} | {100 * sum(t1) / len(t1):.1f} % | " + " | ".join(f"{st.mean(bk[b[0]]):.4f}" if bk[b[0]] else "—" for b in buckets)
              + " |" + (f" {nan} no finitas" if nan else ""))
    docs = [d for d in R if any(d in v for v in per_doc.values())]
    print("\nPor documento: KLD media (KLD del 1.er token)\n\n| variante | " + " | ".join(docs) + " |\n|---|" + "---:|" * len(docs))
    for v, dd in per_doc.items():
        print(f"| {v} | " + " | ".join(f"{dd[d][0]:.4f} ({dd[d][1]:.3f})" if d in dd else "—" for d in docs) + " |")


GROUPS = {"kv": ("attn.k", "attn.v"), "k": ("attn.k",), "v": ("attn.v",), "idx": ("idx.k",), "conv": ("recr.r",), "ssm": ("recr.s",),
          "ple": ("recr.p",)}


def mix(tpl, src, out, parts):
    """Copia de SRC a TPL los tensores de PARTES (grupo o grupo:a-b con índices de tensor del grupo)."""
    import numpy as np, tempfile
    import llstate as L, flm_state as C
    tmp = None
    if src.endswith(".snap"):
        s = C.load(src)
        tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=STATES).name
        C.serialize(src, [int(t) for t in s["tokens"]], tmp)
        src = tmp
    a, b = L.parse(tpl), L.parse(src)
    if tmp:
        os.remove(tmp)
    assert [(t["name"], t.get("rows"), t.get("row_bytes")) for t in a["tensors"]] == [(t["name"], t.get("rows"), t.get("row_bytes")) for t in b["tensors"]], "layouts distintos"
    assert all(t.get("rs_pend", 0) == 0 for t in a["tensors"] + b["tensors"] if t["name"] == "recr.meta"), "rs_pend != 0"
    buf = bytearray(a["bytes"][:a["payload_end"]])
    TB = {t["name"]: t for t in b["tensors"]}
    n = 0
    for part in parts.split(","):
        g, _, rng_ = part.partition(":")
        lo, hi = (map(int, rng_.split("-")) if rng_ else (0, 10 ** 6))
        for t in a["tensors"]:
            if "off" not in t:
                continue
            kind = t["name"].rstrip("0123456789")
            if kind in GROUPS[g] and lo <= int(t["name"][len(kind):]) <= hi:
                u = TB[t["name"]]
                nb = t["rows"] * t["row_bytes"]
                buf[t["off"]:t["off"] + nb] = b["bytes"][u["off"]:u["off"] + nb]
                n += 1
    open(out, "wb").write(buf)
    print(f"{out}: {n} tensores de {os.path.basename(src)} sobre {os.path.basename(tpl)}")


if __name__ == "__main__":
    {"docs": mkdocs, "states": states, "walk": walk_cmd, "report": report, "mix": mix}[sys.argv[1]](*sys.argv[2:])
