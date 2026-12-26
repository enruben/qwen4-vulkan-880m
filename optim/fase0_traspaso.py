#!/usr/bin/env python3
"""Fase 0 de PALANCA-npu-incremental.md, medida 1: coste fijo de un traspaso NPU -> llama.cpp con contexto largo.

  fase0_traspaso.py OUT.json [TAMAÑOS=20000,34000,47000] [REPS=4]

Mide convertir (flm_state.serialize) + restaurar (POST /slots/1?action=restore) + el token que llama.cpp procesa
después, en un llama-server como el de la tarea multiagente (q4-best-hq4, -np 4, 56K por slot, MTP), sin FLM.
El volcado Q4MSNAP1 es sintético: las filas por token de un volcado real (handoff/q16k.snap) repetidas hasta L
tokens. El tiempo de convertir y de restaurar no depende de los valores, solo del tamaño.
Condiciones: libre (nada más en el servidor), decode (otro slot genera), prefill (otro slot genera y un tercero
hace prefills largos seguidos: el caso de la tarea con 4 agentes).
"""
import http.client, json, os, random, struct, sys, threading, time, urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import agentes as A
import bench_llama as B
import flm_state

DIR = os.path.join(HERE, "handoff", "fase0")
PORT = 8090
BASE = f"http://127.0.0.1:{PORT}"
PROMPT_A = ("<|im_start|>user\nEscribe un tutorial largo y detallado, con ejemplos de código en C++, sobre cómo funciona "
            "una caché KV en un servidor de inferencia de LLM.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def say(*a):
    print(time.strftime("%T"), *a, flush=True)


def make_snap(src, L, out):
    """Volcado de L tokens con las filas de `src` repetidas. Devuelve los tokens."""
    s = flm_state.load(src)
    P0 = s["length"]
    ix = np.arange(L) % P0
    gx = np.arange((L + 3) // 4) % s["idx_pool"][0].shape[0]
    toks = s["tokens"][ix]
    with open(out, "wb", buffering=1 << 22) as f:
        def arr(a):
            a = np.ascontiguousarray(a)
            f.write(struct.pack("<Q", a.size)); f.write(a.data)
        f.write(b"Q4MSNAP1")
        f.write(struct.pack("<6i", L, s["kv_from"], L, s["NL"], s["N_ATTN"], s["KVD"]))
        arr(toks); arr(s["pos"][ix])
        for k in ("kc", "vc", "idx_raw"):
            for a in s[k]:
                arr(a[ix])
        for a in s["idx_pool"]:
            arr(a[gx])
        for k in ("conv", "ssm"):
            for a in s[k]:
                arr(a)
        arr(s["ple_hist"])
    return [int(t) for t in toks]


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Load(threading.Thread):
    """Petición en stream que se corta al parar. kind: decode (genera sin fin) o prefill (prompts largos únicos seguidos)."""

    def __init__(self, kind, slot, text=""):
        super().__init__(daemon=True)
        self.kind, self.slot, self.text = kind, slot, text
        self.stop_ev, self.started, self.n = threading.Event(), threading.Event(), 0

    def run(self):
        while not self.stop_ev.is_set():
            if self.kind == "decode":
                body = {"prompt": f"<!-- {time.time_ns()} -->" + PROMPT_A, "n_predict": 20000, "ignore_eos": True}
            else:
                body = {"prompt": f"<!-- {time.time_ns()} -->\n" + self.text, "n_predict": 1}
                self.started.set()
            body.update(temperature=0, top_k=1, id_slot=self.slot, cache_prompt=True, stream=True)
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
            try:
                c.request("POST", "/completion", body=json.dumps(body), headers={"Content-Type": "application/json"})
                r = c.getresponse()
                while not self.stop_ev.is_set():
                    line = r.readline()
                    if not line:
                        break
                    if line.startswith(b"data:"):
                        d = json.loads(line[5:])
                        if d.get("content"):
                            self.n += 1
                            self.started.set()
                        if d.get("stop"):
                            break
            except Exception as e:  # noqa: BLE001
                say(f"carga {self.kind}: {e!r}")
                time.sleep(1)
            finally:
                c.close()

    def stop(self):
        self.stop_ev.set()
        self.join(timeout=60)


def one(L, ids):
    snap = os.path.join(DIR, f"s{L}.snap")
    state = os.path.join(DIR, f"s{L}.bin")
    t0 = time.monotonic()
    size = flm_state.serialize(snap, ids, state, n_stream=4)
    t1 = time.monotonic()
    r = post("/slots/1?action=restore", {"filename": os.path.basename(state)})
    t2 = time.monotonic()
    c = post("/completion", {"prompt": ids, "n_predict": 1, "temperature": 0, "top_k": 1, "id_slot": 1, "cache_prompt": True})
    t3 = time.monotonic()
    os.remove(state)
    tm = c.get("timings") or {}
    return dict(L=L, bytes=size, convert_s=t1 - t0, restore_s=t2 - t1, restore_srv_ms=(r.get("timings") or {}).get("restore_ms"),
                n_restored=r.get("n_restored"), tok1_s=t3 - t2, prompt_n=tm.get("prompt_n"), cache_n=tm.get("cache_n"),
                total_s=t3 - t0, handoff_s=t2 - t0)


def main(out, sizes="20000,34000,47000", reps="4"):
    sizes, reps = [int(x) for x in sizes.split(",")], int(reps)
    os.makedirs(DIR, exist_ok=True)
    ids = {}
    for L in sizes:
        t = time.monotonic()
        toks = make_snap(os.path.join(HERE, "handoff", "q16k.snap"), L, os.path.join(DIR, f"s{L}.snap"))
        ids[L] = toks + [toks[0]]   # como el proxy: el volcado cubre el prompt menos el último token
        say(f"volcado de {L} tokens: {os.path.getsize(os.path.join(DIR, f's{L}.snap')) / 2**30:.2f} GiB en {time.monotonic() - t:.1f} s")
    cfg = A.variant(json.load(open(os.path.join(HERE, "configs", "q4-best-hq4.json"))), "M")
    cfg["name"] = "fase0-traspaso"
    cfg["args"] += ["--slot-save-path", DIR]
    text = open(os.path.join(HERE, "handoff", "q16k", "prompt.txt")).read() * 2   # ~33K tokens: ~80 s de prefill
    res = []
    p = B.launch(cfg)
    try:
        srv = B.Srv(PORT)
        t0 = time.monotonic()
        while not srv.healthy():
            if p.poll() is not None or time.monotonic() - t0 > 600:
                raise RuntimeError("el servidor no arrancó")
            time.sleep(1)
        say(f"servidor listo en {time.monotonic() - t0:.0f} s")
        one(sizes[0], ids[sizes[0]])   # calentamiento, no cuenta
        for cond in ("libre", "decode", "prefill"):
            loads = []
            if cond != "libre":
                loads.append(Load("decode", 0))
            if cond == "prefill":
                loads.append(Load("prefill", 2, text))
            for l in loads:
                l.start()
            for l in loads:
                if not l.started.wait(120):
                    raise RuntimeError(f"la carga {l.kind} no arrancó")
            time.sleep(3)
            for rep in range(reps):
                for L in sizes:
                    time.sleep(random.uniform(0.5, 4.0))   # fase distinta respecto a los lotes de prefill
                    n0 = loads[0].n if loads else 0
                    r = one(L, ids[L])
                    r.update(cond=cond, rep=rep, ram_c=B.ram_c(), other_tokens=(loads[0].n - n0) if loads else None)
                    res.append(r)
                    say(f"{cond:8s} L={L} convertir {r['convert_s']:.2f} s, restaurar {r['restore_s']:.2f} s "
                        f"(servidor {r['restore_srv_ms'] or 0:.0f} ms), 1 token {r['tok1_s']:.2f} s "
                        f"(prompt_n {r['prompt_n']}, cache {r['cache_n']}), traspaso {r['handoff_s']:.2f} s")
                    json.dump(res, open(out, "w"), indent=1)
            for l in loads:
                l.stop()
            time.sleep(5)
    finally:
        B.stop(p)
        for L in sizes:
            for ext in ("snap", "bin"):
                f = os.path.join(DIR, f"s{L}.{ext}")
                if os.path.exists(f):
                    os.remove(f)
    say("resumen (mediana / máx. del traspaso = convertir + restaurar, s):")
    for cond in ("libre", "decode", "prefill"):
        for L in sizes:
            h = sorted(r["handoff_s"] for r in res if r["cond"] == cond and r["L"] == L)
            t = sorted(r["total_s"] for r in res if r["cond"] == cond and r["L"] == L)
            say(f"  {cond:8s} L={L}: traspaso {h[len(h) // 2]:.2f} / {h[-1]:.2f}; con el 1.er token {t[len(t) // 2]:.2f} / {t[-1]:.2f}")
    say("FASE0_TRASPASO_DONE")


if __name__ == "__main__":
    main(*sys.argv[1:4])
