#!/usr/bin/env python3
"""Fase 0 de PALANCA-npu-incremental.md, medida 1b: prefill real de 47K tokens en la NPU con el modo híbrido de 4 slots.

  fase0_npu.py OUT.json [TAMAÑOS=20000,34000,47000,47000]

Responde a tres cosas que la medida sintética (fase0_traspaso.py) no ve:
- si q4m_run con --max-len 49152 cabe en memoria junto a llama.cpp con 4 slots de 56K (mínimo de MemAvailable);
- el ritmo de la NPU con contexto largo (el ritmo marginal entre 34K y 47K es el de un incremento);
- convertir + restaurar un volcado real de 47K con FLM cargado.
Otro slot genera sin parar durante las medidas (la condición en la que el proxy manda el prompt a la NPU).
"""
import json, os, re, signal, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agentes_hyb as AH
from fase0_traspaso import Load, say
import fase0_traspaso as F

BASE = AH.BASE


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def avail():
    return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2**20


def main(out, sizes="20000,34000,47000,47000"):
    sizes = [int(x) for x in sizes.split(",")]
    logp = os.path.join(HERE, "logs", "fase0", os.environ.get("FASE0_TAG", "npu") + ".server.log")
    env = dict(os.environ, **dict(AH.ENV, HYBRID_NPU_MAX="49152", NPU_BIAS="1.3", STATE_DIR=os.path.join(HERE, "handoff", "fase0")))
    p = subprocess.Popen(["bash", os.path.join(HERE, "..", "serve.sh")], env=env, stdout=open(logp, "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    mem = {"min": 1e9, "stop": False}

    def watch():
        while not mem["stop"]:
            mem["min"] = min(mem["min"], avail())
            time.sleep(0.5)
    res = []
    try:
        t0 = time.monotonic()
        while "npu: ready" not in open(logp, errors="replace").read():
            if p.poll() is not None:
                raise RuntimeError("serve.sh murió: " + open(logp, errors="replace").read()[-800:])
            if time.monotonic() - t0 > 900:
                raise RuntimeError("sin 'npu: ready' en 15 min")
            time.sleep(2)
        say(f"modo híbrido listo en {time.monotonic() - t0:.0f} s, {avail():.1f} GiB disponibles (--max-len 49152)")
        threading.Thread(target=watch, daemon=True).start()
        text = open(os.path.join(HERE, "handoff", "q16k", "prompt.txt")).read() * 3
        toks = post("/tokenize", {"content": text, "add_special": False})["tokens"]
        say(f"{len(toks)} tokens de texto")
        load = Load("decode", 0)
        load.start()
        if not load.started.wait(120):
            raise RuntimeError("la carga de decode no arrancó")
        time.sleep(3)
        d0 = load.n
        time.sleep(15)
        say(f"decode del otro slot sin NPU: {(load.n - d0) / 15:.1f} trozos/s")
        for k, L in enumerate(sizes):
            head = post("/tokenize", {"content": f"<!-- medida {k} {time.time_ns()} -->\n", "add_special": True})["tokens"]
            ids = head + toks[:L - len(head)]
            n0 = len(open(logp, errors="replace").read().splitlines())
            m0, mem["min"] = avail(), 1e9
            d0, t = load.n, time.monotonic()
            c = post("/completion", {"prompt": ids, "n_predict": 4, "temperature": 0, "top_k": 1})
            dt = time.monotonic() - t
            lines = [l for l in open(logp, errors="replace").read().splitlines()[n0:] if "prefill on" in l or "npu failed" in l]
            route = lines[-1] if lines else ""
            m = re.search(r"(\d+) tokens prefilled in ([\d.]+) s .*?save ([\d.]+) ms.*?; convert \+ restore ([\d.]+) s", route)
            r = dict(L=len(ids), total_s=dt, route=route, mem_before=m0, mem_min=mem["min"], other_tokens=load.n - d0,
                     timings=c.get("timings"))
            if m:
                r.update(npu_tokens=int(m[1]), npu_s=float(m[2]), save_ms=float(m[3]), handoff_s=float(m[4]))
            res.append(r)
            json.dump(res, open(out, "w"), indent=1)
            say(f"L={len(ids)}: {route.split('prefill on', 1)[-1].strip()[:140]}; total {dt:.1f} s; "
                f"memoria mínima {mem['min']:.1f} GiB; el otro slot generó {load.n - d0} trozos ({(load.n - d0) / dt:.1f}/s)")
            if p.poll() is not None:
                raise RuntimeError("serve.sh murió")
            time.sleep(5)
        load.stop()
        ok = [r for r in res if "npu_s" in r]
        for a, b in zip(ok, ok[1:]):
            if b["npu_tokens"] > a["npu_tokens"]:
                say(f"ritmo marginal de la NPU entre {a['npu_tokens']} y {b['npu_tokens']} tokens: "
                    f"{(b['npu_tokens'] - a['npu_tokens']) / (b['npu_s'] - a['npu_s']):.0f} tok/s")
    finally:
        mem["stop"] = True
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        subprocess.run(["podman", "stop", "-t", "5", f"qwen4-npu-{AH.PORT}"], capture_output=True)
    say("FASE0_NPU_DONE")


if __name__ == "__main__":
    main(*sys.argv[1:3])
