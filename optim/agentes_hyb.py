#!/usr/bin/env python3
"""Bench de tarea multiagente (agentes.py) contra `MODE=hybrid ../serve.sh`: NPU + iGPU frente a la iGPU sola.

  agentes_hyb.py OUTDIR "H:c2 I:c2 I:c4 H:c4"

Un solo arranque del modo híbrido (llama-server -np 4 con los expertos compartidos, q4m_run --serve con las tablas UD,
hybrid_proxy.py). Paso H: ruta NPU activa (GET /hybrid?npu=1); paso I: ruta NPU apagada, FLM cargado y parado.
Las mismas trazas, slots y servidor en los dos: la única diferencia es quién hace los prefills largos.
Paso con otra letra X: ruta NPU activa con el reparto de la variable HYBV_X (p. ej. HYBV_N="bias=2.2&gather=0.1&job=5").
Cada resultado lleva las líneas "prefill on" del proxy de ese paso (qué motor hizo cada prefill y cuánto tardó).
"""
import json, os, signal, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agentes as A
import bench_llama as B

H = os.path.expanduser
PORT = 8090
BASE = f"http://127.0.0.1:{PORT}"
ENV = dict(
    MODE="hybrid", HYBRID_SLOTS="4", HYBRID_SHARED="1", CTX=str(4 * A.SLOT_CTX), PORT=str(PORT),
    MODEL=H("~/.lmstudio/models/qwen4-test/Qwen4-35B-A3B-UD-Q4_K_XL-fused.gguf"),
    SHARDS=os.path.join(HERE, "d2t", "d2t-64k-q4_K.gguf") + "," + H("~/.lmstudio/models/qwen4-drafts/codemtp-blk40-q8.gguf"),
    FLM_MODEL=H("~/flm-models/models/Qwen4-35B-A3B-NPU2"),
    Q4M_BIN=os.path.join(HERE, "..", "fastflowlm", "flm-dev-kit", "FLM_DLL", "build", "qwen4_moe_npu_ud", "bin"),
    STATE_DIR=os.path.join(HERE, "handoff", "hyb"), HYBRID_MIN_GIB="45",
)


def say(*a):
    print(time.strftime("%T"), *a, flush=True)


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read())


def main(outdir, order):
    os.makedirs(outdir, exist_ok=True)
    logp = os.path.join(HERE, "logs", "agentes-hyb.server.log")
    env = dict(os.environ, **ENV)
    env.update({k[4:]: v for k, v in os.environ.items() if k.startswith("HYB_")})   # HYB_NPU_MIN=..., HYB_FLM_CPUS=...
    p = subprocess.Popen(["bash", os.path.join(HERE, "..", "serve.sh")], env=env, stdout=open(logp, "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    try:
        t0 = time.monotonic()
        while "npu: ready" not in open(logp, errors="replace").read():
            if p.poll() is not None:
                raise RuntimeError("serve.sh murió: " + open(logp, errors="replace").read()[-600:])
            if time.monotonic() - t0 > 900:
                raise RuntimeError("sin 'npu: ready' en 15 min")
            time.sleep(2)
        avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2**20
        say(f"modo híbrido listo en {time.monotonic() - t0:.0f} s, {avail:.1f} GiB disponibles")
        steps = [s.split(":") for s in order.split()]
        for k, (v, step) in enumerate(steps):
            # H: ruta NPU con el reparto del arranque; I: ruta apagada; otra letra X: ruta NPU con HYBV_X ("bias=2.2&gather=0.1")
            st = get(f"/hybrid?npu={0 if v == 'I' else 1}" + ("" if v in "HI" else "&" + os.environ["HYBV_" + v]))
            assert st["npu"] == (v != "I") and st["npu_ready"], st
            say(f"   reparto: {st}")
            mode, n = ("seq", step[3:]) if step.startswith("seq") else ("c", step[1:])
            res = {}
            B.cool_phase(res, step)
            n0 = len(open(logp, errors="replace").read().splitlines())
            say(f"== {v}:{step} ({k + 1}/{len(steps)}), RAM {res['ram_' + step]}")
            out = os.path.join(outdir, f"{k + 1:02d}-{v}-{step}.json")
            r = A.run(BASE, mode, n, out)
            routes = [l for l in open(logp, errors="replace").read().splitlines()[n0:] if "prefill on" in l or "npu" in l.lower()]
            r["routes"] = routes
            r["mem_avail_gib"] = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2**20
            json.dump(r, open(out, "w"), indent=1)
            npu = [l for l in routes if "prefill on npu" in l]
            say(f"   {len(npu)} prefills en la NPU; {r['mem_avail_gib']:.1f} GiB disponibles")
            for l in npu:
                say("   " + l.split("slot", 1)[1][:150])
            if r["errors"]:
                say(f"ERROR en {v}:{step}: {r['errors']}")
            if p.poll() is not None:
                raise RuntimeError("serve.sh murió")
            if not get("/hybrid")["npu_ready"]:
                raise RuntimeError("el motor de la NPU dejó de estar listo")
    finally:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        subprocess.run(["podman", "stop", "-t", "5", f"qwen4-npu-{PORT}"], capture_output=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
