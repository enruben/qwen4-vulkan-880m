#!/usr/bin/env python3
"""Bench de prefijo compartido: 4 agentes cuyo prompt empieza igual (herramientas + prompt de sistema de un cliente real).

  agentes_prefijo.py REQ.json "B S S B" OUTDIR

REQ.json: una petición /v1/chat/completions capturada de un cliente agéntico (messages + tools). Su prefijo, hasta el
primer mensaje de usuario, va delante del turno 1 de cada agente (las trazas de agentes.py, con menos contexto inicial
para caber en el slot).

  B: cada agente hace el prefill de su prompt entero en su slot (lo que pasa hoy).
  S: el slot 0 hace el prefill del prefijo una vez, se guarda (/slots/0?action=save) y se restaura en los slots 1-3;
     después arrancan los 4 agentes. El prefill, el guardado y las restauraciones cuentan en el tiempo de la tarea.

Con AGENTS=1 el servidor es `MODE=agents ../serve.sh` (iGPU sola, el mismo proxy sin NPU) y B / S son los mismos.
Con HYB=1 el servidor es `MODE=hybrid ../serve.sh` (NPU + iGPU, el proxy delante), como en agentes_hyb.py, y es el
proxy el que comparte: B = GET /hybrid?share=0, S = GET /hybrid?share=4096. La NPU está activa en los dos. Los 4 pasos
llevan la misma etiqueta, así que el sha del texto de cada turno se compara entre pasos.

Greedy, ignore_eos y n_predict fijo, como agentes.py. Un servidor para todos los pasos, slots vacíos al empezar cada uno.
SMOKE=1: contextos de 1K, un turno, 16 tokens (solo comprueba el mecanismo).
"""
import hashlib, json, os, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agentes as A
import bench_llama as B

SMOKE = os.environ.get("SMOKE") == "1"
CTX0 = [1024] * 4 if SMOKE else [8192, 12288, 16384, 10240]   # con ~19K de prefijo, el agente más largo llega a ~50K
STATE = os.path.join(HERE, "handoff", "prefijo")
CFG = os.path.join(HERE, "configs", "q4-best-c32-z5-fused.json")


def say(*a):
    print(time.strftime("%T"), *a, flush=True)


def post(base, path, body, timeout=600):
    r = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def prefix_of(base, req_path):
    q = json.load(open(req_path))
    full = post(base, "/apply-template", {"messages": q["messages"], "tools": q.get("tools") or []})["prompt"]
    return full[:full.rindex("<|im_start|>user")]


def trace(i, prefix):
    a = A.AGENTS[i]
    ls = A.lines_of(a["files"])
    chunk, pos, nl = A.take(ls, 0, CTX0[i])
    t1 = (f"<|im_start|>user\n[agent {i}] Tool result (read_file {', '.join(a['files'])}, lines 1-{nl}):\n```\n{chunk}\n```\n"
          f"Task: {a['task']}. Write the complete code now. Answer only with code.<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    turns = [(prefix + t1, 16 if SMOKE else a["gen"][0])]
    for k, inc in enumerate([] if SMOKE else a["incs"]):
        chunk, pos2, nl = A.take(ls, pos, inc)
        turns.append(((f"<|im_end|>\n<|im_start|>user\nTool result (read_file, next {nl} lines):\n```\n{chunk}\n```\n"
                       "Update your implementation using the code above. Answer only with code.<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n"), a["gen"][k + 1]))
        pos = pos2
    return turns


def agent(base, i, prefix, t0, recs, err):
    try:
        prompt = ""
        for k, (new, n_pred) in enumerate(trace(i, prefix)):
            if k:
                time.sleep(A.TOOL_S)
            prompt += new
            ts = time.monotonic()
            tf, te, text, tm = A.stream(base, {"prompt": prompt, "n_predict": n_pred, "temperature": 0, "top_k": 1,
                                               "ignore_eos": True, "id_slot": i, "cache_prompt": True})
            prompt += text
            r = dict(agent=i, turn=k + 1, send=ts - t0, first=(tf or te) - t0, end=te - t0, prompt_n=tm.get("prompt_n"),
                     cache_n=tm.get("cache_n"), prompt_ms=tm.get("prompt_ms"), predicted_n=tm.get("predicted_n"),
                     predicted_ms=tm.get("predicted_ms"), sha=hashlib.sha1(text.encode()).hexdigest()[:10])
            recs.append(r)
            say(f"  a{i} t{k + 1}: +{r['prompt_n']} tok (cache {r['cache_n']}), ttft {r['first'] - r['send']:.1f} s, "
                f"fin {r['end']:.1f} s, sha {r['sha']}")
    except Exception as e:  # noqa: BLE001 - se guarda y se informa
        err.append(f"a{i}: {e!r}")


AGENTS = os.environ.get("AGENTS") == "1"   # MODE=agents ../serve.sh: iGPU sola, el proxy sin NPU
HYB = os.environ.get("HYB") == "1" or AGENTS
TAG = str(time.time_ns())


def run(base, v, prefix0, n_prefix, out):
    tag = TAG if HYB else f"{v}-{time.time_ns()}"
    head = "<|im_start|>system\n"
    assert prefix0.startswith(head), prefix0[:40]
    prefix = head + f"[run {tag}]\n" + prefix0[len(head):]   # prefijo distinto en cada paso, igual para los 4 agentes
    for s in range(4):
        urllib.request.urlopen(urllib.request.Request(f"{base}/slots/{s}?action=erase", data=b"{}", method="POST"), timeout=60)
    recs, err, share, t0 = [], [], {}, time.monotonic()
    if HYB:
        with urllib.request.urlopen(f"{base}/hybrid?npu=1&share_drop=1&share={4096 if v == 'S' else 0}", timeout=30) as r:
            st = json.loads(r.read())
        assert (AGENTS or st["npu_ready"]) and st["share"] == (4096 if v == "S" else 0), st
    elif v == "S":
        _, te, _, tm = A.stream(base, {"prompt": prefix, "n_predict": 0, "temperature": 0, "id_slot": 0, "cache_prompt": True})
        share["prefill_s"] = te - t0
        share["prompt_n"] = tm.get("prompt_n")
        t1 = time.monotonic()
        sv = post(base, "/slots/0?action=save", {"filename": "prefijo.bin"})
        share["save_s"], share["n_saved"], share["bytes"] = time.monotonic() - t1, sv.get("n_saved"), sv.get("n_written")
        t1 = time.monotonic()
        for s in (1, 2, 3):
            rs = post(base, f"/slots/{s}?action=restore", {"filename": "prefijo.bin"})
            assert rs.get("n_restored") == sv.get("n_saved"), rs
        share["restore_s"] = time.monotonic() - t1
        share["total_s"] = time.monotonic() - t0
        say(f"  prefijo: prefill {share['prefill_s']:.1f} s ({share['prompt_n']} tok), guardar {share['save_s']:.1f} s "
            f"({(share['bytes'] or 0) / 2**30:.2f} GiB), restaurar ×3 {share['restore_s']:.1f} s")
    th = [threading.Thread(target=agent, args=(base, i, prefix, t0, recs, err)) for i in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    total = time.monotonic() - t0
    recs.sort(key=lambda r: (r["agent"], r["turn"]))
    t1s = [r for r in recs if r["turn"] == 1]
    res = dict(v=v, tag=tag, total_s=total, n_prefix=n_prefix, share=share, errors=err, recs=recs, ram_end=B.ram_c(),
               ttft1=[r["first"] for r in t1s], cache1=[r["cache_n"] for r in t1s],
               pp=sum(r["prompt_n"] or 0 for r in recs), gen=sum(r["predicted_n"] or 0 for r in recs),
               mem_avail_gib=int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2**20)
    json.dump(res, open(out, "w"), indent=1)
    say(f"RESULT {v}: total {total:.1f} s, primer token de cada agente {[round(x, 1) for x in res['ttft1']]} s, "
        f"caché turno 1 {res['cache1']}, prefill {res['pp']} tok, generados {res['gen']}, errores {len(err)}, "
        f"RAM {res['ram_end']:.0f} °C, {res['mem_avail_gib']:.1f} GiB disponibles")
    if v == "S" and not HYB and min(res["cache1"] or [0]) < 0.9 * n_prefix:
        say(f"AVISO: algún agente no reutilizó el prefijo ({res['cache1']} de {n_prefix})")
    return res


def main_hyb(req_path, order, outdir):
    import signal, subprocess
    import agentes_hyb as H
    os.makedirs(outdir, exist_ok=True)
    logp = os.path.join(HERE, "logs", f"agentes-prefijo-{'modo' if AGENTS else 'hyb'}.server.log")
    env = dict(os.environ, **H.ENV)
    ready = "npu: ready"
    if AGENTS:
        env = dict(os.environ, MODE="agents", AGENT_SLOTS="4", CTX=H.ENV["CTX"], PORT=H.ENV["PORT"], MODEL=H.ENV["MODEL"],
                   SHARDS=H.ENV["SHARDS"])
        ready = "listening on"
    p = subprocess.Popen(["bash", os.path.join(HERE, "..", "serve.sh")], env=env, stdout=open(logp, "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.monotonic()
        while ready not in open(logp, errors="replace").read():
            if p.poll() is not None:
                raise RuntimeError("serve.sh murió: " + open(logp, errors="replace").read()[-600:])
            if time.monotonic() - t0 > 900:
                raise RuntimeError(f"sin '{ready}' en 15 min")
            time.sleep(2)
        prefix = prefix_of(H.BASE, req_path)
        n_prefix = len(post(H.BASE, "/tokenize", {"content": prefix})["tokens"])
        say(f"modo híbrido listo en {time.monotonic() - t0:.0f} s; prefijo común de {n_prefix} tokens")
        for k, v in enumerate(order.split()):
            res = {}
            B.cool_phase(res, v)
            n0 = len(open(logp, errors="replace").read().splitlines())
            say(f"== {v} ({k + 1}/{len(order.split())}), RAM {res['ram_' + v]}")
            out = os.path.join(outdir, f"{k + 1:02d}-{v}.json")
            r = run(H.BASE, v, prefix, n_prefix, out)
            r["routes"] = [l for l in open(logp, errors="replace").read().splitlines()[n0:] if "prefill on" in l or "shared prefix" in l]
            json.dump(r, open(out, "w"), indent=1)
            for l in r["routes"]:
                if "prefill on npu" in l or "shared prefix" in l:
                    say("   " + l[:170])
            if r["errors"]:
                say(f"ERROR en {v}: {r['errors']}")
            if p.poll() is not None:
                raise RuntimeError("serve.sh murió")
    finally:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        subprocess.run(["podman", "stop", "-t", "5", f"qwen4-npu-{H.PORT}"], capture_output=True)


def main(req_path, order, outdir):
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(STATE, exist_ok=True)
    cfg = A.variant(json.load(open(CFG)), "M")
    cfg["name"] += "-prefijo"
    cfg["args"] += ["--slot-save-path", STATE, "--cache-ram", "0"]
    p = B.launch(cfg)
    try:
        srv, t0 = B.Srv(cfg.get("port", 8090)), time.monotonic()
        while not srv.healthy():
            if p.poll() is not None or time.monotonic() - t0 > 600:
                raise RuntimeError("el servidor no arrancó")
            time.sleep(1)
        prefix = prefix_of(srv.base, req_path)
        n_prefix = len(post(srv.base, "/tokenize", {"content": prefix})["tokens"])
        say(f"servidor listo en {time.monotonic() - t0:.0f} s; prefijo común de {n_prefix} tokens")
        for k, v in enumerate(order.split()):
            res = {}
            B.cool_phase(res, v)
            say(f"== {v} ({k + 1}/{len(order.split())}), RAM {res['ram_' + v]}")
            r = run(srv.base, v, prefix, n_prefix, os.path.join(outdir, f"{k + 1:02d}-{v}.json"))
            if r["errors"]:
                say(f"ERROR en {v}: {r['errors']}")
            if p.poll() is not None:
                raise RuntimeError("el servidor murió")
    finally:
        B.stop(p)
        for f in os.listdir(STATE):
            if f.endswith(".bin"):
                os.remove(os.path.join(STATE, f))


if __name__ == "__main__":
    (main_hyb if HYB else main)(*sys.argv[1:4])
