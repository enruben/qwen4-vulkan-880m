#!/usr/bin/env python3
"""Bench de tarea multiagente: N agentes de programación sobre un llama-server con -np 4 (un slot por agente).

  agentes.py queue CFG.json ORDER OUTDIR     # arranca el servidor una vez y ejecuta ORDER, p. ej. "seq4 c2 c3 c4"
  agentes.py run BASE MODE N OUT.json        # una pasada contra un servidor ya arrancado (MODE seq | c)

Cada agente tiene una traza fija: turno 1 = resultado de herramienta con su contexto inicial (16–32K tokens de código
de llama.cpp a274a39) y una respuesta de código; turnos 2–4 = otro resultado de herramienta de 2–6K tokens sobre la
caché del slot y otra respuesta. Greedy, ignore_eos y n_predict fijo: el trabajo es el mismo en todas las pasadas.
Entre turnos, TOOL_S segundos simulan la ejecución de la herramienta.

  seqN: los agentes 0..N-1 uno tras otro (referencia c1).
  cN:   los agentes 0..N-1 a la vez, cada uno en su slot.

Mide por petición: envío, primer token, fin, prompt_n, cache_n, prompt_ms, predicted_n, predicted_ms, borrador
propuesto y aceptado, temperatura de la RAM. Por pasada: tiempo total de la tarea y tiempo de cada agente.
"""
import json, os, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_llama as B

SRC = os.path.join(HERE, "..", "llama.cpp")
REV = "a274a39"
CPT = 3.2            # caracteres por token del código C/C++ con el tokenizador de Qwen4 (bench_llama)
TOOL_S = float(os.environ.get("TOOL_S", "1.0"))
SLOT_CTX = 57344     # CTX = 4 × SLOT_CTX; el agente más largo llega a ~47K tokens

AGENTS = [
    dict(files=["ggml/src/ggml-vulkan/ggml-vulkan.cpp"], ctx=16384, incs=[4096, 2048, 6144], gen=[384, 256, 448, 320],
         task="add a Vulkan pipeline for a fused RMS norm + scale operation, with its shader dispatch and the graph hook"),
    dict(files=["tools/server/server-context.cpp", "common/arg.cpp"], ctx=24576, incs=[6144, 4096, 2048],
         gen=[256, 448, 320, 384], task="add a prompt cache hit counter to the server and expose it in /metrics"),
    dict(files=["ggml/src/ggml.c", "ggml/src/ggml-quants.c"], ctx=32768, incs=[2048, 6144, 4096], gen=[448, 320, 384, 256],
         task="add a new unary op ggml_softsign: the graph API, the forward function and its tests"),
    dict(files=["ggml/src/ggml-cpu/ops.cpp"], ctx=20480, incs=[4096, 4096, 4096], gen=[320, 384, 256, 448],
         task="add a CPU op that clamps a tensor and scales it, with f32 and f16 paths and multithreading"),
]


def lines_of(files):
    out = []
    for f in files:
        out += subprocess.run(["git", "-C", SRC, "show", f"{REV}:{f}"], capture_output=True, text=True, check=True).stdout.splitlines()
    return out


def take(lines, pos, tokens):
    n, out = 0, []
    while pos < len(lines) and n + len(lines[pos]) + 1 <= tokens * CPT:
        out.append(lines[pos]); n += len(lines[pos]) + 1; pos += 1
    return "\n".join(out), pos, len(out)


def trace(i, tag):
    """Lista de (prompt_nuevo, n_predict): el prompt completo de cada turno es el anterior + respuesta + este trozo."""
    a = AGENTS[i]
    ls = lines_of(a["files"])
    chunk, pos, nl = take(ls, 0, a["ctx"])
    sys_p = (f"<|im_start|>system\n[run {tag} agent {i}] You are a coding agent working inside the llama.cpp repository "
             f"(C/C++). You read files with tools and write code.<|im_end|>\n")
    t1 = (f"<|im_start|>user\nTool result (read_file {', '.join(a['files'])}, lines 1-{nl}):\n```\n{chunk}\n```\n"
          f"Task: {a['task']}. Write the complete code now. Answer only with code.<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    turns = [(sys_p + t1, a["gen"][0])]
    for k, inc in enumerate(a["incs"]):
        chunk, pos2, nl = take(ls, pos, inc)
        turns.append(((f"<|im_end|>\n<|im_start|>user\nTool result (read_file, next {nl} lines):\n```\n{chunk}\n```\n"
                       "Update your implementation using the code above. Answer only with code.<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n"), a["gen"][k + 1]))
        pos = pos2
    return turns


def stream(base, body):
    """POST /completion en stream. Devuelve (hora del 1.er token, hora de fin, texto, timings)."""
    req = urllib.request.Request(base + "/completion", data=json.dumps(dict(body, stream=True)).encode(),
                                 headers={"Content-Type": "application/json"})
    t_first, text, timings = None, [], {}
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            d = json.loads(line[5:])
            if d.get("content"):
                if t_first is None:
                    t_first = time.monotonic()
                text.append(d["content"])
                PROGRESS[0] += 1
            if d.get("stop"):
                timings = d.get("timings") or {}
                break
    return t_first, time.monotonic(), "".join(text), timings


PROGRESS = [0]


def agent(base, i, tag, t0, recs, err):
    try:
        prompt = ""
        for k, (new, n_pred) in enumerate(trace(i, tag)):
            if k:
                time.sleep(TOOL_S)
            prompt += new
            ts, rc = time.monotonic(), B.ram_c()
            tf, te, text, tm = stream(base, {"prompt": prompt, "n_predict": n_pred, "temperature": 0, "top_k": 1,
                                             "ignore_eos": True, "id_slot": i, "cache_prompt": True})
            prompt += text
            recs.append(dict(agent=i, turn=k + 1, send=ts - t0, first=(tf or te) - t0, end=te - t0, ram0=rc, ram1=B.ram_c(),
                             prompt_n=tm.get("prompt_n"), cache_n=tm.get("cache_n"), prompt_ms=tm.get("prompt_ms"),
                             predicted_n=tm.get("predicted_n"), predicted_ms=tm.get("predicted_ms"),
                             draft_n=tm.get("draft_n"), draft_acc=tm.get("draft_n_accepted")))
            r = recs[-1]
            print(f"{time.strftime('%T')}   a{i} t{k + 1}: +{r['prompt_n']} tok (cache {r['cache_n']}) "
                  f"pp {r['prompt_ms'] and r['prompt_n'] / r['prompt_ms'] * 1e3:.0f} tok/s, ttft {r['first'] - r['send']:.1f} s, "
                  f"dec {r['predicted_n'] / (r['end'] - r['first']) if r['end'] > r['first'] else 0:.1f} tok/s, "
                  f"acc {r['draft_acc']}/{r['draft_n']}", flush=True)
    except Exception as e:  # noqa: BLE001 - se guarda y se informa
        err.append(f"a{i}: {e!r}")


def run(base, mode, n, out):
    n = int(n)
    tag = f"{mode}{n}-{time.time_ns()}"
    for s in range(4):   # slots vacíos: cada pasada empieza en frío (el tag de la 1.ª línea evita la caché en RAM)
        try:
            urllib.request.urlopen(urllib.request.Request(f"{base}/slots/{s}?action=erase", data=b"{}", method="POST"), timeout=30)
        except Exception:
            pass
    recs, err, t0 = [], [], time.monotonic()
    ram_start = B.ram_c()
    stop_hb = threading.Event()

    def hb():
        while not stop_hb.wait(60):
            print(f"{time.strftime('%T')}   ... {time.monotonic() - t0:.0f} s, {PROGRESS[0]} trozos, RAM {B.ram_c():.0f} °C", flush=True)
    threading.Thread(target=hb, daemon=True).start()
    if mode == "seq":
        for i in range(n):
            agent(base, i, tag, t0, recs, err)
    else:
        th = [threading.Thread(target=agent, args=(base, i, tag, t0, recs, err)) for i in range(n)]
        [t.start() for t in th]
        [t.join() for t in th]
    stop_hb.set()
    total = time.monotonic() - t0
    per = {}
    for i in range(n):
        rs = [r for r in recs if r["agent"] == i]
        if rs:
            per[i] = dict(start=min(r["send"] for r in rs), end=max(r["end"] for r in rs),
                          prefill_s=sum((r["prompt_ms"] or 0) for r in rs) / 1e3,
                          decode_s=sum((r["predicted_ms"] or 0) for r in rs) / 1e3,
                          gen=sum((r["predicted_n"] or 0) for r in rs), pp=sum((r["prompt_n"] or 0) for r in rs))
    res = dict(mode=mode, n=n, tag=tag, total_s=total, ram_start=ram_start, ram_end=B.ram_c(), tool_s=TOOL_S,
               errors=err, agents=per, recs=sorted(recs, key=lambda r: (r["agent"], r["turn"])))
    json.dump(res, open(out, "w"), indent=1)
    gen = sum(p["gen"] for p in per.values())
    print(f"{time.strftime('%T')} RESULT {mode}{n}: total {total:.1f} s, {gen} tok generados ({gen / total:.1f} tok/s de tarea), "
          f"pp {sum(p['pp'] for p in per.values())} tok, errores {len(err)}, RAM {ram_start:.0f}→{B.ram_c():.0f} °C", flush=True)
    return res


SPEC_ARGS = {"--spec-type": 1, "--spec-draft-n-max": 1, "--shard": 1, "--spec-draft-p-min": 1}


def variant(cfg, v):
    """M = la config tal cual (MTP); N = la misma sin borrador (sin los argumentos --spec-* ni --shard)."""
    c = json.loads(json.dumps(cfg))
    c["env"] = dict(c.get("env", {}), CTX=str(4 * SLOT_CTX), PARALLEL="4")
    c["name"] = cfg["name"] + "-agentes-" + v
    if v == "N":
        args, out, i = c.get("args", []), [], 0
        while i < len(args):
            if args[i] in SPEC_ARGS:
                i += 1 + SPEC_ARGS[args[i]]
            else:
                out.append(args[i]); i += 1
        c["args"] = out
    return c


def queue(cfg_path, order, outdir):
    """ORDER: pasos "V:paso" con V = M (MTP) o N (sin MTP), p. ej. "M:seq4 M:c2 N:c2". Un servidor por tramo de igual V."""
    base_cfg = json.load(open(cfg_path))
    os.makedirs(outdir, exist_ok=True)
    steps = [s.split(":") if ":" in s else ("M", s) for s in order.split()]
    p, cur = None, None
    try:
        for k, (v, step) in enumerate(steps):
            if v != cur:
                if p is not None:
                    B.stop(p)
                cfg = variant(base_cfg, v)
                p = B.launch(cfg)
                srv = B.Srv(cfg.get("port", 8090))
                t0 = time.monotonic()
                while not srv.healthy():
                    if p.poll() is not None or time.monotonic() - t0 > 600:
                        raise RuntimeError("el servidor no arrancó")
                    time.sleep(1)
                cur = v
                print(f"{time.strftime('%T')} servidor {v} listo en {time.monotonic() - t0:.0f} s, "
                      f"mem {B.mem_bytes(p.pid) / 2**30:.1f} GiB, args {' '.join(cfg['args'])}", flush=True)
            mode, n = ("seq", step[3:]) if step.startswith("seq") else ("c", step[1:])
            res = {}
            B.cool_phase(res, step)
            print(f"{time.strftime('%T')} == {v}:{step} ({k + 1}/{len(steps)}), RAM {res['ram_' + step]}", flush=True)
            r = run(srv.base, mode, n, os.path.join(outdir, f"{k + 1:02d}-{v}-{step}.json"))
            if r["errors"]:
                print(f"{time.strftime('%T')} ERROR en {v}:{step}: {r['errors']}", flush=True)
            if p.poll() is not None:
                raise RuntimeError("el servidor murió")
    finally:
        if p is not None:
            B.stop(p)


if __name__ == "__main__":
    if sys.argv[1] == "queue":
        queue(*sys.argv[2:5])
    else:
        run(*sys.argv[2:6])
