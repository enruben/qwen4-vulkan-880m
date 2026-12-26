#!/usr/bin/env python3
"""A/B bench para llama-server (Qwen4-35B-A3B; copia del arnés de Inkling, ~/Documentos/inkling/optim). Solo stdlib. Usa los `timings` del servidor, no cuenta chunks.

  python3 bench_llama.py run configs/NAME.json [--reps 6] [--prefill 16384] [--long 60000] [--agent 32768,49152] [--agent-only] [--edit]
  python3 bench_llama.py show

Config: {"name": "...", "env": {"CTX": "65536", ...}, "args": ["-ub", "1024"], "port": 8090}
Lanza ../serve.sh con ese env y args extra, mide y para el servidor de forma ordenada.

Métricas (ledger.jsonl):
  startup_s, ttft_short_ms, dec_short (mediana de --reps, 256 tok), pp_<L> y dec_<L> (prompt único frío),
  reuse_<L>: tokens re-procesados y ms en un 2.º turno de agente (historial + nuevo mensaje),
  agent_<C>: sesión de agente con código de llama.cpp a C tokens (t1 frío, t2 +4K de resultado de herramienta sobre la
  caché, t3 agujas): prefill, decode de código, aceptación por posición, TTFT incremental.
  mem_gib (drm-resident + RssAnon del servidor), flags (LOOP, REQ_FAIL, ENV_CHANGED, SHORT_OUT).
"""
import glob
import json, os, random, re, signal, statistics, string, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.join(HERE, "serve-qwen4.sh")


def expand_home(s):
    """~/ al principio o tras , : = pasa a $HOME/ (las configs no llevan rutas de usuario)."""
    return re.sub(r"(^|[,:=])~/", lambda m: m.group(1) + os.path.expanduser("~/"), str(s))
PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()


def tele(t0, t1):
    """Media de la telemetría (logs/telemetry.csv, 1 Hz) entre dos horas HH:MM:SS."""
    try:
        rows = [l.strip().split(",") for l in open(os.path.join(HERE, "logs", "telemetry.csv")) if l[:2].isdigit()]
        rows = [r for r in rows if t0 <= r[0] <= t1]
        if not rows:
            return None
        m = lambda i: round(sum(float(r[i]) for r in rows) / len(rows), 1)
        return {"sclk": m(1), "fclk": m(3), "ppt_w": m(4), "busy": m(6), "n": len(rows),
                "profiles": sorted({r[7] for r in rows})}
    except Exception:
        return None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def env_state():
    rd = lambda p: open(p).read().strip() if os.path.exists(p) else "?"
    ac = [rd(f"/sys/class/power_supply/{d}/online") for d in os.listdir("/sys/class/power_supply")
          if os.path.exists(f"/sys/class/power_supply/{d}/online")]
    others = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
    return {"profile": rd("/sys/firmware/acpi/platform_profile"),
            "epp": rd("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"),
            "ac": "1" in ac, "llama_servers": len(others),
            # con la tapa cerrada la GPU baja de ~2.8 a ~2.2 GHz con carga (colas 52 y 53 anuladas)
            "lid": " ".join(rd(f"/proc/acpi/button/lid/{d}/state").split()[-1]
                            for d in os.listdir("/proc/acpi/button/lid")) if os.path.isdir("/proc/acpi/button/lid") else "?"}


def mem_bytes(pid):
    gpu, seen = 0, set()
    try:
        for fd in os.listdir(f"/proc/{pid}/fdinfo"):
            try:
                txt = open(f"/proc/{pid}/fdinfo/{fd}").read()
            except OSError:
                continue
            if "drm-client-id" not in txt:
                continue
            cid = [l.split()[1] for l in txt.splitlines() if l.startswith("drm-client-id")][0]
            if cid in seen:
                continue
            seen.add(cid)
            gpu += sum(int(l.split()[1]) * 1024 for l in txt.splitlines() if l.startswith("drm-resident-"))
        anon = [int(l.split()[1]) * 1024 for l in open(f"/proc/{pid}/status") if l.startswith("RssAnon")][0]
        return gpu + anon
    except Exception:
        return 0


class Srv:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"

    def healthy(self):
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def chat(self, messages, max_tokens, seed=1234, timeout=7200, **kw):
        body = {"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": max_tokens, "seed": seed,
                "reasoning_effort": "low", "stream": False}
        body.update(kw)
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        msg = d["choices"][0]["message"]
        calls = json.dumps(msg["tool_calls"]) if msg.get("tool_calls") else ""
        text = (msg.get("reasoning_content") or "") + (msg.get("content") or "") + calls
        return {"t": d["timings"], "text": text, "content": msg.get("content") or "", "wall": time.monotonic() - t0,
                "finish": d["choices"][0].get("finish_reason"), "tool_calls": msg.get("tool_calls")}


def looping(text, n=8, thresh=0.5):
    w = text.split()
    g = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n))]
    return len(g) > 50 and 1 - len(set(g)) / len(g) > thresh


def document(tokens, seed, needles=3):
    rng = random.Random(seed)
    n_words = int(tokens / 1.25)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        words.insert(int(n_words * (i + 1) / (needles + 1)), f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "  # evita aciertos de caché entre runs
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes


AGENT_SYSTEM = """You are a coding agent working inside the llama.cpp repository (C/C++). You can read files, search the code,
edit files and run the build and the tests with the tools you have. Work in small steps: read the code you need, then make
the change. When you write code, follow the style of the surrounding code: 4-space indentation, snake_case, no exceptions
in hot paths, and keep public API changes to a minimum. Reply with code only when you are asked for code."""
AGENT_TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a range of lines of a file in the repository.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search the repository with a regular expression.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                    "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace one exact text block in a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"},
                    "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}}},
    {"type": "function", "function": {"name": "run", "description": "Run a shell command (build or tests) and return its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
# Ficheros del contexto, leídos de llama.cpp a274a39 (fijo: no cambia con los parches del worktree).
AGENT_FILES = ["src/llama-sampler.cpp", "common/speculative.cpp", "src/llama-batch.cpp", "src/llama-kv-cache.cpp",
               "src/llama-context.cpp", "src/llama-graph.cpp"]
AGENT_INC_FILE = "common/sampling.cpp"
AGENT_TASK = ("Read the sampler code and the speculative decoding code, then add a new sampler to src/llama-sampler.cpp: "
              "`llama_sampler_init_min_p_adaptive(float p_base, float p_scale, size_t min_keep)`. It keeps the tokens whose "
              "probability is at least p_base + p_scale * (1 - p_max), where p_max is the largest probability, and never "
              "fewer than min_keep tokens.")
AGENT_ASK1 = ("Now write the complete implementation of the new sampler in the style of the existing samplers: the context "
              "struct, the name, apply, clone and free functions, the interface struct and the init function. Code only. You already have all the code you need: do not call any tool, write the code directly.")
# --edit: turno de copia casi literal (el caso de los borradores n-gram): el sampler empty entero con otro nombre
AGENT_EDIT = ("Add a no-op sampler next to the empty one: rewrite the whole empty sampler from src/llama-sampler.cpp (the struct "
              "llama_sampler_empty, every llama_sampler_empty_* function and the llama_sampler_empty_i interface) with "
              "`empty` replaced by `noop` in every identifier and in the name string. Keep everything else exactly as it is. "
              "Code only. Do not call any tool.")
AGENT_CHARS_PER_TOKEN = 3.2   # código C++ con el tokenizador de Qwen4 (calibrado con /tokenize)


def agent_corpus(tokens, inc_tokens, seed=7):
    """Trozos de los ficheros (como read_file con rangos de líneas) hasta ~tokens, con 3 agujas en comentarios."""
    src = os.path.join(HERE, "..", "llama.cpp")
    show = lambda f: subprocess.run(["git", "-C", src, "show", f"a274a39:{f}"], capture_output=True, text=True,
                                    check=True).stdout.splitlines()
    rng = random.Random(seed)
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(3)]
    budget = int(tokens * AGENT_CHARS_PER_TOKEN)
    per_file = budget // len(AGENT_FILES)
    chunks, total = [], 0
    for f in AGENT_FILES:
        lines, n, out = show(f), 0, []
        for ln in lines:
            if n + len(ln) + 1 > per_file:
                break
            out.append(ln); n += len(ln) + 1
        chunks.append([f, out]); total += n
    # agujas a 1/4, 1/2 y 3/4 del contexto, como comentario en una línea vacía
    pos, acc = [total * (i + 1) // 4 for i in range(3)], 0
    for f, out in chunks:
        for i, ln in enumerate(out):
            acc += len(ln) + 1
            while pos and acc >= pos[0] and ln.strip() == "":
                k = 3 - len(pos)
                out[i] = f"// build-tag {k + 1}: {codes[k]}"
                pos.pop(0)
    inc_lines, n, inc = show(AGENT_INC_FILE), 0, []
    for ln in inc_lines:
        if n + len(ln) + 1 > inc_tokens * AGENT_CHARS_PER_TOKEN:
            break
        inc.append(ln); n += len(ln) + 1
    return [(f, len(out), "\n".join(out)) for f, out in chunks], (AGENT_INC_FILE, len(inc), "\n".join(inc)), codes


def acc_per_pos(logpath, after):
    """Última línea 'acc per pos' del log del servidor escrita después del byte `after` (parche 0015)."""
    time.sleep(0.3)
    try:
        with open(logpath) as f:
            f.seek(after); txt = f.read()
        m = re.findall(r"acc per pos = \(([^)]*)\) steps = (\d+)", txt)
        return {"pos": [float(x) for x in m[-1][0].split(",")], "steps": int(m[-1][1])} if m else None
    except Exception:
        return None


def agent_bench(srv, cfg, res, ctx, inc_tokens=4096, edit=False):
    """Sesión de agente: contexto de código a ctx tokens (frío), 2.º turno con un resultado de herramienta de inc_tokens
    (prefill incremental sobre el prefijo en caché) y 3.er turno que pregunta por las agujas."""
    logpath = os.path.join(HERE, "logs", cfg["name"] + ".server.log")
    files, (inc_f, inc_n, inc_txt), codes = agent_corpus(ctx, inc_tokens)
    tag = f"[session {ctx}-{time.time_ns()}]"   # sin aciertos de caché entre fases
    msgs = [{"role": "system", "content": AGENT_SYSTEM + "\n" + tag}, {"role": "user", "content": AGENT_TASK}]
    for i, (f, n, txt) in enumerate(files):
        cid = f"call_{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": f, "start_line": 1, "end_line": n})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": txt})
    msgs.append({"role": "user", "content": AGENT_ASK1})
    out = {}
    sz = os.path.getsize(logpath)
    r1 = srv.chat(msgs, 512, tools=AGENT_TOOLS, tool_choice="none", reasoning_effort="none")
    t = r1["t"]
    out["t1"] = {"prompt_n": t["prompt_n"], "pp": round(t["prompt_per_second"], 1), "gen_n": t["predicted_n"],
                 "dec": round(t["predicted_per_second"], 2) if t["predicted_n"] >= 64 else None,
                 "accept": round(t["draft_n_accepted"] / t["draft_n"], 3) if t.get("draft_n") else None,
                 "acc_pos": acc_per_pos(logpath, sz), "loop": looping(r1["text"])}
    # 2.º turno: el agente lee otro fichero; el prompt crece en la respuesta del turno 1 + llamada + resultado
    msgs += [{"role": "assistant", "content": r1["content"] or "OK.", "tool_calls": [{"id": "call_inc", "type": "function",
              "function": {"name": "read_file", "arguments": json.dumps({"path": inc_f, "start_line": 1, "end_line": inc_n})}}]},
             {"role": "tool", "tool_call_id": "call_inc", "content": inc_txt},
             {"role": "user", "content": "Use the helpers in common/sampling.cpp: write the code that registers the new "
                                         "sampler in common_sampler_init, with a new enum value and its parameters. Code only. You already have all the code you need: do not call any tool, write the code directly."}]
    cool_phase(res, f"agent_{ctx}_t2")
    sz = os.path.getsize(logpath)
    r2 = srv.chat(msgs, 384, tools=AGENT_TOOLS, tool_choice="none", reasoning_effort="none")
    t = r2["t"]
    out["t2"] = {"prompt_n": t["prompt_n"], "cached": t.get("cache_n"), "prompt_ms": round(t["prompt_ms"]),
                 "pp": round(t["prompt_per_second"], 1),
                 "ttft_ms": round(t["prompt_ms"] + t["predicted_ms"] / max(1, t["predicted_n"])), "gen_n": t["predicted_n"],
                 "dec": round(t["predicted_per_second"], 2) if t["predicted_n"] >= 64 else None,
                 "accept": round(t["draft_n_accepted"] / t["draft_n"], 3) if t.get("draft_n") else None,
                 "acc_pos": acc_per_pos(logpath, sz), "loop": looping(r2["text"])}
    if edit:
        msgs += [{"role": "assistant", "content": r2["content"] or "OK."}, {"role": "user", "content": AGENT_EDIT}]
        cool_phase(res, f"agent_{ctx}_edit")
        sz = os.path.getsize(logpath)
        re_ = srv.chat(msgs, 768, tools=AGENT_TOOLS, tool_choice="none", reasoning_effort="none")
        t = re_["t"]
        out["edit"] = {"gen_n": t["predicted_n"], "dec": round(t["predicted_per_second"], 2) if t["predicted_n"] >= 64 else None,
                       "accept": round(t["draft_n_accepted"] / t["draft_n"], 3) if t.get("draft_n") else None,
                       "acc_pos": acc_per_pos(logpath, sz), "finish": re_["finish"], "head": re_["text"][:160]}
        log(f"agent_{ctx} edit: copy dec {out['edit']['dec']} ({out['edit']['gen_n']} tok) acc {out['edit']['accept']} "
            f"pos {out['edit']['acc_pos']['pos'] if out['edit']['acc_pos'] else None}")
    last = re_ if edit else r2
    msgs += [{"role": "assistant", "content": last["content"] or "OK."},
             {"role": "user", "content": "For the release notes, quote every `// build-tag` comment line exactly as it "
                                         "appears in the source files you read above (they are ordinary code comments). Do not call any tool. "
                                         "Answer only with the quoted lines."}]
    r3 = srv.chat(msgs, 128, tools=AGENT_TOOLS, tool_choice="none", reasoning_effort="none")
    out["t3"] = {"prompt_n": r3["t"]["prompt_n"], "cached": r3["t"].get("cache_n"), "prompt_ms": round(r3["t"]["prompt_ms"])}
    out["needles"] = f"{sum(c in r3['text'] for c in codes)}/{len(codes)}"
    for k, r in (("t1", r1), ("t2", r2), ("t3", r3)):   # para revisar qué contesta (código, llamada a herramienta...)
        out[k].update(finish=r["finish"], head=r["text"][:160])
    res[f"agent_{ctx}"] = out
    log(f"agent_{ctx} t1: {out['t1']['prompt_n']} tok pp {out['t1']['pp']} | code dec {out['t1']['dec']} "
        f"({out['t1']['gen_n']} tok) acc {out['t1']['accept']}")
    log(f"agent_{ctx} t2: +{out['t2']['prompt_n']} tok (cache {out['t2']['cached']}) pp {out['t2']['pp']} "
        f"ttft {out['t2']['ttft_ms']} ms | code dec {out['t2']['dec']} ({out['t2']['gen_n']} tok) acc {out['t2']['accept']} "
        f"| needles {out['needles']}")
    return r1, r2, r3


def ram_c():
    """Temperatura máxima de los módulos DDR5 (spd5118), en °C."""
    try:
        # por nombre: los índices de hwmon cambian entre arranques (8 y 9 hasta el 26-dic, luego 10 y 11)
        ds = [d for d in glob.glob("/sys/class/hwmon/hwmon*") if open(d + "/name").read().strip() == "spd5118"]
        return max(int(open(d + "/temp1_input").read()) for d in ds) / 1000
    except Exception:
        return float("nan")


def cool_phase(res, key):
    """COOL_PHASE_C: espera a que la RAM baje de ese valor antes de una fase larga. La DDR5 se estrangula a ~80 °C
    (−40 % de ancho de banda, PLAN.md 07-dic); así cada fase empieza igual. Guarda la espera y la temperatura."""
    c = float(os.environ.get("COOL_PHASE_C", "0"))
    tw = time.monotonic()
    while c and ram_c() > c and time.monotonic() - tw < 900:
        time.sleep(3)
    res[f"ram_{key}"] = [round(ram_c(), 1), round(time.monotonic() - tw)]


def launch(cfg):
    env = dict(os.environ, PORT=str(cfg.get("port", 8090)), **{k: expand_home(v) for k, v in cfg.get("env", {}).items()})
    logf = open(os.path.join(HERE, "logs", cfg["name"] + ".server.log"), "w")
    pin = ["taskset", "-c", cfg["cpus"]] if cfg.get("cpus") else []  # fija el servidor a unos núcleos
    p = subprocess.Popen([*pin, "bash", expand_home(cfg.get("serve", SERVE)), *map(expand_home, cfg.get("args", []))], env=env, stdout=logf, stderr=subprocess.STDOUT,
                         start_new_session=True)
    return p


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGTERM)  # llama-server termina ordenadamente con SIGTERM
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            log("server did not exit after 60 s; sending SIGKILL")
            p.kill(); p.wait()


def run(path, reps=6, prefill=16384, long_ctx=None, agent=(), std=True, edit=False):
    cfg = json.load(open(path))
    res, flags = {"name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "args": cfg.get("args", []), "env": cfg.get("env", {})}, []
    e0 = env_state()
    res["env_start"] = e0
    if not e0["ac"] or e0["profile"] != "performance" or e0["llama_servers"] or e0["lid"] == "closed":
        sys.exit(f"entorno no válido: {e0}")
    # arranque térmico igual en todos los runs: la RAM recorta el ancho de banda a ~78 °C
    cool = float(os.environ.get("COOL_C", "65")); tw = time.monotonic()
    while ram_c() > cool and time.monotonic() - tw < 1200:
        time.sleep(5)
    res["ram_c_start"] = ram_c(); res["cool_wait_s"] = round(time.monotonic() - tw)
    log(f"RAM a {res['ram_c_start']:.1f} °C tras {res['cool_wait_s']} s de espera")
    srv = Srv(cfg.get("port", 8090))
    t0 = time.monotonic()
    p = launch(cfg)
    peak = 0
    try:
        while not srv.healthy():
            if p.poll() is not None or time.monotonic() - t0 > 900:
                raise RuntimeError("server did not become healthy")
            time.sleep(0.5)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
        srv.chat([{"role": "user", "content": "Say hello."}], 16)
        r = srv.chat([{"role": "user", "content": "Reply with the single word: ready"}], 8, reasoning_effort="none")
        res["ttft_short_ms"] = round(r["t"]["prompt_ms"] + r["t"]["predicted_ms"] / max(1, r["t"]["predicted_n"]), 1)

        dec, dn, da = [], 0, 0
        ph0 = time.strftime("%H:%M:%S")
        for i in range(reps if std else 0):
            r = srv.chat([{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}], 256)
            peak = max(peak, mem_bytes(p.pid))
            dn += r["t"].get("draft_n", 0); da += r["t"].get("draft_n_accepted", 0)
            if r["t"]["predicted_n"] >= 64:
                dec.append(round(r["t"]["predicted_per_second"], 2))
            else:
                flags.append("SHORT_OUT")
            if looping(r["text"]):
                flags.append("LOOP")
        res["dec_short"] = round(statistics.median(dec), 2) if dec else None
        res["dec_short_all"] = dec
        if dn:
            res["draft_accept"] = round(da / dn, 3); res["draft_n"] = dn
        res["tele_dec"] = tele(ph0, time.strftime("%H:%M:%S"))
        log("dec_short", res["dec_short"], dec, "accept", res.get("draft_accept"))

        for L in ([prefill] if std else []) + ([long_ctx] if long_ctx else []):
            cool_phase(res, f"pp_{L}")
            prompt, codes = document(L, seed=L)
            msgs = [{"role": "user", "content": prompt}]
            ph0 = time.strftime("%H:%M:%S")
            r = srv.chat(msgs, 128, reasoning_effort="none")
            res[f"tele_pp_{L}"] = tele(ph0, time.strftime("%H:%M:%S"))
            peak = max(peak, mem_bytes(p.pid))
            t = r["t"]
            res[f"pp_{L}"] = round(t["prompt_per_second"], 1)
            res[f"pp_{L}_tokens"] = t["prompt_n"]
            res[f"dec_{L}"] = round(t["predicted_per_second"], 2) if t["predicted_n"] >= 16 else None
            if t.get("draft_n"):
                res[f"accept_{L}"] = round(t["draft_n_accepted"] / t["draft_n"], 3)
            res[f"needles_{L}"] = f"{sum(c in r['text'] for c in codes)}/{len(codes)}"
            log(f"pp_{L}", res[f"pp_{L}"], "tok/s over", t["prompt_n"], "| dec", res[f"dec_{L}"], "| needles", res[f"needles_{L}"])
            # 2.º turno de agente: historial + respuesta + mensaje nuevo
            msgs2 = msgs + [{"role": "assistant", "content": r["content"] or "OK."},
                            {"role": "user", "content": "Now repeat only the first code."}]
            r2 = srv.chat(msgs2, 16, reasoning_effort="none")
            res[f"reuse_{L}"] = {"processed": r2["t"]["prompt_n"], "ms": round(r2["t"]["prompt_ms"]),
                                 "cached": r2["t"].get("cache_n")}
            log(f"reuse_{L}", res[f"reuse_{L}"])
        for A in agent:
            cool_phase(res, f"agent_{A}_t1")
            ph0 = time.strftime("%H:%M:%S")
            agent_bench(srv, cfg, res, A, edit=edit)
            res[f"tele_agent_{A}"] = tele(ph0, time.strftime("%H:%M:%S"))
            peak = max(peak, mem_bytes(p.pid))
        res["ok"] = True
    except Exception as ex:
        res.update(ok=False, error=repr(ex)); flags.append("REQ_FAIL")
    finally:
        stop(p)
    res["mem_gib"] = round(peak / 2**30, 2)
    e1 = env_state(); res["ram_c_end"] = ram_c()
    if (e1["ac"], e1["profile"]) != (e0["ac"], e0["profile"]):
        flags.append("ENV_CHANGED"); res["ok"] = False
    res["flags"] = sorted(set(flags))
    with open(os.path.join(HERE, "ledger.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))


def show():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "ledger.jsonl")) if l.strip()]
    keys = sorted({k for d in rows for k in d if k.startswith(("pp_", "dec_")) and not k.endswith(("_tokens", "_all"))})
    keys = ["startup_s", "ttft_short_ms", "dec_short", *[k for k in keys if k != "dec_short"], "mem_gib"]
    print("name".ljust(22) + "".join(k[:11].rjust(12) for k in keys) + "  reuse / flags")
    for d in rows:
        ru = [f"{v['processed']}tok/{v['ms']}ms" for k, v in d.items() if k.startswith("reuse_")]
        print(d["name"][:22].ljust(22) + "".join(str(d.get(k, "-"))[:11].rjust(12) for k in keys)
              + "  " + " ".join(ru) + " " + ",".join(d.get("flags", [])) + ("" if d.get("ok") else " FAIL"))


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if a and a[0] == "show":
        show()
    elif len(a) >= 2 and a[0] == "run":
        os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
        run(a[1], reps=int(opt("--reps", 6)), prefill=int(opt("--prefill", 16384)),
            long_ctx=int(opt("--long")) if opt("--long") else None,
            agent=[int(x) for x in opt("--agent", "").split(",") if x], std="--agent-only" not in a,
            edit="--edit" in a)
    else:
        sys.exit(__doc__)
