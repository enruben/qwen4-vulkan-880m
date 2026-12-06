#!/usr/bin/env python3
"""A/B bench para llama-server (Qwen4-35B-A3B; copia del arnés de Inkling, ~/Documentos/inkling/optim). Solo stdlib. Usa los `timings` del servidor, no cuenta chunks.

  python3 bench_llama.py run configs/NAME.json [--reps 6] [--prefill 16384] [--long 60000]
  python3 bench_llama.py show

Config: {"name": "...", "env": {"CTX": "65536", ...}, "args": ["-ub", "1024"], "port": 8090}
Lanza ../serve.sh con ese env y args extra, mide y para el servidor de forma ordenada.

Métricas (ledger.jsonl):
  startup_s, ttft_short_ms, dec_short (mediana de --reps, 256 tok), pp_<L> y dec_<L> (prompt único frío),
  reuse_<L>: tokens re-procesados y ms en un 2.º turno de agente (historial + nuevo mensaje),
  mem_gib (drm-resident + RssAnon del servidor), flags (LOOP, REQ_FAIL, ENV_CHANGED, SHORT_OUT).
"""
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
        text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
        return {"t": d["timings"], "text": text, "content": msg.get("content") or "", "wall": time.monotonic() - t0}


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


def ram_c():
    """Temperatura máxima de los módulos DDR5 (spd5118), en °C."""
    try:
        return max(int(open(f"/sys/class/hwmon/hwmon{i}/temp1_input").read()) for i in (8, 9)) / 1000
    except Exception:
        return float("nan")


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


def run(path, reps=6, prefill=16384, long_ctx=None):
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
        for i in range(reps):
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

        for L in [prefill] + ([long_ctx] if long_ctx else []):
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
            long_ctx=int(opt("--long")) if opt("--long") else None)
    else:
        sys.exit(__doc__)
