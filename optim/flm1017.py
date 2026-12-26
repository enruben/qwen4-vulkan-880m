#!/usr/bin/env python3
"""FLM 1.0.16 frente a 1.0.17 con los pesos propios de FLM: prefill en la NPU solo y con llama-server en la iGPU.

  flm1017.py alone OUTDIR "16 17 17 16"      # FLM solo
  flm1017.py prof  OUTDIR "16 17 17na"       # con Q4M_HOST_PROF/Q4M_ATTN_PROF; 17na = 1.0.17 con Q4M_NPU_ATTN=0
  flm1017.py both  OUTDIR "16 17 17 16"      # llama-server (q4-best-c32-z5, -np 2) primero, FLM después

Criterios (fijados el 25-dic antes de medir): se reabre la NPU si, con los dos motores trabajando,
  C1: el prefill de 1.0.17 es >= 1,25x el de 1.0.16 (total de q2k+q8k+q16k+q30k: suma de tokens / suma de segundos;
      se da también por prompt), o
  C2: la frenada del decode de la iGPU (1 - ritmo ocupado / ritmo libre, mismos tokens del mismo texto) con 1.0.17 es
      <= 0,5x la de 1.0.16.

q4m_run sin cambios en las dos versiones (--logits --decode 1: imprime el tiempo del prefill de n-1 tokens y las
probabilidades del último). El fichero de prompts es un FIFO: q4m_run lo abre con el modelo ya cargado, así que "listo" =
el FIFO tiene lector, y los prefills empiezan al escribirlo.
"""
import json, os, re, stat, subprocess, sys, threading, time, urllib.request, http.client

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_llama as B

ROOT = os.path.dirname(HERE)
BIN = {"16": ROOT + "/fastflowlm/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin",
       "17": ROOT + "/fastflowlm-1.0.17/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu-stock/bin"}
# los xclbin de 1.0.16 son los de la imagen (idénticos a los del tag v1.0.16)
XCL = {"16": ROOT + "/fastflowlm/src/xclbins/Qwen4-35B-A3B-NPU2", "17": ROOT + "/fastflowlm-1.0.17/src/xclbins/Qwen4-35B-A3B-NPU2"}
MODEL = os.path.expanduser("~/flm-models/models/Qwen4-35B-A3B-NPU2")
CTR = "flm1017"
PORT = 8090
PROMPT_A = ("<|im_start|>user\nEscribe un tutorial largo y detallado, con ejemplos de código en C++, sobre cómo funciona "
            "una caché KV en un servidor de inferencia de LLM.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
HZ = os.sysconf("SC_CLK_TCK")


def say(*a):
    print(time.strftime("%T"), *a, flush=True)


def avail():
    return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2**20


MEM = {"min": 1e9}


def memloop():
    while True:
        MEM["min"] = min(MEM["min"], avail())
        time.sleep(0.25)


def prompts():
    g = lambda p: json.load(open(os.path.join(HERE, "handoff", p)))
    q = {k: v["ids"] for k, v in g("q_ids.json").items()}
    q["q30k"] = q["q16k"] + q["q8k"] + next(iter(g("ids.json").values()))["ids"]
    return q


class Flm:
    def __init__(self, ver, keys, outdir, tag, env=()):
        self.ver, self.keys, self.ev = ver, keys, []
        v = ver[:2]
        self.fifo = os.path.join(outdir, "ids.fifo")
        if os.path.exists(self.fifo):
            os.remove(self.fifo)
        os.mkfifo(self.fifo)
        self.log = open(os.path.join(outdir, tag + ".log"), "w")
        e = [x for kv in env for x in ("-e", kv)]
        self.t0 = time.monotonic()
        self.p = subprocess.Popen(
            ["podman", "run", "--rm", "--name", CTR, "--init", "--network", "none", "--device", "/dev/accel/accel0", "--ulimit", "memlock=-1:-1",
             "--group-add", "keep-groups", "--security-opt", "label=disable", *e, "-v", MODEL + ":/model:ro", "-v", outdir + ":/h",
             "-v", BIN[v] + ":/b:ro", "-v", XCL[v] + ":/x:ro", "localhost/flm-dev:1.0.16", "taskset", "-c", os.environ.get("FLM_CPUS", "0-19"),
             "/b/q4m_run", "--logits", "--decode", "1", "--chunk", "2048", "--max-len", "32768", "--npu", "/x/decode.xclbin",
             "--prefill", "/x/prefill_overlay.xclbin", "/model", "/h/ids.fifo", f"/h/{tag}.logits.txt", *keys],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.ev.append((time.monotonic(), line.rstrip()))
            self.log.write(f"{time.monotonic() - self.t0:9.3f} {line}")
            self.log.flush()

    def ready(self, timeout=600):
        while time.monotonic() - self.t0 < timeout:
            if self.p.poll() is not None:
                time.sleep(0.5)
                raise RuntimeError("q4m_run terminó al cargar: " + " | ".join(l for _, l in self.ev[-6:]))
            try:
                self.fd = os.open(self.fifo, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("q4m_run no abre el FIFO en 10 min")
        os.set_blocking(self.fd, True)
        self.load_s = time.monotonic() - self.t0
        out = subprocess.run(["pgrep", "-x", "q4m_run"], capture_output=True, text=True).stdout.split()
        assert len(out) == 1, out
        self.pid = int(out[0])
        self.cpu, self.stop = [], False
        threading.Thread(target=self._cpu, daemon=True).start()

    def _cpu(self):
        while not self.stop:
            try:
                f = open(f"/proc/{self.pid}/stat").read().rsplit(")", 1)[1].split()
            except OSError:
                return
            self.cpu.append((time.monotonic(), (int(f[11]) + int(f[12])) / HZ, int(f[9])))
            time.sleep(0.05)

    def go(self, q):
        data = json.dumps({k: {"ids": q[k]} for k in set(self.keys)}).encode()
        while data:
            data = data[os.write(self.fd, data):]
        os.close(self.fd)

    def wait_ev(self, rx, n0, timeout=900):
        """Primer evento que casa con rx desde el índice n0."""
        t0, i = time.monotonic(), n0
        while time.monotonic() - t0 < timeout:
            while i < len(self.ev):
                m = re.search(rx, self.ev[i][1])
                if m:
                    return i, self.ev[i][0], m
                i += 1
            if self.p.poll() is not None and i >= len(self.ev):
                raise RuntimeError("q4m_run terminó: " + " | ".join(l for _, l in self.ev[-6:]))
            time.sleep(0.005)
        raise RuntimeError(f"sin '{rx}' en {timeout} s")

    def usage(self, a, b):
        s = [c for c in self.cpu if a <= c[0] <= b]
        return ((s[-1][1] - s[0][1]) / (s[-1][0] - s[0][0]), s[-1][2] - s[0][2]) if len(s) > 2 else (0, 0)

    def close(self):
        self.stop = True
        if self.p.poll() is None:
            subprocess.run(["podman", "stop", "-t", "5", CTR], capture_output=True)
        self.p.wait(timeout=60)
        if os.path.exists(self.fifo):
            os.remove(self.fifo)
        self.log.close()


class Gen(threading.Thread):
    """Decode greedy de A en el slot 0: hora y texto de cada trozo, hasta cancel() o n_predict."""

    def __init__(self, n):
        super().__init__(daemon=True)
        self.n, self.ts, self.txt, self.tm, self.cancelled, self.err = n, [], [], None, False, None
        self.start()

    def run(self):
        try:
            self.c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
            self.c.request("POST", "/completion", json.dumps({"prompt": PROMPT_A, "n_predict": self.n, "temperature": 0, "top_k": 1,
                           "id_slot": 0, "cache_prompt": True, "stream": True}), {"Content-Type": "application/json"})
            r = self.c.getresponse()
            for line in r:
                if self.cancelled:
                    break
                if not line.startswith(b"data:"):
                    continue
                d = json.loads(line[5:])
                if d.get("content"):
                    self.ts.append(time.monotonic()); self.txt.append(d["content"])
                if d.get("stop"):
                    self.tm = d.get("timings"); break
        except Exception as e:
            if not self.cancelled:
                self.err = repr(e)
        finally:
            self.c.close()

    def cancel(self):
        self.cancelled = True
        self.join(timeout=30)


def llama_prefill(ids):
    body = json.dumps({"prompt": ids, "n_predict": 1, "temperature": 0, "top_k": 1, "id_slot": 1, "cache_prompt": False}).encode()
    t0 = time.monotonic()
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body,
                                                       headers={"Content-Type": "application/json"}), timeout=600) as r:
        t = json.loads(r.read())["timings"]
    return dict(t0=t0, t1=time.monotonic(), n=t["prompt_n"], tps=t["prompt_per_second"])


def window(f, key, n0):
    i, t1, m = f.wait_ev(rf"^{key} prefill of (\d+) tokens: ([\d.]+) ms", n0)
    n, s = int(m[1]), float(m[2]) / 1000
    c, mf = f.usage(t1 - s, t1)
    return i, dict(key=key, n=n, s=s, tps=n / s, cores=c, majflt=mf, t0=t1 - s, t1=t1)


def show(tag, w, extra=""):
    say(f"{tag} {w['key']}: {w['n']} tok en {w['s']:.2f} s = {w['tps']:.1f} tok/s; {w['cores']:.1f} núcleos; {w['majflt']} fallos mayores; {extra}")


def one(ver, k, mode, outdir, q, srv):
    res = dict(ver=ver, mode=mode, sample=k, time=time.strftime("%T"), win=[])
    B.cool_phase(res, "start")
    MEM["min"] = avail()
    res["avail_before"] = avail()
    tag = f"{mode}-{k}-{ver}"
    keys = {"alone": ["q2k", "q2k", "q2k", "q8k", "q16k", "q30k"], "prof": ["q2k", "q8k", "q16k"],
            "both": ["q2k", "q2k", "q2k", "q8k", "q16k", "q30k", "q16k"]}[mode]
    env = ["Q4M_HOST_PROF=1", "Q4M_ATTN_PROF=1"] if mode == "prof" else []
    if ver.endswith("na"):
        env.append("Q4M_NPU_ATTN=0")
    say(f"== {tag}: RAM {res['ram_start']}, {avail():.1f} GiB disponibles")
    f = Flm(ver, keys, outdir, tag, env)
    try:
        f.ready()
        res["load_s"] = f.load_s
        say(f"   cargado en {f.load_s:.0f} s, {avail():.1f} GiB disponibles")
        if mode == "both":   # NPU parada, FLM residente
            g = Gen(2200); g.join()
            assert not g.err, g.err
            res["idle"] = dict(ts=[t - g.ts[0] for t in g.ts], txt=g.txt, tm=g.tm)
            res["idle_prefill"] = llama_prefill(q["q8k"])
            say(f"   iGPU con la NPU parada: decode {len(g.ts)} trozos a {(len(g.ts) - 1) / (g.ts[-1] - g.ts[0]):.1f}/s, prefill {res['idle_prefill']['tps']:.1f} tok/s")
            res["ram_go"] = B.ram_c()
        f.go(q)
        n0 = 0
        for j, key in enumerate(keys):
            last = mode == "both" and j == len(keys) - 1
            g = Gen(4000) if mode == "both" and j > 0 and not last else None
            pf, th = [], None
            if last:
                done = threading.Event()

                def loop():
                    while not done.is_set():
                        pf.append(llama_prefill(q["q8k"]))
                th = threading.Thread(target=loop, daemon=True); th.start()
            i, w = window(f, key, n0)
            if g:
                g.cancel()
                assert not g.err, g.err
                ts = [t for t in g.ts if t < w["t1"]]
                w["dec"] = dict(n=len(ts), ts=[t - g.ts[0] for t in ts], txt=g.txt[:len(ts)], rate=(len(ts) - 1) / (ts[-1] - ts[0]), start=g.ts[0] - w["t0"])
            if th:
                done.set(); th.join()
                w["prefill"] = [dict(p, inside=p["t1"] <= w["t1"]) for p in pf]
            w["warm"], w["with_igpu_prefill"] = j == 0, last
            res["win"].append(w)
            show("  ", w, (f"decode iGPU {w['dec']['rate']:.1f}/s ({w['dec']['n']})" if g else "") +
                 (" prefill iGPU " + ", ".join(f"{p['tps']:.0f}{'' if p['inside'] else '*'}" for p in w["prefill"]) if th else ""))
            n0, _, _ = f.wait_ev(rf"^{key} \d+ tokens [\d.]+ s", i)
            n0 += 1
            if srv is not None and srv.poll() is not None:
                raise RuntimeError("llama-server murió (¿mem-guard?)")
        f.p.wait(timeout=120)
    finally:
        f.close()
        res["avail_min"], res["ram_end"] = MEM["min"], B.ram_c()
        json.dump(res, open(os.path.join(outdir, tag + ".json"), "w"))
        say(f"   mínimo {res['avail_min']:.1f} GiB disponibles; RAM {res['ram_end']:.0f} °C al final")
    return res


def main(mode, outdir, order):
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)
    q = prompts()
    say({k: len(v) for k, v in q.items()})
    threading.Thread(target=memloop, daemon=True).start()
    srv = None
    try:
        if mode == "both":
            cfg = json.load(open(os.path.join(HERE, "configs", "q4-best-c32-z5.json")))
            cfg["args"] = cfg["args"] + ["-np", "2"]
            cfg["name"] = "flm1017/llama"
            assert not subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True).stdout, "ya hay un llama-server"
            srv = B.launch(cfg)
            s = B.Srv(PORT); t0 = time.monotonic()
            while not s.healthy():
                if srv.poll() is not None or time.monotonic() - t0 > 600:
                    raise RuntimeError("llama-server no arranca")
                time.sleep(1)
            g = Gen(2200); g.join()
            assert not g.err, g.err
            json.dump(dict(ts=[t - g.ts[0] for t in g.ts], txt=g.txt, tm=g.tm, pf=llama_prefill(q["q8k"])),
                      open(os.path.join(outdir, "both-llama-solo.json"), "w"))
            say(f"llama sin FLM: {len(g.ts)} trozos a {(len(g.ts) - 1) / (g.ts[-1] - g.ts[0]):.1f}/s; {avail():.1f} GiB disponibles")
        for k, v in enumerate(order.split(), int(os.environ.get("K0", "1"))):
            one(v, k, mode, outdir, q, srv)
    finally:
        if srv is not None:
            B.stop(srv)
    say(f"DONE {mode}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
