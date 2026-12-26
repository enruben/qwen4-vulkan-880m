#!/usr/bin/env python3
"""Hybrid mode router: prefill on the NPU (FastFlowLM), decode on the iGPU (llama.cpp).

It sits in front of a llama-server started with -np N --slot-save-path STATE_DIR and forwards every request to it.
A chat or completion request goes to its own slot. When another slot is busy (an agent is decoding) and the new prompt
is long and mostly new to its slot, the NPU does the prefill instead of the iGPU: `q4m_run --serve` writes the state
as a llama.cpp slot file, POST /slots/<id>?action=restore loads it, and the request goes to llama-server, which then
prefills only the last token. (A q4m_run without the llama state patch writes its own dump and flm_state.serialize()
converts it here: 2-8 s at 47K tokens against 0.3-0.5 s in the engine.) The decode of the other agent keeps most of its speed
(0.9 -> 20-26 tok/s, optim/PLAN.md, 15-dic); the new request waits longer for its first token (1.5-1.9x).
If the NPU is not ready or fails, the request is served by llama.cpp alone.
With several long prompts at once the router balances the two engines: the prompts that arrive together are split
between them as one group, given the prompt tokens each engine still has to prefill (class Sched).
GET /hybrid?npu=0|1 turns the NPU route off or on while running (A/B tests), ?bias= and ?gather= set the split;
GET /hybrid reports the state.

  hybrid_proxy.py --listen 127.0.0.1:8090 --upstream http://127.0.0.1:8091 --slots 2 --state-dir DIR -- FLM_COMMAND...

FLM_COMMAND starts `q4m_run --serve DIR ...` (serve.sh builds it); it prints "ready", then "<key> dump: ..." after
each prefill of DIR/req.json, which leaves DIR/<key>.bin (the slot file) or, with an older q4m_run, DIR/<key>.snap.
"""
import argparse
import http.client
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flm_state  # noqa: E402

CHAT = {"/v1/chat/completions", "/chat/completions"}
ROUTED = CHAT | {"/completion", "/completions", "/v1/completions"}
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-connection", "content-length", "host"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Upstream:
    def __init__(self, url):
        u = urllib.parse.urlsplit(url)
        self.host, self.port = u.hostname, u.port or 80

    def conn(self, timeout=3600):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def json(self, path, body, timeout=600):
        c = self.conn(timeout)
        try:
            c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            data = r.read()
            if r.status != 200:
                raise RuntimeError(f"{path}: HTTP {r.status} {data[:200]!r}")
            return json.loads(data)
        finally:
            c.close()

    def healthy(self):
        try:
            c = self.conn(5)
            c.request("GET", "/health")
            ok = c.getresponse().status == 200
            c.close()
            return ok
        except OSError:
            return False


class Npu:
    """The resident q4m_run: one prefill at a time, through DIR/req.json."""

    def __init__(self, cmd, state_dir):
        self.cmd, self.dir = cmd, state_dir
        self.ready = threading.Event()
        self.turn = Turn()
        self.cv = threading.Condition()
        self.done = {}
        self.proc = None
        self.n = 0

    def start(self):
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            parts = line.split(" ", 2)
            if line == "ready":
                log("npu: ready")
                self.ready.set()
            elif len(parts) >= 2 and parts[1] in ("dump:", "error:"):
                with self.cv:
                    self.done[parts[0]] = line
                    self.cv.notify_all()
            elif not self.ready.is_set() or "error" in line.lower():
                log("npu: " + line)
        self.ready.clear()
        with self.cv:
            self.cv.notify_all()
        log(f"npu: engine exited with code {self.proc.wait()}; llama.cpp serves every request from now on")

    def prefill(self, ids, n_stream):
        """Prefill ids[:-1] on the NPU; returns the path of the state without its extension and the engine's timing
        line. The engine writes <path>.bin, a llama.cpp slot file for n_stream KV streams; an older one, <path>.snap."""
        self.n += 1
        key = f"r{self.n}"
        tmp = os.path.join(self.dir, "req.json.tmp")
        with open(tmp, "w") as f:
            json.dump({key: {"ids": ids, "llama_streams": n_stream}}, f)
        os.rename(tmp, os.path.join(self.dir, "req.json"))
        with self.cv:
            self.cv.wait_for(lambda: key in self.done or not self.ready.is_set(), timeout=120 + len(ids) / 100)
            line = self.done.pop(key, None)
        if line is None:
            self.ready.clear()   # a prefill that never ended leaves the engine in an unknown state
            raise RuntimeError("the NPU prefill did not finish")
        if " dump:" not in line:
            raise RuntimeError(line)
        return os.path.join(self.dir, key), line.split(" dump: ", 1)[1]

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class Turn:
    """One holder at a time; the waiting one with the lowest key goes next."""

    def __init__(self):
        self.cv = threading.Condition()
        self.held = False
        self.waiting = []

    def enter(self, key):
        """Join the queue before acquire(key): the keys of one group are all there when the first one asks."""
        with self.cv:
            self.waiting.append(key)

    def acquire(self, key):
        with self.cv:
            self.cv.wait_for(lambda: not self.held and min(self.waiting) == key)
            self.waiting.remove(key)
            self.held = True

    def release(self):
        with self.cv:
            self.held = False
            self.cv.notify_all()


class Sched:
    """Prompt tokens each engine still has to prefill, and which engine takes each new long prompt.

    Long prompts that arrive together (within `gather` s of each other) are decided as one group: every split of the
    group between the two engines is tried, and the one with the lowest cost wins. Cost of a split, in seconds:
    max(NPU queue time, w x iGPU prefill time) + job x (prompts on the NPU), with w = 1 + bias x (other active
    conversations). The iGPU also serves every later turn and all the decode, so its time weighs more with each
    agent that shares it; a prompt alone on an idle server goes to the engine that ends first (w = 1).
    job is what one handoff costs the iGPU (restore, empty MTP draft). The NPU rate follows the engine's reports.
    Measured with 4 agents (optim/PLAN.md, 26-dic): w = 3 gave the shortest task; with 2 agents w made no difference."""

    def __init__(self, npu_rate, igpu_rate, turn, bias=1.0, gather=0.0, job=0.0):
        self.npu_rate, self.igpu_rate, self.bias, self.gather, self.job = npu_rate, igpu_rate, bias, gather, job
        self.turn = turn   # the NPU's queue
        self.long = 0.0    # 1: the longest prompt of a group goes first on the NPU
        self.npu = self.igpu = 0
        self.enabled = True
        self.cv = threading.Condition()
        self.group, self.t_first, self.t_last = [], 0.0, 0.0
        self.incoming = 0   # requests whose prompt is being tokenized: they may join the group
        self.seq = 0

    def arriving(self, d):
        with self.cv:
            self.incoming += d
            self.cv.notify_all()

    def choose(self, n_ids, new, others):
        """None: the iGPU takes this prompt. Otherwise the key of its turn on the NPU (shortest prompt of its group
        first). The engine that takes it is charged with its tokens."""
        with self.cv:
            item = dict(n=n_ids, new=new, others=others, out=0)
            now = time.monotonic()
            if not self.group:
                self.t_first = now
            self.group.append(item)
            self.t_last = now
            while item["out"] == 0:
                now = time.monotonic()
                wait = self.gather - (now - self.t_last)
                if self.gather > 0 and self.incoming > 0 and now - self.t_first < 2.0:
                    wait = max(wait, 0.02)
                if wait <= 0:
                    self._decide()
                    self.cv.notify_all()
                else:
                    self.cv.wait(wait)
            return item["out"]

    def _decide(self):
        g, self.group = self.group, []
        self.seq += 1
        w = 1 + self.bias * max(x["others"] for x in g)
        best = None
        for mask in range(1 << len(g) if self.enabled else 1):
            on = [x for k, x in enumerate(g) if mask >> k & 1]
            t_npu = (self.npu + sum(x["n"] for x in on)) / self.npu_rate + len(on) if on else 0.0
            t_igpu = (self.igpu + sum(x["new"] for x in g) - sum(x["new"] for x in on)) / self.igpu_rate
            cost = max(t_npu, t_igpu * w) + self.job * len(on)
            if best is None or cost < best[0]:
                best = (cost, on)
        on = best[1]
        # an agent is decoding and both engines are idle: the decode stops while the iGPU prefills, so the NPU takes it
        if self.enabled and len(g) == 1 and g[0]["others"] and self.igpu == 0 and self.npu == 0:
            on = g
        for x in g:
            if any(x is y for y in on):
                self.npu += x["n"]
                x["out"] = (self.seq, -x["n"] if self.long else x["n"], id(x))
                self.turn.enter(x["out"])
            else:
                self.igpu += x["new"]
                x["out"] = None

    def add(self, engine, n):
        with self.cv:
            setattr(self, engine, max(0, getattr(self, engine) + n))

    def npu_measured(self, rate):
        with self.cv:
            self.npu_rate = 0.5 * self.npu_rate + 0.5 * rate


class Slots:
    def __init__(self, n):
        self.ids = [[] for _ in range(n)]
        self.used = [0.0] * n   # when each slot last took a prompt; 0: never
        self.busy = [False] * n
        self.cv = threading.Condition()

    def acquire(self, ids):
        """Wait for a free slot; take the one whose cached prompt shares the longest prefix with ids. With the same
        prefix (a prompt new to every slot), the slot used longest ago: an idle conversation keeps its cache."""
        with self.cv:
            self.cv.wait_for(lambda: not all(self.busy))
            free = [i for i, b in enumerate(self.busy) if not b]
            best = max(free, key=lambda i: (lcp(self.ids[i], ids), -self.used[i], -i))
            others = sum(self.busy)   # conversations already in a slot
            self.busy[best] = True
            self.used[best] = time.monotonic()
            return best, lcp(self.ids[best], ids), others

    def release(self, i, ids):
        with self.cv:
            self.ids[i] = ids
            self.busy[i] = False
            self.cv.notify_all()


def make_handler(args, up, npu, slots, sched):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else None

        def _forward(self, body, on_first=None):
            """on_first: called once when the first byte of the response body is there (the prefill is over)."""
            def first():
                nonlocal on_first
                if on_first:
                    on_first()
                    on_first = None
            c = up.conn()
            try:
                hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
                c.request(self.command, self.path, body=body, headers=hdrs)
                r = c.getresponse()
                self.send_response(r.status, r.reason)
                for k, v in r.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                length = r.getheader("Content-Length")
                if length is not None:
                    self.send_header("Content-Length", length)
                    self.end_headers()
                    data = r.read()
                    first()
                    self.wfile.write(data)
                else:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        chunk = r.read1(65536)
                        if not chunk:
                            break
                        first()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True   # the client left; closing the upstream connection stops the generation
            finally:
                first()
                c.close()

        def _prompt_ids(self, path, body):
            if path in CHAT:
                text = up.json("/apply-template", body)["prompt"]
            else:
                p = body.get("prompt")
                if isinstance(p, list) and p and all(isinstance(t, int) for t in p):
                    return p
                if not isinstance(p, str):
                    return None
                text = p
            return up.json("/tokenize", {"content": text, "add_special": True})["tokens"]

        def _routed(self, raw):
            sched.arriving(1)
            try:
                body = json.loads(raw)
                ids = self._prompt_ids(urllib.parse.urlsplit(self.path).path, body) if isinstance(body, dict) else None
            except Exception as e:   # noqa: BLE001 - anything odd goes to llama.cpp untouched
                log(f"pass-through ({e})")
                ids = None
            finally:
                sched.arriving(-1)
            if not ids:
                return self._forward(raw)
            slot, reuse, others = slots.acquire(ids)
            route = "igpu"
            try:
                new = len(ids) - reuse
                left = new   # what the iGPU has to prefill
                eligible = new >= args.npu_min and reuse * 4 <= new and len(ids) <= args.npu_max and npu.ready.is_set()
                if not eligible:
                    sched.add("igpu", new)
                elif (key := sched.choose(len(ids), new, others)) is None:
                    pass   # the iGPU, already charged
                else:
                    npu.turn.acquire(key)   # one NPU prefill at a time: wait for its turn
                    t0 = time.monotonic()
                    snap = state = None
                    try:
                        base, timing = npu.prefill(ids, args.slots)
                        t1 = time.monotonic()
                        snap, state = base + ".snap", base + ".bin"
                        conv = 0.0   # s the engine spent on the slot file; they are inside its prefill call
                        if " tok/s)" in timing:
                            sched.npu_measured(float(timing.split(" tok/s)")[0].rsplit("(", 1)[1]))
                        if " llama state " in timing:
                            conv = float(timing.rsplit(" llama state ", 1)[1].split()[0]) / 1e3
                        else:
                            flm_state.serialize(snap, ids, state, n_stream=args.slots)
                        up.json(f"/slots/{slot}?action=restore", {"filename": os.path.basename(state)})
                        route = (f"npu ({timing}; convert + restore {time.monotonic() - t1 + conv:.2f} s, "
                                 f"total {time.monotonic() - t0:.1f} s)")
                        left = 1
                    except Exception as e:   # noqa: BLE001 - fall back to the iGPU prefill
                        route = f"igpu (npu failed: {e})"
                    finally:
                        npu.turn.release()
                        sched.add("npu", -len(ids))
                        sched.add("igpu", left)
                        for f in (snap, state):
                            if f and os.path.exists(f):
                                os.remove(f)
                log(f"slot {slot}: {len(ids)} tokens, {reuse} cached, prefill on {route}")
                body["id_slot"] = slot
                body["cache_prompt"] = True
                self._forward(json.dumps(body).encode(), on_first=lambda: sched.add("igpu", -left))
            finally:
                slots.release(slot, ids)

        def _hybrid(self):
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            if "npu" in q:
                sched.enabled = q["npu"][0] not in ("0", "off", "false")
                log(f"npu route {'on' if sched.enabled else 'off'}")
            for k in ("bias", "gather", "job", "long"):   # A/B tests of the split
                if k in q:
                    setattr(sched, k, float(q[k][0]))
                    log(f"npu {k} {q[k][0]}")
            out = json.dumps({"npu": sched.enabled, "npu_ready": npu.ready.is_set(), "npu_pending": sched.npu,
                              "igpu_pending": sched.igpu, "bias": sched.bias, "gather": sched.gather, "job": sched.job, "long": sched.long,
                              "npu_rate": round(sched.npu_rate, 1)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def _handle(self):
            raw = self._body()
            if urllib.parse.urlsplit(self.path).path == "/hybrid":
                return self._hybrid()
            if self.command == "POST" and urllib.parse.urlsplit(self.path).path in ROUTED and raw:
                self._routed(raw)
            else:
                self._forward(raw)

        do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = _handle

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", default="127.0.0.1:8090")
    ap.add_argument("--upstream", default="http://127.0.0.1:8091")
    ap.add_argument("--slots", type=int, default=2, help="llama-server -np")
    ap.add_argument("--state-dir", required=True, help="llama-server --slot-save-path, shared with the NPU engine")
    ap.add_argument("--npu-min", type=int, default=4096, help="fewest new prompt tokens worth an NPU prefill")
    ap.add_argument("--npu-max", type=int, default=32768, help="longest prompt for the NPU (q4m_run --max-len)")
    ap.add_argument("--npu-bias", type=float, default=0.67, help="extra weight of the iGPU's prefill time per other active conversation")
    ap.add_argument("--gather", type=float, default=0.1, help="s to wait for other long prompts before the split (0: one by one)")
    ap.add_argument("--npu-job", type=float, default=5.0, help="s one handoff costs the iGPU (restore, empty MTP draft)")
    ap.add_argument("--npu-rate", type=float, default=340, help="NPU prefill tok/s while the iGPU also works")
    ap.add_argument("--igpu-rate", type=float, default=400, help="iGPU prefill tok/s, to balance the two engines")
    ap.add_argument("flm", nargs=argparse.REMAINDER, help="-- command that starts q4m_run --serve")
    args = ap.parse_args()
    cmd = args.flm[1:] if args.flm[:1] == ["--"] else args.flm
    if not cmd:
        ap.error("missing the NPU engine command after --")
    up = Upstream(args.upstream)
    log(f"waiting for llama-server at {args.upstream}")
    while not up.healthy():
        time.sleep(1)
    npu = Npu(cmd, args.state_dir)
    sched = Sched(args.npu_rate, args.igpu_rate, npu.turn, args.npu_bias, args.gather, args.npu_job)
    npu.start()   # after llama-server: its loading peak and the NPU engine's do not overlap
    host, port = args.listen.rsplit(":", 1)
    srv = http.server.ThreadingHTTPServer((host, int(port)), make_handler(args, up, npu, Slots(args.slots),
                                                                     sched))
    srv.daemon_threads = True
    log(f"listening on http://{args.listen} ({args.slots} slots; the NPU engine is loading)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        npu.stop()


if __name__ == "__main__":
    main()
