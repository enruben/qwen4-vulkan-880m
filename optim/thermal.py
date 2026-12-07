#!/usr/bin/env python3
"""¿El umbral de ~49K es térmico (RAM DDR5 caliente) o de posición en la caché?

Decode del mismo prompt largo en caliente y en frío, y decode de contexto corto en frío y en caliente.
Uso: python3 thermal.py configs/X.json [tokens_largo] > logs/thermal.txt
"""
import json, os, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B

cfg = json.load(open(sys.argv[1]))
LONG = int(sys.argv[2]) if len(sys.argv) > 2 else 52000
COOL = float(os.environ.get("COOL_C", "58"))
samples = []   # (t, ram_c)
stop_s = threading.Event()


def sampler():
    while not stop_s.is_set():
        samples.append((time.monotonic(), B.ram_c()))
        time.sleep(1)


def ask(srv, msgs, n, tag):
    r0 = B.ram_c()
    r = srv.chat(msgs, n, reasoning_effort="none")
    t = r["t"]
    acc = round(t["draft_n_accepted"] / t["draft_n"], 3) if t.get("draft_n") else None
    print(f"{time.strftime('%T')} {tag}: prompt {t['prompt_n']} (+cache {t.get('cache_n')}) pp {t['prompt_per_second']:.1f} | "
          f"gen {t['predicted_n']} dec {t['predicted_per_second']:.2f} tok/s acc {acc} | "
          f"ms/tok {t['predicted_ms'] / max(1, t['predicted_n']):.1f} | RAM {r0:.1f} -> {B.ram_c():.1f} °C",
          flush=True)
    return r


def wait_cool(tag):
    t0 = time.monotonic()
    while B.ram_c() > COOL and time.monotonic() - t0 < 1500:
        time.sleep(5)
    print(f"{time.strftime('%T')} {tag}: RAM {B.ram_c():.1f} °C tras {time.monotonic() - t0:.0f} s", flush=True)


short = [{"role": "user", "content": "Write a C function that parses a CSV line into fields, handling quoted fields. "
                                     "Only the code."}]
doc, _ = B.document(LONG, seed=4242)
long_msgs = [{"role": "user", "content": doc + "\nThen write a long summary of the document's themes."}]

threading.Thread(target=sampler, daemon=True).start()
wait_cool("inicio")
srv = B.Srv(cfg.get("port", 8090))
p = B.launch(cfg)
try:
    while not srv.healthy():
        if p.poll() is not None:
            sys.exit("el servidor murió")
        time.sleep(1)
    ask(srv, short, 384, "a corto frío")
    ask(srv, long_msgs, 384, "b largo tras prefill (caliente)")
    ask(srv, long_msgs, 384, "c largo en caché, caliente")
    wait_cool("d enfriado")
    ask(srv, long_msgs, 384, "e largo en caché, frío")
    ask(srv, short, 384, "f corto frío")
    doc2, _ = B.document(LONG, seed=4343)
    ask(srv, [{"role": "user", "content": doc2 + "\nReply OK."}], 4, "g calentar: prefill largo nuevo")
    ask(srv, short, 384, "h corto caliente")
finally:
    B.stop(p)
    stop_s.set()
    with open(os.path.join(B.HERE, "logs", "thermal-ram.csv"), "w") as f:
        t0 = samples[0][0] if samples else 0
        f.writelines(f"{t - t0:.0f},{c:.1f}\n" for t, c in samples)
