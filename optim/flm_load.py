#!/usr/bin/env python3
"""Carga de prefill para FLM: envía prompts de ~N tokens únicos (sin acierto de caché de prefijos), max_tokens 1.
Escribe una línea CSV por petición: hora_inicio,hora_fin,prompt_tokens,segundos,tok_s.

  python3 flm_load.py OUT.csv [--chars 64000] [--n 0 (sin fin)] [--port 52625] [--model qwen4:35b-a3b]
"""
import argparse, json, os, random, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--chars", type=int, default=64000)
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--port", type=int, default=52625)
ap.add_argument("--model", default="qwen4:35b-a3b")
a = ap.parse_args()

text = open(os.path.expanduser("~/.cache/qwen4-kld/wiki.test.raw"), encoding="utf-8").read()
url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
i = 0
with open(a.out, "a") as f:
    while a.n == 0 or i < a.n:
        i += 1
        off = random.randrange(0, len(text) - a.chars)
        body = {"model": a.model, "max_tokens": 1, "temperature": 0, "stream": False,
                "messages": [{"role": "user", "content": f"[{time.time_ns()}]\n" + text[off:off + a.chars] + "\nResume en una frase."}]}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time()
        try:
            r = json.load(urllib.request.urlopen(req, timeout=600))
            pt = r.get("usage", {}).get("prompt_tokens", 0)
        except Exception as e:
            pt = -1
            print(f"error: {e}", flush=True)
        t1 = time.time()
        f.write(f"{time.strftime('%H:%M:%S', time.localtime(t0))},{time.strftime('%H:%M:%S', time.localtime(t1))},{pt},{t1 - t0:.2f},{pt / (t1 - t0) if pt > 0 else 0:.1f}\n")
        f.flush()
