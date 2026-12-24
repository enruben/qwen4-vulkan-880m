#!/usr/bin/env python3
"""Prueba de extremo a extremo del modo híbrido: dos agentes por el proxy de `MODE=hybrid ./serve.sh`.

  e2e.py BASE PROMPT_B.txt REPS OUT.json

A: decode greedy largo. A los 5 s llega B (prompt largo, 64 tokens de respuesta). El proxy decide la ruta del prefill
de B (NPU o iGPU según NPU_MIN). Cada repetición antepone una línea distinta a B para que no reutilice la caché.
Mide: tok/s de A antes, durante el prefill de B y durante su decode; TTFT y decode de B; aceptación del borrador de B.
"""
import json, sys, threading, time, urllib.request

PROMPT_A = ("<|im_start|>user\nEscribe un tutorial largo y detallado, con ejemplos de código en C++, sobre cómo funciona "
            "una caché KV en un servidor de inferencia de LLM.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def stream(base, body, stamps, out):
    body = dict(body, stream=True)
    req = urllib.request.Request(base + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    text = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            d = json.loads(line[5:])
            if d.get("content"):
                stamps.append(time.monotonic())
                text.append(d["content"])
            if d.get("stop"):
                out["timings"] = d.get("timings")
                break
    out["text"] = "".join(text)


def rate(ts, a, b):
    ts = [t for t in ts if a <= t < b]
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0


def acc(t):
    t = t or {}
    n, k = t.get("draft_n"), t.get("draft_n_accepted")
    return round(k / n, 3) if n else None


def one(base, prompt_b, rep):
    sa, oa, sb, ob = [], {}, [], {}
    ta = threading.Thread(target=stream, args=(base, {"prompt": PROMPT_A, "n_predict": 1200, "temperature": 0, "top_k": 1}, sa, oa))
    ta.start()
    time.sleep(5.0)
    tb0 = time.monotonic()
    stream(base, {"prompt": f"<!-- run {rep} -->\n" + prompt_b, "n_predict": 64, "temperature": 0, "top_k": 1}, sb, ob)
    ta.join()
    if not sb or not sa:
        return dict(rep=rep, error="sin tokens (¿servidor parado?)")
    tb1, tbe = sb[0], sb[-1]
    tb = ob["timings"] or {}
    return dict(rep=rep, b_ttft_s=tb1 - tb0, b_prompt_n=tb.get("prompt_n"), b_decode_tps=rate(sb, tb1, tbe + 1),
                b_srv_decode_tps=tb.get("predicted_per_second"), b_acc=acc(tb), b_draft_n=tb.get("draft_n"),
                a_before=rate(sa, 0, tb0), a_during_b_prefill=rate(sa, tb0, tb1), a_during_b_decode=rate(sa, tb1, tbe),
                a_tokens_in_b_prefill=len([t for t in sa if tb0 <= t < tb1]), a_acc=acc(oa.get("timings")),
                b_text=ob["text"][:300])


def main(base, prompt_b, reps, out):
    pb = open(prompt_b).read()
    res = []
    for r in range(int(reps)):
        try:
            x = one(base, pb, r)
        except Exception as e:   # noqa: BLE001 - guardar las repeticiones hechas
            x = dict(rep=r, error=repr(e))
        res.append(x)
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in x.items() if k != "b_text"}), flush=True)
        time.sleep(10)
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:5])
