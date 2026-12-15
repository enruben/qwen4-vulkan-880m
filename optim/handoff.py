#!/usr/bin/env python3
"""Prototipo de traspaso prefill NPU (FLM) -> decode iGPU (llama.cpp): lado llama.cpp.

  handoff.py native  CFG PROMPT.txt OUTDIR   # tokeniza, prefill nativo de n-1 tokens, guarda el slot (OUTDIR/native.bin),
                                             # ids.json (formato q4m_run) y la continuación greedy de referencia
  handoff.py restore CFG STATE.bin OUTDIR TAG # restaura STATE.bin (en OUTDIR, ruta de slots) y continúa con el prompt entero

La continuación se pide con /completion, prompt en ids, greedy, n_predict 128, n_probs 10 (logprobs del 1.er token).
"""
import json, os, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B

N_PRED = 128


def post(srv, path, body, timeout=3600):
    req = urllib.request.Request(srv.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d, time.monotonic() - t0


def start(cfg_path, outdir):
    cfg = json.load(open(cfg_path))
    cfg["args"] = list(cfg.get("args", [])) + ["--slot-save-path", outdir]
    cfg["name"] = cfg["name"] + "-handoff"
    p = B.launch(cfg)
    srv = B.Srv(cfg.get("port", 8090))
    t0 = time.monotonic()
    while not srv.healthy():
        if p.poll() is not None or time.monotonic() - t0 > 600:
            raise RuntimeError("server did not become healthy")
        time.sleep(1)
    return p, srv


def cont(srv, ids):
    d, wall = post(srv, "/completion", {"prompt": ids, "n_predict": N_PRED, "temperature": 0, "top_k": 1, "seed": 1,
                                        "cache_prompt": True, "id_slot": 0, "n_probs": 10, "return_tokens": True})
    first = d.get("completion_probabilities", [{}])[0]
    return dict(text=d["content"], tokens=d.get("tokens", []), timings=d["timings"], wall=wall,
                first_top=[(x.get("id"), x.get("logprob")) for x in first.get("top_logprobs", [])])


def native(cfg_path, prompt_path, outdir):
    os.makedirs(outdir, exist_ok=True)
    p, srv = start(cfg_path, outdir)
    try:
        ids = post(srv, "/tokenize", {"content": open(prompt_path).read(), "add_special": False})[0]["tokens"]
        json.dump({"p": {"ids": ids}}, open(os.path.join(outdir, "ids.json"), "w"))
        d, wall = post(srv, "/completion", {"prompt": ids[:-1], "n_predict": 0, "cache_prompt": True, "id_slot": 0})
        pre = dict(n=len(ids) - 1, wall=wall, timings=d.get("timings"))
        sv, sw = post(srv, "/slots/0?action=save", {"filename": "native.bin"})
        ref = cont(srv, ids)
        json.dump(dict(prefill=pre, save=dict(resp=sv, wall=sw), cont=ref), open(os.path.join(outdir, "native.json"), "w"), indent=1)
        print(f"native: {len(ids)} tokens, prefill n-1 {wall:.2f} s, save {sw:.2f} s; cont {ref['timings'].get('prompt_n')} pp + "
              f"{ref['timings'].get('predicted_n')} tok @ {ref['timings'].get('predicted_per_second', 0):.1f} tok/s")
        print("  first top:", ref["first_top"][:3], "| text:", ref["text"][:120].replace("\n", " "))
    finally:
        B.stop(p)


def restore(cfg_path, state, outdir, tag):
    p, srv = start(cfg_path, outdir)
    try:
        ids = json.load(open(os.path.join(outdir, "ids.json")))["p"]["ids"]
        rs, rw = post(srv, "/slots/0?action=restore", {"filename": os.path.basename(state)})
        out = cont(srv, ids)
        ref = json.load(open(os.path.join(outdir, "native.json")))["cont"]
        same = 0
        for a, b in zip(out["tokens"], ref["tokens"]):
            if a != b:
                break
            same += 1
        json.dump(dict(restore=dict(resp=rs, wall=rw), cont=out, same_prefix=same), open(os.path.join(outdir, f"restore-{tag}.json"), "w"), indent=1)
        print(f"restore {tag}: {rw:.2f} s; cont {out['timings'].get('prompt_n')} pp + {out['timings'].get('predicted_n')} tok @ "
              f"{out['timings'].get('predicted_per_second', 0):.1f} tok/s; greedy igual a la referencia en {same}/{len(ref['tokens'])} tokens")
        print("  first top:", out["first_top"][:3], "| ref:", ref["first_top"][:3])
        print("  text:", out["text"][:120].replace("\n", " "))
    finally:
        B.stop(p)


if __name__ == "__main__":
    if sys.argv[1] == "native":
        native(*sys.argv[2:5])
    elif sys.argv[1] == "restore":
        restore(*sys.argv[2:6])
