#!/usr/bin/env python3
"""Fase 2: dos agentes a la vez. A genera (decode largo, slot 0); a los 5 s llega B con un prompt largo (slot 1).

  conc.py llama CFG PROMPT_B.txt OUT.json   # B entra en llama.cpp: su prefill comparte la iGPU con el decode de A
  conc.py npu   CFG PROMPT_B.txt OUT.json   # B hace el prefill en la NPU (q4m_run residente), traspaso del estado
                                            # (flm2llama.serialize + /slots/1?action=restore) y decode en llama.cpp

Mide: tok/s de A antes, durante el prefill de B y después; TTFT de B; decode de B. El servidor usa -np 2.
"""
import json, os, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_llama as B
import flm2llama as C

HD = os.path.join(HERE, "handoff")
FLM_BIN = os.environ.get("FLM_BIN", os.path.join(HERE, "..", "fastflowlm/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin"))
XCL = "/opt/fastflowlm/share/flm/xclbins/Qwen4-35B-A3B-NPU2"
PROMPT_A = ("<|im_start|>user\nEscribe un tutorial largo y detallado, con ejemplos de código en C++, sobre cómo funciona "
            "una caché KV en un servidor de inferencia de LLM.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def post(base, path, body, timeout=3600):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stream(base, body, stamps):
    """POST /completion con stream; apunta la hora de cada trozo con contenido."""
    body = dict(body, stream=True)
    req = urllib.request.Request(base + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            d = json.loads(line[5:])
            if d.get("content"):
                stamps.append(time.monotonic())
            if d.get("stop"):
                stamps.append(("timings", d.get("timings")))
                break


def rate(stamps, a, b):
    ts = [t for t in stamps if isinstance(t, float) and a <= t < b]
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0


def main(mode, cfg_path, prompt_b, out):
    cfg = json.load(open(cfg_path))
    cfg["args"] = list(cfg.get("args", [])) + ["-np", "2", "--slot-save-path", HD]
    cfg["name"] = cfg["name"] + "-conc"
    flm = None
    if mode == "npu":
        for f in ("b_ids.json", "b.snap"):
            if os.path.exists(os.path.join(HD, f)):
                os.remove(os.path.join(HD, f))
        flm = subprocess.Popen(
            ["podman", "run", "--rm", "--name", "flm-conc", "--network", "none", "--device", "/dev/accel/accel0", "--ulimit", "memlock=-1:-1",
             "--group-add", "keep-groups", "--security-opt", "label=disable", "-e", "Q4M_WAIT=1",
             "-v", os.path.expanduser("~/flm-models/models/Qwen4-35B-A3B-NPU2") + ":/model:ro", "-v", HD + ":/h", "-v", FLM_BIN + ":/b:ro",
             "flm-dev:1.0.16", "taskset", "-c", os.environ.get("FLM_CPUS", "4-9,14-19"), "/b/q4m_run", "--chunk", "2048", "--max-len", "16384",
             "--npu", XCL + "/decode.xclbin", "--prefill", XCL + "/prefill_overlay.xclbin", "--dump", "/h", "/model", "/h/b_ids.json"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in flm.stdout:
            if line.strip() == "ready":
                break
        print("FLM residente y listo")
    p = B.launch(cfg)
    srv = B.Srv(cfg.get("port", 8090))
    t0 = time.monotonic()
    while not srv.healthy():
        if p.poll() is not None or time.monotonic() - t0 > 600:
            raise RuntimeError("server did not become healthy")
        time.sleep(1)
    res = dict(mode=mode, flm_cpus=os.environ.get("FLM_CPUS", "4-9,14-19"))
    try:
        ids_b = post(srv.base, "/tokenize", {"content": open(prompt_b).read(), "add_special": False})["tokens"]
        res["b_tokens"] = len(ids_b)
        sa = []
        ta = threading.Thread(target=stream, args=(srv.base, {"prompt": PROMPT_A, "n_predict": 1200, "temperature": 0, "top_k": 1,
                                                             "id_slot": 0, "cache_prompt": True}, sa))
        ta.start()
        time.sleep(5.0)
        tb0 = time.monotonic()
        sb = []
        if mode == "llama":
            stream(srv.base, {"prompt": ids_b, "n_predict": 64, "temperature": 0, "top_k": 1, "id_slot": 1, "cache_prompt": True}, sb)
            tb_pre = None
        else:
            json.dump({"b": {"ids": ids_b}}, open(os.path.join(HD, "b_ids.json.tmp"), "w"))
            os.rename(os.path.join(HD, "b_ids.json.tmp"), os.path.join(HD, "b_ids.json"))
            dump_line = ""
            for line in flm.stdout:
                if " dump: " in line:
                    dump_line = line.strip(); break
            t_npu = time.monotonic()
            n = C.serialize(os.path.join(HD, "b.snap"), ids_b, os.path.join(HD, "b.bin"), n_stream=2)
            t_ser = time.monotonic()
            rs = post(srv.base, "/slots/1?action=restore", {"filename": "b.bin"})
            t_rs = time.monotonic()
            res.update(npu_dump=dump_line, npu_s=t_npu - tb0, serialize_s=t_ser - t_npu, restore_s=t_rs - t_ser, state_mb=n / 1e6)
            stream(srv.base, {"prompt": ids_b, "n_predict": 64, "temperature": 0, "top_k": 1, "id_slot": 1, "cache_prompt": True}, sb)
            tb_pre = t_rs
        tb_first = next(t for t in sb if isinstance(t, float))
        tb_end = [t for t in sb if isinstance(t, float)][-1]
        ta.join()
        res.update(b_ttft_s=tb_first - tb0, b_decode_tps=rate(sb, tb_first, tb_end + 1),
                   b_timings=[t for t in sb if isinstance(t, tuple)][0][1],
                   a_before=rate(sa, 0, tb0), a_during_b_prefill=rate(sa, tb0, tb_first), a_during_b_decode=rate(sa, tb_first, tb_end),
                   a_after=rate(sa, tb_end, 1e18), a_timings=[t for t in sa if isinstance(t, tuple)][0][1])
        a_ts = [t for t in sa if isinstance(t, float)]
        res["a_tokens_in_b_prefill"] = len([t for t in a_ts if tb0 <= t < tb_first])
    finally:
        B.stop(p)
        if flm is not None:
            subprocess.run(["podman", "stop", "-t", "5", "flm-conc"], capture_output=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if "timings" not in k}, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
