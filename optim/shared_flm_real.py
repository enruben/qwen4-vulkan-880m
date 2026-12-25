#!/usr/bin/env python3
"""FLM (NPU) prefill reading the experts of a running llama-server (memfd, GGML_VK_SHARED_EXPERTS): launch llama-server
with CFG, wait until healthy, run CMD through tools/flm_shared_launch.py --from <llama's manifest>, stop llama-server.

  shared_flm_real.py CFG LLAMA_MANIFEST FLM_MANIFEST -- podman run ... q4m_run ...
"""
import json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B

Q = os.path.expanduser("~/Documentos/qwen4")


def main():
    cfg_path, lman, fman = sys.argv[1:4]
    cmd = sys.argv[5:] if sys.argv[4] == "--" else sys.argv[4:]
    cfg = json.load(open(cfg_path))
    cfg["env"]["GGML_VK_SHARED_EXPERTS"] = lman
    cfg["name"] += "-flmreal"
    if os.path.exists(lman):
        os.remove(lman)
    p = B.launch(cfg)
    srv = B.Srv(cfg.get("port", 8090))
    t0 = time.monotonic()
    try:
        while not srv.healthy():
            if p.poll() is not None or time.monotonic() - t0 > 600:
                sys.exit("llama-server did not become healthy")
            time.sleep(1)
        man = json.load(open(lman))
        print(f"llama-server pid {man['pid']} healthy in {time.monotonic() - t0:.0f} s; memfds {man['fds']} {sum(man['size']) / 2**30:.2f} GiB",
              flush=True)
        r = subprocess.run([f"{Q}/.venv/bin/python", "-I", f"{Q}/tools/flm_shared_launch.py", "--from", lman, "--manifest", fman, "--", *cmd])
        print("flm rc", r.returncode, flush=True)
        return r.returncode
    finally:
        B.stop(p)


if __name__ == "__main__":
    sys.exit(main())
