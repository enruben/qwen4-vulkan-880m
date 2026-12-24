#!/usr/bin/env python3
"""Memoria con y sin expertos compartidos: arranca el servidor de la config, espera /health y mide GTT usada, Shmem,
MemAvailable y la memoria DRM residente del servidor; con GGML_VK_SHARED_EXPERTS comprueba además el manifiesto
(shared_check.py). Uso: shared_mem.py configs/X.json"""
import glob, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_llama as B

def mem():
    mi = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
    gtt = sum(int(open(f).read()) for f in glob.glob('/sys/class/drm/card*/device/mem_info_gtt_used'))
    return dict(gtt_gib=round(gtt / 2**30, 2), shmem_gib=round(mi['Shmem'] / 2**20, 2),
                avail_gib=round(mi['MemAvailable'] / 2**20, 2), used_gib=round((mi['MemTotal'] - mi['MemAvailable']) / 2**20, 2))

cfg = json.load(open(sys.argv[1])); cfg["name"] += "-mem"
before = mem()
p = B.launch(cfg); srv = B.Srv(cfg.get("port", 8090)); t0 = time.monotonic()
try:
    while not srv.healthy():
        if p.poll() is not None or time.monotonic() - t0 > 900:
            raise RuntimeError("server did not become healthy")
        time.sleep(1)
    time.sleep(3)
    after = mem()
    pid = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()[0]
    drm = subprocess.run(["bash", "-c", f"cat /proc/{pid}/fdinfo/* 2>/dev/null | awk '/^drm-client-id/{{n=!($2 in s); s[$2]=1}} /^drm-resident-gtt/{{if(n)g+=$2}} /^drm-resident-vram/{{if(n)v+=$2}} END{{printf \"%.2f %.2f\", g/1048576, v/1048576}}'"],
                         capture_output=True, text=True).stdout.split()
    print(json.dumps(dict(name=cfg["name"], before=before, after=after,
                          delta={k: round(after[k] - before[k], 2) for k in after}, srv_drm_gtt_gib=drm[0], srv_drm_vram_gib=drm[1])))
    man = cfg["env"].get("GGML_VK_SHARED_EXPERTS")
    if man:
        m = json.load(open(man))
        print("manifest pid", m["pid"], "server pid", pid, "fds", m["fds"], "size GiB", [s / 2**30 for s in m["size"]], "tensores", len(m["tensors"]))
        subprocess.run([os.path.join(B.HERE, "shared_check.py"), man, B.expand_home(cfg["env"]["MODEL"])], check=False)
finally:
    B.stop(p)
