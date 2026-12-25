#!/usr/bin/env python3
"""Caja negra para cazar un reinicio por hardware (sync flood 0x08000800) durante una cola del modo híbrido.

  blackbox.py PREFIJO [PUERTO]     # escribe PREFIJO.csv y PREFIJO.kmsg hasta que lo matan

Cada línea va al disco con fsync: tras un reinicio, la última línea dice qué pasaba 0,5 s antes.
- PREFIJO.csv, cada 0,5 s: estado de energía de la NPU (runtime PM y D-state), sus contadores de tiempo activo y
  suspendido (un cambio = una transición), trabajo pendiente de cada motor según el proxy (GET /hybrid), carga y
  potencia de la iGPU, relojes de memoria, temperaturas (CPU, RAM, SSD), memoria disponible y vida de los motores.
- PREFIJO.kmsg: el log del kernel en directo (journalctl -kf), por si deja un error de máquina antes de caer.
Tras el reinicio: journalctl -b 0 -k | grep "reset reason".
"""
import glob, json, os, subprocess, sys, threading, time, urllib.request

NPU = "/sys/bus/pci/devices/0000:66:00.1"


def rd(path, default=""):
    try:
        return open(path).read().strip()
    except OSError:
        return default


def hwmon(name):
    return [os.path.dirname(f) for f in sorted(glob.glob("/sys/class/hwmon/hwmon*/name")) if rd(f) == name]


def kmsg(path):
    p = subprocess.Popen(["journalctl", "-kf", "-n", "0", "-o", "short-precise"], stdout=subprocess.PIPE, text=True, bufsize=1)
    with open(path, "a") as f:
        for line in p.stdout:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def alive(name):
    for d in glob.glob("/proc/[0-9]*/comm"):
        if rd(d) == name:
            return 1
    return 0


def main(prefix, port="8090"):
    threading.Thread(target=kmsg, args=(prefix + ".kmsg",), daemon=True).start()
    gpu = (hwmon("amdgpu") or [""])[0]
    cpu = (hwmon("k10temp") or [""])[0]
    ram = hwmon("spd5118")
    ssd = (hwmon("nvme") or [""])[0]
    drm = os.path.dirname(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")[0])
    cols = ("time,npu_rpm,npu_dstate,npu_active_ms,npu_susp_ms,npu_route,npu_pending,igpu_pending,gpu_busy,gpu_w,mclk,fclk,"
            "cpu_c,ram_c,ssd_c,avail_mib,llama,q4m")
    with open(prefix + ".csv", "a") as f:
        f.write(cols + "\n")
        while True:
            t = time.time()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/hybrid", timeout=0.3) as r:
                    h = json.loads(r.read())
                hyb = f"{int(h['npu'])},{h['npu_pending']},{h['igpu_pending']}"
            except Exception:   # noqa: BLE001 - sin servidor: columnas vacías
                hyb = ",,"
            cur = lambda p: next((l.split()[1] for l in rd(p).splitlines() if l.endswith("*")), "")   # noqa: E731
            row = [time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 10) % 10}",
                   rd(NPU + "/power/runtime_status"), rd(NPU + "/power_state"), rd(NPU + "/power/runtime_active_time"),
                   rd(NPU + "/power/runtime_suspended_time"), hyb, rd(drm + "/gpu_busy_percent"),
                   f"{int(rd(gpu + '/power1_average', rd(gpu + '/power1_input', '0')) or 0) / 1e6:.1f}",
                   cur(drm + "/pp_dpm_mclk"), cur(drm + "/pp_dpm_fclk"),
                   f"{int(rd(cpu + '/temp1_input', '0')) / 1000:.0f}",
                   f"{max([int(rd(d + '/temp1_input', '0')) for d in ram] or [0]) / 1000:.1f}",
                   f"{int(rd(ssd + '/temp1_input', '0')) / 1000:.0f}",
                   str(int(rd("/proc/meminfo").split("MemAvailable:")[1].split()[0]) // 1024),
                   str(alive("llama-server")), str(alive("q4m_run"))]
            f.write(",".join(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            time.sleep(max(0.05, 0.5 - (time.time() - t)))


if __name__ == "__main__":
    main(*sys.argv[1:])
