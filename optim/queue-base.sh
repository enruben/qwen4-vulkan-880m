#!/usr/bin/env bash
# Base de Qwen4-35B-A3B (upstream a274a39 sin parches) frente a Inkling optimizado, misma sesión.
# ABA: q4-base, ink-best, q4-base con 16K y 48K; después perfil por op del decode (q4-perf).
# El entorno (performance, EC 3) lo pone env-medida.sh con root antes de lanzar esta cola.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55
say() { echo "$(date +%T) $*"; }
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
say "inicio: profile=$(cat /sys/firmware/acpi/platform_profile) ec=$(cat /sys/devices/platform/qc71_laptop/performance_mode) brave=$(pgrep -c -x brave)"
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (RAM|dec_short|pp_|reuse|healthy)|entorno|Error|error' ; }
b q4-base --long 49152
b ink-best --long 49152
b q4-base --long 49152
say "perf q4"; python3 perf_bs.py configs/q4-perf.json
python3 - <<'PY'
import json
for l in list(open("ledger.jsonl"))[-3:]:
    r = json.loads(l); print(r["name"], "mem_gib", r.get("mem_gib"), "startup", r.get("startup_s"), "ttft", r.get("ttft_short_ms"), "dec", r.get("dec_short"),
        "pp16K", r.get("pp_16384"), "dec16K", r.get("dec_16384"), "pp48K", r.get("pp_49152"), "dec48K", r.get("dec_49152"),
        "needles", r.get("needles_16384"), r.get("needles_49152"), "flags", r.get("flags"))
PY
say "QUEUE_DONE base"
