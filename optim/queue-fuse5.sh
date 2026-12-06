#!/usr/bin/env bash
# Lote fuse5 (HC_POST_GATE_RMS_NORM_MUL) y --backend-sampling: A/B corto frente a fuse3 (llama.cpp-fuse2 en 7365f84).
# Antes: comprobación de muestreo (sample_check.py) con y sin -bs.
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
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (RAM|dec_short|pp_|healthy)|entorno|Error|error' ; }
say "sample_check ref"; python3 sample_check.py configs/q4-mtp1-fuse3ref.json 2>&1 | tail -1
say "sample_check ref-bs"; python3 sample_check.py configs/q4-mtp1-fuse3ref-bs.json 2>&1 | tail -1
for c in q4-mtp1-fuse3ref q4-mtp1-fuse5 q4-mtp1-fuse3ref-bs q4-mtp1-fuse3ref q4-mtp1-fuse5 q4-mtp1-fuse3ref-bs; do b $c; done
python3 - <<'PY2'
import json
for l in list(open("ledger.jsonl"))[-6:]:
    r = json.loads(l); print(r["name"], "dec", r.get("dec_short"), "acc", r.get("draft_accept"), "pp16K", r.get("pp_16384"), "dec16K", r.get("dec_16384"),
        "pp48K", r.get("pp_49152"), "dec48K", r.get("dec_49152"), "mem", r.get("mem_gib"), "needles", r.get("needles_16384"), r.get("needles_49152"), r.get("flags"))
PY2
say "QUEUE_DONE fuse5"
