#!/usr/bin/env bash
# d2t: recorte del vocabulario del borrador MTP (32K, 64K) frente a q4-mtp1-eh. Más aceptación en castellano.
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
for c in q4-mtp1-eh q4-mtp1-d2t32 q4-mtp1-d2t64 q4-mtp1-eh q4-mtp1-d2t32 q4-mtp1-d2t64 q4-mtp1-eh; do b $c --long 49152; done
for c in q4-mtp1-eh q4-mtp1-d2t32 q4-mtp1-d2t64; do python3 acc_es.py configs/$c.json 2>&1 | tail -1; done
python3 - <<'PY2'
import json
for l in list(open("ledger.jsonl"))[-7:]:
    r = json.loads(l); print(r["name"], "dec", r.get("dec_short"), "acc", r.get("draft_accept"), "pp16K", r.get("pp_16384"), "dec16K", r.get("dec_16384"), r.get("accept_16384"),
        "pp48K", r.get("pp_49152"), "dec48K", r.get("dec_49152"), r.get("accept_49152"), "mem", r.get("mem_gib"), "needles", r.get("needles_16384"), r.get("needles_49152"), r.get("flags"))
PY2
say "QUEUE_DONE d2t"
