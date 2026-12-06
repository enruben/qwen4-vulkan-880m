#!/usr/bin/env bash
# Dedup de expertos para 3-4 tokens: equivalencia dedup vs control con mtp2 y barrido de --spec-draft-n-max.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55
say() { echo "$(date +%T) $*"; }
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
say "equiv mtp2 dedup"; python3 equiv_q4.py configs/q4-mtp2-fuse7-nodedup.json logs/eq-f7-mtp2-nodedup.json
python3 equiv_q4.py configs/q4-mtp2-fuse7.json logs/eq-f7-mtp2.json logs/eq-f7-mtp2-nodedup.json
say "equiv mtp2 frente a la referencia mtp1"; python3 - <<'PY2'
import json
a=json.load(open("logs/eq-ref-mtp.json")); b=json.load(open("logs/eq-f7-mtp2.json"))
print(["IGUAL" if x==y else "DIFIERE" for x,y in zip(a,b)])
PY2
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (dec_short|pp_|healthy)|entorno|Error|error' ; }
for c in q4-mtp1-fuse7 q4-mtp2-fuse7 q4-mtp2-fuse7-nodedup q4-mtp3-fuse7 q4-mtp1-fuse7 q4-mtp2-fuse7; do b $c; done
say "QUEUE_DONE nmax"
