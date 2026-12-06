#!/usr/bin/env bash
# Profundidad adaptativa: n_max 2, el 2.º token solo con p ≥ τ (hnorm global). Compila dentro del lock.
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
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (dec_short|pp_|healthy)|entorno|Error|error' ; }
( cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | tail -1 ) || { say "BUILD FALLÓ"; exit 1; }
for c in q4-mtp1-fuse9 q4-mtp2-hg-pf70 q4-mtp2-hg-pf50 q4-mtp2-hg-pf85 q4-mtp1-fuse9 q4-mtp2-hg-pf70 q4-mtp2-hg-pf85 q4-mtp2-hg-pf50; do b $c; done
say "QUEUE_DONE adapt"
