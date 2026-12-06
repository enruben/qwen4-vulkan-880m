#!/usr/bin/env bash
# Expertos down (k=512) con 3 tokens: un despacho por token en vez de dedup. Equivalencia greedy y A/B C-X-C-X-C.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55
say() { echo "$(date +%T) $*"; }
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
say "build"; ( set -o pipefail; cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | tail -1 ) || { say "BUILD FALLÓ"; exit 1; }
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (dec_short|pp_|healthy)|entorno|Error|error' ; }
say "equiv"; python3 equiv_q4.py configs/q4-cmtp2-pf35-lazy.json logs/eq-lazy.json 2>&1 | tail -2
python3 equiv_q4.py configs/q4-cmtp2-pf35-lazy-dd3k.json logs/eq-dd3k.json logs/eq-lazy.json 2>&1 | tail -2
for c in q4-cmtp2-pf35-lazy q4-cmtp2-pf35-lazy-dd3k q4-cmtp2-pf35-lazy q4-cmtp2-pf35-lazy-dd3k q4-cmtp2-pf35-lazy; do b $c; done
say "QUEUE_DONE dd3k"
