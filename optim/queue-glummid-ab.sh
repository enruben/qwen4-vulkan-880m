#!/usr/bin/env bash
# GLU (SwiGLU de expertos) + MUL_MAT_ID: SwiGLU dentro de la cuantización q8_1 de B, frente a la fusión apagada.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
say "build"; ( set -o pipefail; cd ../llama.cpp && cmake --build build --target test-backend-ops llama-server -j 12 2>&1 | tail -1 ) || { say "BUILD FALLÓ"; exit 1; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
BIN=../llama.cpp/build/bin
say "test-backend-ops MUL_MAT_ID_FUSION"; LD_LIBRARY_PATH=$BIN $BIN/test-backend-ops test -b Vulkan0 -o GLU 2>&1 | grep -E "FAIL|tests passed" | tail -3
say "equiv glummid frente a lippoff"; python3 equiv_q4.py configs/q4-best-glummid.json logs/eq-glummid.json logs/eq-lippoff.json 2>&1 | tail -5
say "equiv largo 16K"; python3 eq_long.py configs/q4-best-glummid.json logs/eqlong-glummid-1.json; python3 eq_long.py configs/q4-best-glummidoff.json logs/eqlong-glummidoff-1.json
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 3 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error' ; }
for c in q4-best-glummidoff q4-best-glummid q4-best-glummidoff q4-best-glummid; do b $c; done
say "QUEUE_DONE glummid-ab"
