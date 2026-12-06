#!/usr/bin/env bash
# MUL_MAT_ID dedup de expertos para 2 tokens (verificación MTP): tests, equivalencia, perfil y A/B en el mismo binario (env de control).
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
say "test-backend-ops MUL_MAT_ID"; ../llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT_ID 2>&1 | grep -E "FAIL|passed" | tail -3
say "equiv mtp"; python3 equiv_q4.py configs/q4-mtp1-fuse6.json logs/eq-f6-mtp.json logs/eq-ref-mtp.json
say "perfil mtp"; python3 prof_decode.py configs/q4-mtp1-fuse6.json 300 > logs/decprof-mtp-fuse6.txt 2>&1; head -4 logs/decprof-mtp-fuse6.txt
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (dec_short|pp_|healthy)|entorno|Error|error' ; }
for c in q4-mtp1-fuse6-nodedup q4-mtp1-fuse6 q4-mtp1-fuse6-nodedup q4-mtp1-fuse6; do b $c; done
say "QUEUE_DONE dedup"
