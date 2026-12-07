#!/usr/bin/env bash
# Indexer de prefill con la clave en registros (lightning_indexer_pp.comp) frente al de mosaico. RAM < 60 °C por fase.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
say "test-backend-ops LIGHTNING_INDEXER"; ../llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o LIGHTNING_INDEXER 2>&1 | tail -2
say "equiv lipp frente a ub2048"; python3 equiv_q4.py configs/q4-best-lipp.json logs/eq-lipp.json logs/eq-ub2048.json 2>&1 | tail -5
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 3 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error' ; }
for c in q4-best-lipp q4-best-lippoff q4-best-lipp q4-best-lippoff; do b $c; done
say "QUEUE_DONE lipp"
