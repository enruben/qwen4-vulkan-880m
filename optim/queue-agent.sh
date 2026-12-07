#!/usr/bin/env bash
# Línea base del bench agéntico: best dd3k frente a upstream, intercalados, sesión de agente a 32K y 48K.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --agent 32768,49152 --agent-only 2>&1 | grep -E '^[0-9:]+ (agent|healthy)|entorno|Error|error' ; }
for c in q4-cmtp2-pf35-lazy-dd3k q4-upstream q4-cmtp2-pf35-lazy-dd3k q4-upstream; do b $c; done
say "QUEUE_DONE agent"
