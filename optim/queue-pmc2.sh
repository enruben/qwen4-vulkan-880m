#!/usr/bin/env bash
# #9c: equivalencia de pm5c6 frente a sl y desempate de prosa (dec_short, 6 repeticiones, ABBA).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
say "equiv pm5c6 frente a sl"; python3 equiv_q4.py configs/q4-best-pm5c6.json logs/eq-pm5c6.json logs/eq-sl.json 2>&1 | grep -E "IGUAL|DIFIERE|prompt"
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 6 2>&1 | grep -E '^[0-9:]+ (healthy|dec_short|pp_)|entorno|Error|error' ; }
for c in q4-best-sl q4-best-pm5c6 q4-best-pm5c6 q4-best-sl; do b $c; done
say "QUEUE_DONE pmc2"
