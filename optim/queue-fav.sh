#!/usr/bin/env bash
# Unión del tile disperso de FA en la verificación MTP (fav) frente a la misma build sin ella (favoff).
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
say "equiv favoff frente a lippoff"; python3 equiv_q4.py configs/q4-best-favoff.json logs/eq-favoff.json logs/eq-lippoff.json 2>&1 | grep -E "IGUAL|DIFIERE|prompt"
say "equiv fav frente a lippoff"; python3 equiv_q4.py configs/q4-best-fav.json logs/eq-fav.json logs/eq-lippoff.json 2>&1 | grep -E "IGUAL|DIFIERE|prompt"
say "equiv largo 16K"; python3 eq_long.py configs/q4-best-fav.json logs/eqlong-fav.json 2>&1 | tail -2; python3 eq_long.py configs/q4-best-favoff.json logs/eqlong-favoff.json 2>&1 | tail -2
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 3 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error' ; }
for c in q4-best-favoff q4-best-fav q4-best-fav q4-best-favoff; do b $c; done
say "QUEUE_DONE fav"
