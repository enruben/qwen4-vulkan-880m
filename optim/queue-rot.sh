#!/usr/bin/env bash
# Fila rep rotada + indexer de 16 lanes (rot) frente a la misma build sin ellos (rotoff).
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
say "equiv rotoff frente a lippoff"; python3 equiv_q4.py configs/q4-best-rotoff.json logs/eq-rotoff.json logs/eq-lippoff.json 2>&1 | grep -E "IGUAL|DIFIERE|prompt"
say "equiv rot frente a lippoff"; python3 equiv_q4.py configs/q4-best-rot.json logs/eq-rot.json logs/eq-lippoff.json 2>&1 | grep -E "IGUAL|DIFIERE|prompt"
say "equiv largo 16K"; python3 eq_long.py configs/q4-best-rot.json logs/eqlong-rot.json 2>&1 | tail -2; python3 eq_long.py configs/q4-best-rotoff.json logs/eqlong-rotoff.json 2>&1 | tail -2
say "eqlong textos iguales: $(python3 -c "import json;print(json.load(open('logs/eqlong-rot.json'))['text']==json.load(open('logs/eqlong-rotoff.json'))['text'])")"
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 3 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error' ; }
for c in q4-best-rotoff q4-best-rot q4-best-rot q4-best-rotoff; do b $c; done
say "QUEUE_DONE rot"
