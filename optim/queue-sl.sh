#!/usr/bin/env bash
# Lista dispersa desde los índices TOP_K (GGML_VK_FA_SPARSE_LIST=1): equivalencia greedy (debe ser idéntica) y A/B de 2 rondas frente al best (cc).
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

say "equiv sl frente a cc"; python3 equiv_q4.py configs/q4-best-sl.json logs/eq-sl.json logs/eq-cc.json 2>&1 | grep -E "IGUAL|DIFIERE|prompt"
say "equiv largo 16K"; for c in cc sl; do python3 eq_long.py configs/q4-best-$c.json logs/eqlong-$c-s.json LLAMA_ARG_CTX_CHECKPOINTS=0 LLAMA_ARG_CACHE_RAM=0 2>&1 | tail -2; done
python3 -c "import json; a=json.load(open('logs/eqlong-cc-s.json')); b=json.load(open('logs/eqlong-sl-s.json')); print('eq_long', 'IGUAL' if a.get('text')==b.get('text') else 'DIFIERE', {k: (a.get(k), b.get(k)) for k in a if k!='text'})"
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 3 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error' ; }
for c in q4-best-cc q4-best-sl q4-best-sl q4-best-cc; do b $c; done
say "QUEUE_DONE sl"
