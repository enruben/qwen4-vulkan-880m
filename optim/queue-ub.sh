#!/usr/bin/env bash
# Prefill con ubatch 1024 / 2048 frente a 512 (spf2-idx). RAM < 60 °C antes de cada fase. Equivalencia de ub2048 antes.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto' EXIT
say "equiv ub2048"; python3 equiv_q4.py configs/q4-spf2-idx-ub2048.json logs/eq-ub2048.json logs/eq-dd3k.json 2>&1 | tail -5
b() { say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 3 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|Error|error' ; }
for c in q4-spf2-idx-ub2048 q4-spf2-idx-ub1024 q4-dd3k-spf2-idx q4-spf2-idx-ub2048; do b $c; done
say "QUEUE_DONE ub"
