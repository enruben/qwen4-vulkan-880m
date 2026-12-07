#!/usr/bin/env bash
# Borrador de 3 frente a 2 tokens en el best, bench agéntico (código) 32K/48K + dec corto. RAM ≤ 60 °C por fase.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto' EXIT
b() { say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 6 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|Error|error' ; }
for c in q4-best-nmax3 q4-spf2-idx-ub2048 q4-best-nmax3 q4-spf2-idx-ub2048; do b $c; done
say "QUEUE_DONE nmax3"
