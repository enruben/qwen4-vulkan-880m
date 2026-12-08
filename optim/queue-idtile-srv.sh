#!/usr/bin/env bash
# Tile de expertos con el reparto real del router: prefill 16K en el servidor.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
say "build"; ( cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | tail -1 )
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto' EXIT
b() { say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 2 2>&1 | grep -E '^[0-9:]+ (healthy|dec_short|pp_)|Error|error' ; }
for c in q4-best-mmidmul q4-best-idt6432 q4-best-idt12832 q4-best-idt3264 q4-best-idt3232 q4-best-mmidmul; do b $c; done
say "QUEUE_DONE idtile"
