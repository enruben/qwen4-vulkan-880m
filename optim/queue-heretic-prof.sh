#!/usr/bin/env bash
# Perfil por op del prefill 16K: control unsloth (q4-best-hq4) frente a Heretic (he-best). Explica el -10 % de prefill.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
for c in q4-best-hq4 he-best; do say "ppprof $c"; python3 prof_prefill.py configs/$c.json 16384 > logs/ppprof-$c.txt 2>&1; tail -25 logs/ppprof-$c.txt; done
say "QUEUE_DONE heretic-prof"
