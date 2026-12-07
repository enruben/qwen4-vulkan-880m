#!/usr/bin/env bash
# Greedy 16K: tile medio frente a tile grande, 3 veces cada uno, intercalado (separar el cambio del no determinismo previo).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
for i in 2 3 4; do
  for c in mmqlarge mmqsmall; do python3 eq_long.py configs/q4-best-$c.json logs/eqlong-$c-$i.json; done
done
say "QUEUE_DONE mmq-eq"
