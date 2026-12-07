#!/usr/bin/env bash
# Estado lento: bench agéntico 48K del best con memwatch3 (compactación, migración, kswapd) para correlacionar.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto' EXIT
for i in 1 2; do
  say "bench agente 48K dd3k ($i)"
  COOL_C=60 python3 bench_llama.py run configs/q4-cmtp2-pf35-lazy-dd3k.json --agent 49152 --agent-only 2>&1 | grep -E '^[0-9:]+ (agent|healthy)|Error|error'
done
say "QUEUE_DONE slow"
