#!/usr/bin/env bash
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD' EXIT
E="LLAMA_ARG_CTX_CHECKPOINTS=0 LLAMA_ARG_CACHE_RAM=0"
for k in 1 2 3; do say "upstream a274a39, servidor $k"; python3 nd_probe.py configs/q4-upstream.json 1 16384 $E; done
say "QUEUE_DONE ndprobe7"
