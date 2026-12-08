#!/usr/bin/env bash
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD' EXIT
say "dev: sin checkpoints ni caché en RAM"; python3 nd_probe.py configs/q4-best-mmidmul.json 4 16384 LLAMA_ARG_CTX_CHECKPOINTS=0 LLAMA_ARG_CACHE_RAM=0
say "dev: sin checkpoints ni caché en RAM (servidor 2)"; python3 nd_probe.py configs/q4-best-mmidmul.json 3 16384 LLAMA_ARG_CTX_CHECKPOINTS=0 LLAMA_ARG_CACHE_RAM=0
say "QUEUE_DONE ndprobe5"
