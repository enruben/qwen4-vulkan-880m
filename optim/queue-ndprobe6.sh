#!/usr/bin/env bash
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD' EXIT
E="LLAMA_ARG_CTX_CHECKPOINTS=0 LLAMA_ARG_CACHE_RAM=0"
for k in 1 2; do say "sin graph_optimize, servidor $k"; python3 nd_probe.py configs/q4-best-mmidmul.json 2 16384 $E GGML_VK_DISABLE_GRAPH_OPTIMIZE=1; done
for k in 1 2; do say "sin ASLR, servidor $k"; setarch "$(uname -m)" -R python3 nd_probe.py configs/q4-best-mmidmul.json 2 16384 $E; done
say "QUEUE_DONE ndprobe6"
