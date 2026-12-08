#!/usr/bin/env bash
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
say "build"; ( cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | grep -E "error|Built target llama-server$" )
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD' EXIT
for k in 1 2; do say "zero buffers, servidor $k"; python3 nd_probe.py configs/q4-best-mmidmul.json 3 16384 QWEN4_ZERO_BUFFERS=1; done
say "QUEUE_DONE ndprobe3"
