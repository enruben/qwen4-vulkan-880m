#!/usr/bin/env bash
# Logprobs del primer token tras 16K, 4 prefills por variante: ¿qué apaga el no determinismo?
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
say "build"; ( cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | tail -1 )
for V in ${VARS:-X=1}; do
  say "variante $V"; python3 nd_probe.py configs/q4-best-mmidmul.json 4 16384 $V
done
say "QUEUE_DONE ndprobe"
