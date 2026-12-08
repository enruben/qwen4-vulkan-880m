#!/usr/bin/env bash
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
say "build"; ( cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | tail -1 )
PPPROF_TOP=5 python3 prof_prefill.py configs/q4-best-hcdump.json 3000 > /dev/null 2>&1
grep "qwen4 hcpre" logs/q4-best-hcdump-ppprof.server.log | head -12
say "QUEUE_DONE hcdump"
