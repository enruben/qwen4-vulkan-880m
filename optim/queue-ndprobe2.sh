#!/usr/bin/env bash
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD' EXIT
say "lazy off"; python3 nd_probe.py configs/q4-best-lazyoff.json 4 16384
say "lazy off (otra vez)"; python3 nd_probe.py configs/q4-best-lazyoff.json 3 16384
say "QUEUE_DONE ndprobe2"
