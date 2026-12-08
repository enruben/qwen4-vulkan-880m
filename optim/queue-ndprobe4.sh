#!/usr/bin/env bash
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD' EXIT
say "upstream a274a39 (sin parches, sin MTP)"; python3 nd_probe.py configs/q4-upstream.json 4 16384
say "dev sin MTP"; python3 nd_probe.py configs/q4-best-nospec.json 4 16384
say "QUEUE_DONE ndprobe4"
