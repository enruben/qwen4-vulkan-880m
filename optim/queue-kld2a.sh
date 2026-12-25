#!/usr/bin/env bash
# kld2, parte A: documentos y estados nativos de llama.cpp (ref ub2048 + suelos: trozos 1500/1000, ub512, f32).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say "lock tomado; avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB; ttm $(cat /sys/module/ttm/parameters/pages_limit)"
PY="../.venv/bin/python -I"
set -e
[ -f handoff/kld2/docs.json ] || $PY kld2.py docs configs/q4-best-hq4.json
$PY kld2.py states configs/q4-best-hq4.json ref --gen --live=live,c1500,c1000 '--save-live=c1500:q2k,q8k,q16k'
$PY kld2.py states configs/q4-best-hq4-ub512.json ub512
$PY kld2.py states configs/q4-best-hq4-f32.json f32 --docs=q2k,q4k,q8k,q16k || say "f32 falló"
say "QUEUE_DONE kld2a"
