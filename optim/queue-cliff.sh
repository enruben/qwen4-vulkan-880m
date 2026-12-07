#!/usr/bin/env bash
# Umbral de ~49K: ¿la GTT cruza el límite de páginas de TTM (30,8 GiB)? (cliff.py, logs/memwatch2.csv)
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
say "cliff dd3k"
python3 cliff.py configs/q4-cmtp2-pf35-lazy-dd3k.json 2>&1 | grep -vE '^\s*$'
say "QUEUE_DONE cliff"
