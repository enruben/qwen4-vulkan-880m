#!/usr/bin/env bash
# A/B greedy del indexer QSA a 40K y 53K: original (livecoff) / vec (dd3k) / vec + filas (idxrows). RAM < 60 °C antes de cada prompt.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
for c in q4-dd3k-livecoff q4-cmtp2-pf35-lazy-dd3k q4-dd3k-idxrows q4-dd3k-livecoff q4-cmtp2-pf35-lazy-dd3k q4-dd3k-idxrows; do
  say "cliff $c"; COOL_C=60 python3 cliff.py configs/$c.json 47400,62900 2>&1 | grep -E 'largo|corto|rror'
done
say "QUEUE_DONE idx2"
