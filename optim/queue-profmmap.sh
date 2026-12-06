#!/usr/bin/env bash
# Perfil del decode (GPU por grafo + tiempo de pared) del best con y sin -lm mmap, para aislar el −1,5 % de mmap.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
for c in q4-cmtp2-pf35 q4-cmtp2-pf35-mmap q4-cmtp2-pf35 q4-cmtp2-pf35-mmap; do
  say "prof $c"; python3 prof_decode.py configs/$c.json 400 > logs/decprof-$c.$(date +%H%M).txt 2>&1; tail -12 logs/decprof-$c.*.txt | tail -12
done
say "QUEUE_DONE profmmap"
