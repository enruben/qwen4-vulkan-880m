#!/usr/bin/env bash
# Perfil de decode del best (mmidmul) con formas de op: documento de 32K y 300 tokens.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
say "build"; ( cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | tail -1 )
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
python3 prof_decode.py configs/q4-best-mmidmul-shapes.json 300 32768 > logs/decprof4-32k.txt 2>&1; head -3 logs/decprof4-32k.txt
say "QUEUE_DONE decprof"
