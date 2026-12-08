#!/usr/bin/env bash
# Perfil por op del prefill del best (tile medio) con forma y nombre de cada op: 16K frío.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
export COOL_PHASE_C=60 PPPROF_TOP=70
say "build"; ( cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | tail -1 )
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
python3 prof_prefill.py configs/q4-best-mmqsmall-shapes.json 16384 > logs/ppprof-shapes-16k.txt 2>&1; grep -E '^q4-' logs/ppprof-shapes-16k.txt
say "QUEUE_DONE ppshapes"
