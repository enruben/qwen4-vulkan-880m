#!/usr/bin/env bash
# Aceptación por posición (n_max 3): norma hnorm por flujo (actual) frente a global (vLLM, #33778), con y sin d2t.
# No mide velocidad: no necesita modo medida ni enfriado. Compila dentro del lock para no molestar a otra cola.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
say "build"
( cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | tail -2 ) || { say "BUILD FALLÓ"; exit 1; }
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD' EXIT
a() { say "acc $*"; python3 acc_pos.py "$@" 2>&1 | grep -E "acc |murió|sin líneas|Error|error"; }
a configs/q4-mtp1-fuse9.json --tag hs
a configs/q4-mtp1-fuse9.json --tag hg --env LLAMA_MTP_HNORM_GLOBAL=1
a configs/q4-mtp1-fuse9.json --tag hs --greedy
a configs/q4-mtp1-fuse9.json --tag hg --greedy --env LLAMA_MTP_HNORM_GLOBAL=1
a configs/q4-mtp-nod2t.json --tag hs
a configs/q4-mtp-nod2t.json --tag hg --env LLAMA_MTP_HNORM_GLOBAL=1
say "QUEUE_DONE accpos"
