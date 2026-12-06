#!/usr/bin/env bash
# Aceptación por posición de borradores publicados: DFlash2 (RadixArk) y CodeMTP (beanscrack). No mide velocidad.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD' EXIT
a() { say "acc $*"; python3 acc_pos.py "$@" 2>&1 | grep -E "acc |murió|sin líneas|Error|error"; }
a configs/q4-dflash2.json --n-max 3
a configs/q4-codemtp.json --n-max 3 --tag hg
a configs/q4-dflash2.json --n-max 7
a configs/q4-codemtp.json --n-max 3 --tag hs --env LLAMA_MTP_HNORM_GLOBAL=0
say "QUEUE_DONE drafters"
