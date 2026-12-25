#!/usr/bin/env bash
# kld2, parte C: estado nativo sin la ruta int8 (GGML_VK_DISABLE_INTEGER_DOT_PRODUCT) y su recorrido.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
PY="../.venv/bin/python -I"; H=$PWD/handoff/kld2
say "lock tomado; disco $(df -BG --output=avail . | tail -1)"
QWEN4_MM_TRACE=1 $PY kld2.py states configs/q4-best-hq4-noint8.json noint8 --docs=q2k,q4k,q8k,q16k 2>&1 | grep -v Warning
grep -o 'matmul_[a-z0-9_]*' logs/q4-best-hq4-noint8-kld2.server.log | sort | uniq -c | sort -rn | head -8
$PY kld2.py walk configs/q4-best-hq4.json $H/walk-noint8.json "noint8=$H/states/{doc}-noint8.bin" 2>&1 | grep -v Warning
say "QUEUE_DONE kld2c"
