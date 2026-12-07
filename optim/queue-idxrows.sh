#!/usr/bin/env bash
# Indexer QSA por filas (LLAMA_QSA_INDEXER_ROWS=1): build, corrección, microbench y A/B de decode a 40K y 53K (cliff.py).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto' EXIT
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
say "corrección LIGHTNING_INDEXER"
$B/test-backend-ops test -o LIGHTNING_INDEXER -b Vulkan0 2>&1 | grep -E 'cells=|tests passed|FAIL' | sed 's/\x1b\[[0-9;]*m//g' | tail -8
say "perf indexer"
QWEN4_IDX_PERF=1 $B/test-backend-ops perf -b Vulkan0 2>&1 | grep -E 'us/run' | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-130
say "equiv idxrows"; python3 equiv_q4.py configs/q4-dd3k-idxrows.json logs/eq-idxrows.json logs/eq-dd3k.json 2>&1 | tail -5
for c in q4-cmtp2-pf35-lazy-dd3k q4-dd3k-idxrows q4-cmtp2-pf35-lazy-dd3k q4-dd3k-idxrows; do
  say "cliff $c"; COOL_C=60 python3 cliff.py configs/$c.json 47400,62900 2>&1 | grep -E 'largo|corto|rror'
done
say "QUEUE_DONE idxrows"
