#!/usr/bin/env bash
# Indexer vec de decode con las claves f16 por memoria compartida (cargas coalescentes): corrección y perf.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/\x1b\[[0-9;]*m//g; s/ +/ /g'
say "test LIGHTNING_INDEXER (stage)"; $B/test-backend-ops test -o LIGHTNING_INDEXER -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
say "test LIGHTNING_INDEXER (sin stage)"; GGML_VK_LI_VEC_STAGE_DISABLE=1 $B/test-backend-ops test -o LIGHTNING_INDEXER -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
for r in 1 2; do for E in GGML_VK_LI_VEC_STAGE_DISABLE=1 X=1; do
  say "perf $r $E"; env $E QWEN4_IDX_PERF=1 $B/test-backend-ops perf -o LIGHTNING_INDEXER -b Vulkan0 2>&1 | grep -E "LIGHTNING_INDEXER\(" | sed -E "$F" | cut -c1-150
done; done
say "QUEUE_DONE livs"
