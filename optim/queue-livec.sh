#!/usr/bin/env bash
# Indexer de pocos tokens (lightning_indexer_vec.comp): build, corrección, microbench con y sin GGML_VK_LI_VEC_DISABLE.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
say "corrección LIGHTNING_INDEXER"
$B/test-backend-ops test -o LIGHTNING_INDEXER -b Vulkan0 2>&1 | grep -E 'cells=|nh=4,kv=1088,nb=[1-4],|nh=8,kv=333|tests passed|FAIL' | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-110 | tail -20
for d in 1 0; do
  say "perf indexer LI_VEC_DISABLE=$d"
  if [ $d = 1 ]; then export GGML_VK_LI_VEC_DISABLE=1; else unset GGML_VK_LI_VEC_DISABLE; fi
  QWEN4_IDX_PERF=1 $B/test-backend-ops perf -b Vulkan0 2>&1 | grep -E 'us/run' | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-130
done
say "QUEUE_DONE livec"
