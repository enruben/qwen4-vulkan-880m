#!/usr/bin/env bash
# GDN de prefill: escaneo secuencial frente a la versión por bloques con coopmat (umbral QWEN4_GDN_CM_MIN). Corrección y perf.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 QWEN4_GDN_PERF=1
F='s/\x1b\[[0-9;]*m//g; s/ +/ /g'
for M in 4096 64 4096 64; do
  say "QWEN4_GDN_CM_MIN=$M"
  QWEN4_GDN_CM_MIN=$M $B/test-backend-ops test -o GATED_DELTA_NET -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
  QWEN4_GDN_CM_MIN=$M $B/test-backend-ops perf -o GATED_DELTA_NET -b Vulkan0 2>&1 | grep -E "GATED_DELTA_NET\(" | sed -E "$F" | cut -c1-200
done
say "QUEUE_DONE gdn"
