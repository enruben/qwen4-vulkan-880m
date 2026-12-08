#!/usr/bin/env bash
# MUL_MAT (puerta hc, q8_0) + DSV4_HC_PRE en el epílogo int8: corrección y perf (fusionado / sin fusión).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/\x1b\[[0-9;]*m//g; s/ +/ /g; s/ us\/run - [0-9.]+ GFLOP\/run - / us /'
say "test HC_GATE_PRE (fusionado)"; QWEN4_MM_PERF=1 QWEN4_HCPRE=1 $B/test-backend-ops test -o HC_GATE_PRE -b Vulkan0 2>&1 | grep -E "HC_GATE_PRE|tests passed|FAIL" | sed -E "$F" | head -12
say "test HC_GATE_PRE (sin fusión)"; GGML_VK_DISABLE_HC_PRE_MM=1 QWEN4_MM_PERF=1 QWEN4_HCPRE=1 $B/test-backend-ops test -o HC_GATE_PRE -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
say "test DSV4_HC_PRE y MUL_MAT (suite)"
$B/test-backend-ops test -o DSV4_HC_PRE -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -3
$B/test-backend-ops test -o MUL_MAT -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -3
for r in 1 2; do for E in GGML_VK_DISABLE_HC_PRE_MM=1 X=1; do
  say "perf $r $E"; env $E QWEN4_MM_PERF=1 QWEN4_HCPRE=1 $B/test-backend-ops perf -o HC_GATE_PRE -b Vulkan0 2>&1 | grep -E "HC_GATE_PRE\(" | sed -E "$F" | cut -c1-120
done; done
say "QUEUE_DONE hcpre"
