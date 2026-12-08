#!/usr/bin/env bash
# GLU (SwiGLU de expertos) + MUL_MAT_ID: corrección y perf (fusionado / sin fusión).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)$' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/\x1b\[[0-9;]*m//g; s/ +/ /g; s/ us\/run - [0-9.]+ GFLOP\/run - / us /'
say "test GLU_MMID (fusionado)"; QWEN4_MM_PERF=1 QWEN4_GLUMMID=1 $B/test-backend-ops test -o GLU_MMID -b Vulkan0 2>&1 | grep -E "GLU_MMID|tests passed|FAIL" | sed -E "$F" | head -12
say "test GLU_MMID (sin fusión)"; GGML_VK_DISABLE_GLU_MMID=1 QWEN4_MM_PERF=1 QWEN4_GLUMMID=1 $B/test-backend-ops test -o GLU_MMID -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -3
say "suite GLU, MUL_MAT_ID, MUL_MAT_ID_FUSION"
for o in GLU MUL_MAT_ID MUL_MAT_ID_FUSION; do $B/test-backend-ops test -o $o -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -2; done
for r in 1 2; do for E in GGML_VK_DISABLE_GLU_MMID=1 X=1; do
  say "perf $r $E"; env $E QWEN4_MM_PERF=1 QWEN4_GLUMMID=1 $B/test-backend-ops perf -o GLU_MMID -b Vulkan0 2>&1 | grep -E "GLU_MMID\(" | grep "n=2048" | sed -E "$F" | cut -c1-140
done; done
say "QUEUE_DONE glummid"
