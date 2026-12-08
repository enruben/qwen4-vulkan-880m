#!/usr/bin/env bash
# MUL_MAT_ID + MUL (pesos del router) en el epílogo del shader int8 de prefill: corrección y perf (fusionado / sin fusión).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/\x1b\[[0-9;]*m//g; s/,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0//; s/type_b=f32,//; s/n_mats=256,n_used=8,//; s/ +/ /g; s/ us\/run - [0-9.]+ GFLOP\/run - / us /'
say "test MUL_MAT_ID_FUSION + MUL_MAT_ID (suite)"
$B/test-backend-ops test -o MUL_MAT_ID_FUSION -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
$B/test-backend-ops test -o MUL_MAT_ID -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
say "test formas Qwen4"; QWEN4_MM_PERF=1 QWEN4_MM_ID=2 $B/test-backend-ops test -o MUL_MAT_ID_FUSION -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
for r in 1 2; do for E in GGML_VK_DISABLE_MMID_MUL_MMQ=1 X=1; do
  say "perf $r $E"; env $E QWEN4_MM_PERF=1 QWEN4_MM_ID=2 $B/test-backend-ops perf -o MUL_MAT_ID_FUSION -b Vulkan0 2>&1 | grep -E "MUL_MAT_ID_FUSION\(" | sed -E "$F" | cut -c1-140
done; done
say "QUEUE_DONE mmidmul"
