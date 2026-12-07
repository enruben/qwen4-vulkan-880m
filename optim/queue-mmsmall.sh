#!/usr/bin/env bash
# Tile M en el hueco del tile L del shader int8 coopmat: densas q8_0 y expertos MUL_MAT_ID (n=2048). Corrección y perf.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 QWEN4_MM_PERF=1 QWEN4_MM_ID=1
F='s/\x1b\[[0-9;]*m//g; s/,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0//; s/type_b=f32,//; s/ +/ /g'
for V in none all id dense none all; do
  say "small L: $V"
  env QWEN4_CM1_SMALL_L=$V $B/test-backend-ops test -o MUL_MAT -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
  env QWEN4_CM1_SMALL_L=$V $B/test-backend-ops test -o MUL_MAT_ID -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
  env QWEN4_CM1_SMALL_L=$V $B/test-backend-ops perf -o MUL_MAT -b Vulkan0 2>&1 | grep -E "MUL_MAT\(" | sed -E "$F" | cut -c1-110
  env QWEN4_CM1_SMALL_L=$V $B/test-backend-ops perf -o MUL_MAT_ID -b Vulkan0 2>&1 | grep -E "MUL_MAT_ID\(" | sed -E "$F" | cut -c1-140
done
say "QUEUE_DONE mmsmall"
