#!/usr/bin/env bash
# BK_STEP del shader int8 coopmat (densa 2 en vez de 4, expertos 4 en vez de 2): corrección y perf a n=2048.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build ${TAG:-}"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 QWEN4_MM_PERF=1 QWEN4_MM_ID=1
F='s/\x1b\[[0-9;]*m//g; s/,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0//; s/,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0//; s/type_b=f32,//; s/n_mats=256,n_used=8,//; s/ +/ /g; s/ us\/run - [0-9.]+ GFLOP\/run - / us /'
for r in 1 2; do
  say "round $r"
  [ $r = 1 ] && $B/test-backend-ops test -o MUL_MAT -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -3
  [ $r = 1 ] && $B/test-backend-ops test -o MUL_MAT_ID -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -3
  $B/test-backend-ops perf -o MUL_MAT -b Vulkan0 2>&1 | grep -E "MUL_MAT\(" | sed -E "$F" | cut -c1-110
  $B/test-backend-ops perf -o MUL_MAT_ID -b Vulkan0 2>&1 | grep -E "MUL_MAT_ID\(" | sed -E "$F" | cut -c1-110
done
say "QUEUE_DONE bkstep"
