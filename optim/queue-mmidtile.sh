#!/usr/bin/env bash
# Barrido del tile int8 de MUL_MAT_ID (expertos q4_K/q5_K/q6_K, 256 exp, 8 usados, n=2048): corrección y perf.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 QWEN4_MM_PERF=1 QWEN4_MM_ID=2 QWEN4_MM_TRACE=1
F='s/\x1b\[[0-9;]*m//g; s/,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0//; s/type_b=f32,//; s/n_mats=256,n_used=8,//; s/ +/ /g; s/ us\/run - [0-9.]+ GFLOP\/run - / us /'
for T in ${TILES:-default}; do
  if [ $T = default ]; then E=(); else E=(QWEN4_MMQID_TILE=$T); fi
  say "tile $T"
  env "${E[@]}" $B/test-backend-ops test -o MUL_MAT_ID -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
  env "${E[@]}" $B/test-backend-ops perf -o MUL_MAT_ID -b Vulkan0 2>&1 | grep -E "MUL_MAT_ID\(|qwen4 mm_id" | sed -E "$F" | cut -c1-130
done
say "QUEUE_DONE mmidtile"
