#!/usr/bin/env bash
# Barrido del tile L del shader int8 coopmat (q8_0 MUL_MAT, n=2048): corrección contra CPU y perf.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 QWEN4_MM_PERF=1
F='s/\x1b\[[0-9;]*m//g; s/,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0//; s/MUL_MAT\(type_a=q8_0,type_b=f32,//'
for T in ${TILES:-default}; do
  if [ $T = default ]; then E=(); else E=(QWEN4_MMQ_L=$T); fi
  say "tile $T"
  env "${E[@]}" $B/test-backend-ops test -o MUL_MAT -b Vulkan0 2>&1 | grep -E "tests passed|FAIL|qwen4 mmq" | head -5
  env "${E[@]}" $B/test-backend-ops perf -o MUL_MAT -b Vulkan0 2>&1 | grep -E "MUL_MAT" | sed -E "$F" | cut -c1-120
done
say "QUEUE_DONE mmtile"
