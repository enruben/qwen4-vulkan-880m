#!/usr/bin/env bash
# Densas m=4096 k=2048 y m=2048 k=512 en q8_0, q4_K, q5_K, q6_K, q4_0: coste de decuantizar frente a MUL_MAT_ID.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target test-backend-ops -j 12 2>&1 | grep -E 'error|Built target test-backend-ops' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 QWEN4_MM_PERF=1 QWEN4_MM_KQ=1
F='s/\x1b\[[0-9;]*m//g; s/,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0//; s/type_b=f32,//; s/n_mats=256,n_used=8,//; s/ +/ /g; s/ us\/run - [0-9.]+ GFLOP\/run - / us /'
for r in 1 2; do say "perf $r"; $B/test-backend-ops perf -o MUL_MAT -b Vulkan0 2>&1 | grep -E "MUL_MAT\(" | sed -E "$F" | cut -c1-110; done
say "QUEUE_DONE mmkq"
