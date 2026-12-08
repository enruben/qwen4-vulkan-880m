#!/usr/bin/env bash
# Expertos gate y up: dos MUL_MAT_ID m=512 frente a una m=1024 (gate_up fusionado), n=2048.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target test-backend-ops -j 12 2>&1 | grep -E 'error|Built target test-backend-ops' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 QWEN4_MM_PERF=1 QWEN4_MM_ID=2 QWEN4_MM_ID_MERGE=1
F='s/\x1b\[[0-9;]*m//g; s/,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0//; s/type_b=f32,//; s/n_mats=256,n_used=8,//; s/ +/ /g; s/ us\/run - [0-9.]+ GFLOP\/run - / us /'
for r in 1 2; do say "perf $r"; $B/test-backend-ops perf -o MUL_MAT_ID -b Vulkan0 2>&1 | grep -E "MUL_MAT_ID\(" | sed -E "$F" | cut -c1-110; done
say "QUEUE_DONE mmidmerge"
