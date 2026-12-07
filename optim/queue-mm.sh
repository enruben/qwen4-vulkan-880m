#!/usr/bin/env bash
# Matmul densa de prefill (q8_0, n=2048): ruta actual y variantes (sin coopmat, sin int dot, f16 como techo del kernel).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/\x1b\[[0-9;]*m//g; s/,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,weights=0,scale_gran=0,scale_view=0//'
run() { local tag=$1; shift; say "perf $tag"; env "$@" QWEN4_MM_PERF=1 QWEN4_MM_TRACE=1 $B/test-backend-ops perf -o MUL_MAT -b Vulkan0 2>&1 | grep -E "MUL_MAT|qwen4 mm" | sed -E "$F" | cut -c1-200; }
run default QWEN4_MM_F16=1
run nocoopmat GGML_VK_DISABLE_COOPMAT=1
run nointdot GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1
run default2
say "QUEUE_DONE mm"
