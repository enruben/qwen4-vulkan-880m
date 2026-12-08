#!/usr/bin/env bash
# GDN de prefill (escaneo) con una pasada con tres reducciones independientes: corrección completa y perf.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/\x1b\[[0-9;]*m//g; s/ +/ /g; s/GATED_DELTA_NET\(type=f32,head_count=32,head_size=128,//; s/,n_seqs=1,v_repeat=2.*\): / /'
say "test GATED_DELTA_NET (todo)"; $B/test-backend-ops test -o GATED_DELTA_NET -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
for r in 1 2 3; do
  say "perf $r"; QWEN4_GDN_PERF=1 $B/test-backend-ops perf -o GATED_DELTA_NET -b Vulkan0 2>&1 | grep -E "GATED_DELTA_NET\(" | sed -E "$F" | cut -c1-120
done
say "QUEUE_DONE gdn1p"
