#!/usr/bin/env bash
# GDN de prefill (escaneo): tamaño de subgrupo y carriles por columna del estado. Corrección y perf.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 QWEN4_GDN_PERF=1
F='s/\x1b\[[0-9;]*m//g; s/ +/ /g; s/GATED_DELTA_NET\(type=f32,head_count=32,head_size=128,//; s/,n_seqs=1,v_repeat=2.*\): / /; s/ us\/run - [0-9.]+ GFLOP\/run - / us /'
for V in ${VARS:-64,8}; do
  sg=${V%,*}; ln=${V#*,}
  say "sg $sg lanes $ln"
  QWEN4_GDN_SG=$sg QWEN4_GDN_LANES=$ln $B/test-backend-ops test -o GATED_DELTA_NET -b Vulkan0 2>&1 | grep -E "tests passed|FAIL|qwen4 gdn S_V 128" | head -3
  QWEN4_GDN_SG=$sg QWEN4_GDN_LANES=$ln $B/test-backend-ops perf -o GATED_DELTA_NET -b Vulkan0 2>&1 | grep -E "GATED_DELTA_NET\(" | sed -E "$F" | cut -c1-120
done
say "QUEUE_DONE gdnscan"
