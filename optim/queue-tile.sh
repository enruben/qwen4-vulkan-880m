#!/usr/bin/env bash
# FA dispersa de prefill con unión por tile (GGML_VK_FA_SPARSE_TILE=T): corrección y microbench frente a T=1.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
systemctl --user stop power-profile-auto
trap 'systemctl --user start power-profile-auto' EXIT
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/hsk=256,hsv=256,nh=2,nr23=\[8,1\],//; s/mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,//; s/,q_head_padding=0,mask_heads=1,mask_padded=0//; s/\x1b\[[0-9;]*m//g'
export GGML_VK_FA_SPARSE_PREFILL=1
for t in 4 8; do
  say "corrección FA TILE=$t"
  GGML_VK_FA_SPARSE_TILE=$t $B/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'n_kv_max=(2051|2048)|tests passed|FAIL' | sed -E "$F" | cut -c1-120 | tail -8
  GGML_VK_FA_SPARSE_TILE=$t QWEN4_FA_OV=0.8 $B/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'tests passed|FAIL' | tail -3
done
for t in 1 4 8; do
  say "FA perf OV=0.8 TILE=$t"
  GGML_VK_FA_SPARSE_TILE=$t QWEN4_FA_PERF=1 QWEN4_FA_NB=512 QWEN4_FA_KV=8192,16384,32768,49152 QWEN4_FA_OV=0.8 \
    $B/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'nb=512' | sed -E "$F" | cut -c1-140
done
say "QUEUE_DONE tile"
