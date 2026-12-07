#!/usr/bin/env bash
# FA dispersa de prefill con unión de 4/8 tokens en el shader flip (GGML_VK_FA_SPARSE_FLIP=1): corrección y microbench frente a T=2 (cm1).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/hsk=256,hsv=256,nh=2,nr23=\[8,1\],//; s/mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,//; s/,q_head_padding=0,mask_heads=1,mask_padded=0//; s/\x1b\[[0-9;]*m//g'
export GGML_VK_FA_SPARSE_PREFILL=1
for t in 2 4 8; do
  say "corrección FA flip TILE=$t"
  GGML_VK_FA_SPARSE_FLIP=1 GGML_VK_FA_SPARSE_TILE=$t $B/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E "sparse FA tile|tests passed|FAIL" | sort -u | tail -6
  GGML_VK_FA_SPARSE_FLIP=1 GGML_VK_FA_SPARSE_TILE=$t QWEN4_FA_OV=0.8 $B/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'tests passed|FAIL' | sort -u | tail -4
done
for cfg in "2 0" "4 1" "8 1" "2 0"; do
  set -- $cfg
  say "FA perf OV=0.8 TILE=$1 FLIP=$2"
  env $([ $2 = 1 ] && echo GGML_VK_FA_SPARSE_FLIP=1) GGML_VK_FA_SPARSE_TILE=$1 QWEN4_FA_PERF=1 QWEN4_FA_NB=512 QWEN4_FA_KV=16384,32768,49152 QWEN4_FA_OV=0.8 \
    $B/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E "nb=512|sparse FA tile" | sed -E "$F" | cut -c1-140
done
say "QUEUE_DONE sflip"
