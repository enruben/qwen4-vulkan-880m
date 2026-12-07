#!/usr/bin/env bash
# 1) ¿El umbral de 49K es la RAM caliente? (thermal.py). 2) Prefill disperso híbrido: barrido de KV en microbench.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
say "térmico: dd3k, prompt de 52K"
COOL_C=58 python3 thermal.py configs/q4-cmtp2-pf35-lazy-dd3k.json 52000 2>&1 | grep -vE '^\s*$'
say "build (umbral de KV para SPARSE_PREFILL)"
cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/hsk=256,hsv=256,nh=2,nr23=\[8,1\],//; s/mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,//; s/,q_head_padding=0,mask_heads=1,mask_padded=0//; s/\x1b\[[0-9;]*m//g'
say "corrección FA con SPARSE_PREFILL=1"
GGML_VK_FA_SPARSE_PREFILL=1 $B/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'tests passed|FAIL' | tail -3
for ov in 0 0.8; do
  for e in 0 1; do
    say "FA perf barrido KV OV=$ov SPARSE_PREFILL=$e"
    if [ $e = 1 ]; then export GGML_VK_FA_SPARSE_PREFILL=1; else unset GGML_VK_FA_SPARSE_PREFILL; fi
    QWEN4_FA_PERF=1 QWEN4_FA_NB=512 QWEN4_FA_KV=4608,6144,8192,12288,16384,24576,32768 QWEN4_FA_OV=$ov \
      $B/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'nb=512' | sed -E "$F" | cut -c1-140
  done
done
say "QUEUE_DONE thermal"
