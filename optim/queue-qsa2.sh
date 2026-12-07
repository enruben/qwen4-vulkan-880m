#!/usr/bin/env bash
# Prefill disperso (GGML_VK_FA_SPARSE_PREFILL=1): corrección y microbench; unión real de pools (QSA_UNION) en código a 41K.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
M=~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
P=/tmp/claude-1000/s/502247405263/scratchpad/qsa-code-41k.txt
say "build"; cmake --build $L/build --target llama-server test-backend-ops llama-eval-callback -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
F='s/hsk=256,hsv=256,nh=2,nr23=\[8,1\],//; s/mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,//; s/,q_head_padding=0,mask_heads=1,mask_padded=0//; s/\x1b\[[0-9;]*m//g'
say "corrección FA (con y sin SPARSE_PREFILL)"
for e in 0 1; do
  if [ $e = 1 ]; then export GGML_VK_FA_SPARSE_PREFILL=1; fi
  $B/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'n_kv_max=(2051|2048|512|768|2304)' | sed -E "$F" | cut -c1-110
  $B/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'tests passed|FAIL' | tail -3
done
unset GGML_VK_FA_SPARSE_PREFILL
for ov in 0 0.8; do
  for e in 0 1; do
    say "FA perf OV=$ov SPARSE_PREFILL=$e"
    if [ $e = 1 ]; then export GGML_VK_FA_SPARSE_PREFILL=1; else unset GGML_VK_FA_SPARSE_PREFILL; fi
    QWEN4_FA_PERF=1 QWEN4_FA_OV=$ov $B/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'nb=512' | sed -E "$F" | cut -c1-140
  done
done
unset GGML_VK_FA_SPARSE_PREFILL
say "QSA_UNION código 41K"
QSA_UNION=1 $B/llama-eval-callback -m $M -ot per_layer_token_embd=CPU -c 49152 -b 49152 -ub 512 -ngl 999 -fa on -f $P > logs/qsa-union.log 2>&1
grep -E 'QSA_UNION|number of input tokens|error' logs/qsa-union.log
say "QUEUE_DONE qsa2"
