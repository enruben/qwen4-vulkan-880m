#!/usr/bin/env bash
# Atención dispersa QSA: unión de pools por tile en código real a 41K (llama-eval-callback QSA_UNION=1)
# y microbench de FLASH_ATTN_EXT con las formas de QSA (test-backend-ops QWEN4_FA_PERF=1), denso frente a disperso.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
L=../llama.cpp; B=$L/build/bin
M=~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
P=/tmp/claude-1000/s/502247405263/scratchpad/qsa-code-41k.txt
say "build"; cmake --build $L/build --target test-backend-ops llama-eval-callback -j 12 2>&1 | tail -1
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
say "QSA_UNION código 41K"
QSA_UNION=1 $B/llama-eval-callback -m $M -ot per_layer_token_embd=CPU -c 49152 -b 512 -ub 512 -ngl 999 -fa on -f $P --no-warmup > logs/qsa-union.log 2>&1
grep -E 'QSA_UNION|number of input tokens|error' logs/qsa-union.log
for ov in 0 0.5 0.8 0.95; do
  say "FA perf OV=$ov"
  QWEN4_FA_PERF=1 QWEN4_FA_OV=$ov $B/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'FLASH_ATTN_EXT\(' | sed -E 's/hsk=256,hsv=256,nh=2,nr23=\[8,1\],//; s/mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,//'
done
say "FA perf sin ruta dispersa (GGML_VK_FA_SPARSE_DISABLE)"
QWEN4_FA_PERF=1 QWEN4_FA_OV=0.5 GGML_VK_FA_SPARSE_DISABLE=1 $B/test-backend-ops perf -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E 'FLASH_ATTN_EXT\(' | sed -E 's/hsk=256,hsv=256,nh=2,nr23=\[8,1\],//; s/mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,//'
say "QUEUE_DONE qsa"
