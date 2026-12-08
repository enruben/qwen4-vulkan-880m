#!/usr/bin/env bash
# KLD de la conv de la PLE (palanca #2): base en f32 total (GGML_VK_DISABLE_F16=1), ruta vieja, ruta nueva y suelo de ruido.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
L=../llama.cpp/build/bin; K=~/.cache/qwen4-kld
M=~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
BEST_ENV="$(python3 -c "import json; c=json.load(open('best-config.json')); print(' '.join(f'{k}={v}' for k,v in c['env'].items() if k!='LD_LIBRARY_PATH'))")"
A=(-m $M -ot per_layer_token_embd=CPU -ngl 999 -fa on -c 2048 -b 2048 -ub 2048 --chunks 20 -f $K/wiki.test.raw)
run() { local tag=$1 extra=$2; shift 2; say "kld $tag"; env LD_LIBRARY_PATH=$L $BEST_ENV $extra $L/llama-perplexity "${A[@]}" "$@" > logs/kld-$tag.log 2>&1; grep -E "Mean PPL|Mean KLD|Same top p|RMS Δp|Mean    Δp|99.9%  Δp|0.1%   Δp|Final estimate|error|failed" logs/kld-$tag.log | head -12; }
run base GGML_VK_DISABLE_F16=1 --kl-divergence-base $K/base-f32.kld
run noise GGML_VK_DISABLE_F16=1 --kl-divergence-base $K/base-f32.kld --kl-divergence
run old "" --kl-divergence-base $K/base-f32.kld --kl-divergence
run new LLAMA_PLE_CONV_SSM=1 --kl-divergence-base $K/base-f32.kld --kl-divergence
say "QUEUE_DONE kld"
