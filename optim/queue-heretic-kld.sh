#!/usr/bin/env bash
# KLD del motor parcheado (env best) frente a upstream a274a39 sobre Heretic Q4_K_M: cordura de kernels con hc_* BF16.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
H=~/Documentos/qwen4-heretic; K=~/.cache/qwen4-kld; R=../llama.cpp-ref/build-ppl/bin
HM=$H/models/Qwen4-35B-A3B-Heretic-Q4_K_M.gguf
BEST_ENV="$(python3 -c "import json; c=json.load(open('best-config.json')); print(' '.join(f'{k}={v}' for k,v in c['env'].items() if k!='LD_LIBRARY_PATH'))")"
A=(-m $HM -ot per_layer_token_embd=CPU -ngl 999 -fa on -c 2048 -b 2048 -ub 2048 --chunks 20 -f $K/wiki.test.raw)
say "kld base: upstream a274a39 sobre Heretic"
env LD_LIBRARY_PATH=$R $R/llama-perplexity "${A[@]}" --kl-divergence-base $H/base-upstream.kld > logs/kld-he-upstream.log 2>&1
grep -E "Final estimate|error|failed" logs/kld-he-upstream.log | head -3
say "kld parcheado (env best) frente a upstream"
env LD_LIBRARY_PATH=../llama.cpp/build/bin $BEST_ENV ../llama.cpp/build/bin/llama-perplexity "${A[@]}" --kl-divergence-base $H/base-upstream.kld --kl-divergence > logs/kld-he-patched.log 2>&1
grep -E "Mean PPL|Mean KLD|Same top p|99.9%  Δp|error|failed" logs/kld-he-patched.log | head -8
say "QUEUE_DONE heretic-kld"
