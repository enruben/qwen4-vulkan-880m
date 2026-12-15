#!/usr/bin/env bash
# q4-flmlike (expertos Q4_K + Q8_0) frente a q4-best-hq4: ABBA con 6 reps, después KLD frente a base-f32 (UD-Q4_K_XL).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto' EXIT
for c in q4-best-hq4 q4-flmlike q4-flmlike q4-best-hq4; do
  env_ok || { say "ABORTO: entorno"; exit 1; }
  say "bench $c"; python3 bench_llama.py run configs/$c.json --reps 6 --long 49152 2>&1 | grep -E '^[0-9:]+ (healthy|dec_|pp_)|entorno|Error|error'
done
L=../llama.cpp/build/bin; K=~/.cache/qwen4-kld
BEST_ENV="$(python3 -c "import json; c=json.load(open('best-config.json')); print(' '.join(f'{k}={v}' for k,v in c['env'].items() if k!='LD_LIBRARY_PATH'))")"
say "kld flmlike frente a base-f32 (UD-Q4_K_XL)"
env LD_LIBRARY_PATH=$L $BEST_ENV $L/llama-perplexity -m ~/.lmstudio/models/qwen4-test/Qwen4-35B-A3B-flmlike-Q4Kexp-Q8.gguf -ot per_layer_token_embd=CPU -ngl 999 -fa on -c 2048 -b 2048 -ub 2048 --chunks 20 -f $K/wiki.test.raw --kl-divergence-base $K/base-f32.kld --kl-divergence > logs/kld-flmlike.log 2>&1
grep -E "Mean PPL|Mean KLD|Same top p|RMS Δp|99.9%  Δp|99.0%  Δp|error|failed" logs/kld-flmlike.log | head -10
say "QUEUE_DONE flmlike-abba"
