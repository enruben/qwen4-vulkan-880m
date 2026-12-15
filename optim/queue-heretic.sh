#!/usr/bin/env bash
# darrellbest Qwen4-35B-A3B-Heretic Q4_K_M con la pila optimizada (best hq4) frente al control unsloth UD-Q4_K_XL.
# 1) KLD del motor parcheado frente a upstream sobre Heretic (cordura de kernels con hc_* en BF16, ple_conv1d BF16).
# 2) Aceptación (acc_pos n5): control, Heretic+CodeMTP, Heretic+MTP propia (hnorm global y por flujo).
# 3) Bench ABBA control / Heretic (mejor borrador) + una ronda de upstream sobre Heretic.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
env_ok || say "AVISO: entorno no válido al empezar"
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT

H=~/Documentos/qwen4-heretic; K=~/.cache/qwen4-kld
HM=$H/models/Qwen4-35B-A3B-Heretic-Q4_K_M.gguf
BEST_ENV="$(python3 -c "import json; c=json.load(open('best-config.json')); print(' '.join(f'{k}={v}' for k,v in c['env'].items() if k!='LD_LIBRARY_PATH'))")"
A=(-m $HM -ot per_layer_token_embd=CPU -ngl 999 -fa on -c 2048 -b 2048 -ub 2048 --chunks 20 -f $K/wiki.test.raw)
say "build llama-perplexity upstream"
( cd ../llama.cpp-ref && nice cmake --build build --target llama-perplexity -j 10 2>&1 | grep -E "error|Built target llama-perplexity$" )
say "kld base: upstream a274a39 sobre Heretic"
env LD_LIBRARY_PATH=../llama.cpp-ref/build/bin ../llama.cpp-ref/build/bin/llama-perplexity "${A[@]}" --kl-divergence-base $H/base-upstream.kld > logs/kld-he-upstream.log 2>&1
grep -E "Final estimate|error|failed" logs/kld-he-upstream.log | head -3
say "kld parcheado (env best) frente a upstream"
env LD_LIBRARY_PATH=../llama.cpp/build/bin $BEST_ENV ../llama.cpp/build/bin/llama-perplexity "${A[@]}" --kl-divergence-base $H/base-upstream.kld --kl-divergence > logs/kld-he-patched.log 2>&1
grep -E "Mean PPL|Mean KLD|Same top p|99.9%  Δp|error|failed" logs/kld-he-patched.log | head -8

a() { say "acc $1 ($2) $3"; python3 acc_pos.py configs/$1.json --n-max 5 --tag $2 $3 2>&1 | tail -1; python3 -c "
import json; r=[json.loads(l) for l in open('logs/acc_pos.jsonl')][-1]
print(r['name'], 'acc', r['acc_rate'], 'tok/paso', r['tok_per_step'], 'pos', [round(x,3) for x in r['pos']])"; }
a q4-best-hq4 he-ctl; a he-best he-r1; a he-own he-r1; a he-own he-r1-hnorm0 "--env LLAMA_MTP_HNORM_GLOBAL=0"
say "ACC_DONE"

# El mejor borrador de Heretic por tok/paso pasa al bench.
read -r HE HEENV < <(python3 -c "
import json
r=[json.loads(l) for l in open('logs/acc_pos.jsonl')][-3:]
best=max(r, key=lambda x: x['tok_per_step'])
print(best['name'][4:].rsplit('-n5-',1)[0], 'LLAMA_MTP_HNORM_GLOBAL=0' if best['name'].endswith('hnorm0') else '-')")
if [ "$HEENV" != "-" ]; then
  python3 -c "import json; c=json.load(open('configs/$HE.json')); c['name']='$HE-h0'; c['env']['LLAMA_MTP_HNORM_GLOBAL']='0'; json.dump(c, open('configs/$HE-h0.json','w'), indent=4)"
  HE=$HE-h0
fi
say "Heretic al bench: $HE"

b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps ${2:-6} --agent 32768,49152 --edit 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error' ; }
for c in q4-best-hq4 $HE $HE q4-best-hq4; do b $c; done
b he-upstream 3
say "QUEUE_DONE heretic"
