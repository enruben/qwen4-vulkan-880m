#!/usr/bin/env bash
# A/B prefill disperso: dd3k frente a dd3k + GGML_VK_FA_SPARSE_PREFILL=1, bench agéntico 32K y 48K + pp/dec 16K; luego el
# perfil del umbral de 49K (queue-decprof3.sh) y la unión real de pools.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
(
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
say "equiv spf frente a dd3k"; python3 equiv_q4.py configs/q4-dd3k-spf.json logs/eq-spf.json logs/eq-dd3k.json 2>&1 | tail -5
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 3 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error' ; }
for c in q4-cmtp2-pf35-lazy-dd3k q4-dd3k-spf q4-cmtp2-pf35-lazy-dd3k q4-dd3k-spf; do b $c; done
say "A/B hecho"
)
./queue-decprof3.sh
(
exec 9>/tmp/inkling-hillclimb.lock; flock 9
B=../llama.cpp/build/bin; export LD_LIBRARY_PATH=$B GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
say "QSA_UNION código 41K"
QSA_UNION=1 $B/llama-eval-callback -m ~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ot per_layer_token_embd=CPU -c 49152 -b 49152 -ub 512 -ngl 999 -fa on -f /tmp/claude-1000/s/502247405263/scratchpad/qsa-code-41k.txt > logs/qsa-union.log 2>&1
grep -E 'QSA_UNION|number of input tokens|error' logs/qsa-union.log
)
say "QUEUE_DONE spf"
