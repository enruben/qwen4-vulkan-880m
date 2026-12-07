#!/usr/bin/env bash
# Expertos de la verificación por lista compacta (mmv_id_compact.comp) frente al best (dedup gate/up + down por token).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
say "build"; ( set -o pipefail; cd ../llama.cpp && cmake --build build --target test-backend-ops llama-server -j 12 2>&1 | tail -1 ) || { say "BUILD FALLÓ"; exit 1; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
BIN=../llama.cpp/build/bin; OUT=logs/list; mkdir -p $OUT
say "test-backend-ops (n=2..4, fusión, skip, offset)"
QWEN4_PERF_AS_TEST=1 QWEN4_MMV_PERF=1 QWEN4_MMV_OV=1 LD_LIBRARY_PATH=$BIN $BIN/test-backend-ops test -b Vulkan0 2>&1 | grep -E 'FAIL|tests passed' | tail -3
LD_LIBRARY_PATH=$BIN $BIN/test-backend-ops test -b Vulkan0 -o MUL_MAT_ID 2>&1 | grep -E 'FAIL|tests passed' | tail -3
mb() { local tag=$1; shift; say "perf $tag"; env "$@" QWEN4_MMV_PERF=1 QWEN4_MMV_OV=1 LD_LIBRARY_PATH=$BIN $BIN/test-backend-ops perf -b Vulkan0 -o MUL_MAT_ID 2> $OUT/$tag.err \
        | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^  MUL_MAT' > $OUT/$tag.txt || say "FALLO $tag"; }
for r in 1 2; do mb best-r$r GGML_VK_MMV_ID_DEDUP_N3_MIN_K=1024 GGML_VK_DISABLE_MMV_ID_LIST=1; mb list-r$r GGML_VK_MMV_ID_DEDUP_N3_MIN_K=1024; done
say "equiv list frente a lippoff"; python3 equiv_q4.py configs/q4-best-list.json logs/eq-list.json logs/eq-lippoff.json 2>&1 | tail -5
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 3 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error' ; }
for c in q4-best-listoff q4-best-list q4-best-listoff q4-best-list; do b $c; done
say "QUEUE_DONE list"
