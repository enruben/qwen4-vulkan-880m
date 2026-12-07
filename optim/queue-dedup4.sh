#!/usr/bin/env bash
# Expertos de la verificación con n=4 (borrador de 3): dedup actual frente a un despacho por token, solape encadenado real,
# y filas por workgroup de los pipelines dedup (¿el salto de 3 columnas en down es ocupación?).
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto
trap 'systemctl --user start power-profile-auto; say "power-profile-auto arrancado"' EXIT
say "build"; ( set -o pipefail; cd ../llama.cpp && cmake --build build --target test-backend-ops -j 12 2>&1 | tail -1 ) || { say "BUILD FALLÓ"; exit 1; }
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
OUT=logs/dedup4; mkdir -p $OUT
BIN=../llama.cpp/build/bin
say "test (corrección)"
QWEN4_MMV_PERF=1 QWEN4_MMV_OV=1 GGML_VK_MMV_ID_DEDUP_N3_MIN_K=0 LD_LIBRARY_PATH=$BIN $BIN/test-backend-ops test -b Vulkan0 -o MUL_MAT_ID 2>&1 | tail -3 > $OUT/test.txt
run() { local tag=$1; shift; env_ok || say "AVISO: entorno cambiado antes de $tag"; say "perf $tag $*"
    env "$@" QWEN4_MMV_PERF=1 QWEN4_MMV_OV=1 LD_LIBRARY_PATH=$BIN $BIN/test-backend-ops perf -b Vulkan0 -o MUL_MAT_ID 2> $OUT/$tag.err \
        | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^  MUL_MAT' > $OUT/$tag.txt || say "FALLO $tag"; }
for r in 1 2; do
    run best-r$r GGML_VK_MMV_ID_DEDUP_N3_MIN_K=1024
    run all-r$r GGML_VK_MMV_ID_DEDUP_N3_MIN_K=0
    run nodedup-r$r GGML_VK_DISABLE_MMV_ID_DEDUP=1
done
for rm in 1 2 4; do run all-rmid$rm GGML_VK_MMV_ID_DEDUP_N3_MIN_K=0 GGML_VK_MMV_RM_ID=$rm; done
for rm in 1 4; do run all-rmkq$rm GGML_VK_MMV_ID_DEDUP_N3_MIN_K=0 GGML_VK_MMV_RM_KQ=$rm; done
say "QUEUE_DONE dedup4"
