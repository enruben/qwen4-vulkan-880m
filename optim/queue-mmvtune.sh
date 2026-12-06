#!/usr/bin/env bash
# Barrido de los kernels mat-vec de Vulkan en la 880M (filas por workgroup, subgrupo, workgroup, mmvq) con las formas reales
# de Qwen4 (QWEN4_MMV_PERF en test-backend-ops perf). Una variable por variante; control "base" intercalado. 2 rondas.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
trap 'kill $TELE; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
OUT=logs/mmvtune; mkdir -p $OUT
BIN=../llama.cpp/build/bin
run() {  # run <tag> [VAR=valor]
    local tag=$1; shift
    env_ok || say "AVISO: entorno cambiado antes de $tag"
    say "perf $tag $*"
    env "$@" QWEN4_MMV_PERF=1 LD_LIBRARY_PATH=$BIN $BIN/test-backend-ops perf -b Vulkan0 2> $OUT/$tag.err \
        | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^  MUL_MAT' > $OUT/$tag.txt || say "FALLO $tag (ver $OUT/$tag.err)"
}
VARIANTS=(
  "rmkq1 GGML_VK_MMV_RM_KQ=1" "rmkq4 GGML_VK_MMV_RM_KQ=4"
  "rmstdq2 GGML_VK_MMV_RM_STDQ=2" "rmstdq4 GGML_VK_MMV_RM_STDQ=4"
  "rmstdqi2 GGML_VK_MMV_RM_STDQ_INT=2" "rmstdqi4 GGML_VK_MMV_RM_STDQ_INT=4"
  "rmkqi2 GGML_VK_MMV_RM_KQ_INT=2" "rmkqi4 GGML_VK_MMV_RM_KQ_INT=4"
  "rmid1 GGML_VK_MMV_RM_ID=1" "rmid2 GGML_VK_MMV_RM_ID=2" "rmid8 GGML_VK_MMV_RM_ID=8"
  "sg32 GGML_VK_MMV_SG=32" "wglarge GGML_VK_MMV_WG=large" "wgauto GGML_VK_MMV_WG=auto"
  "forcemmvq GGML_VK_FORCE_MMVQ=1" "nommvq GGML_VK_DISABLE_MMVQ=1"
)
for r in 1 2; do
    i=0
    run base-r$r-$i
    for v in "${VARIANTS[@]}"; do
        set -- $v
        run "$1-r$r" "${@:2}"
        i=$((i+1)); (( i % 4 == 0 )) && run base-r$r-$i
    done
done
say "QUEUE_DONE mmvtune"
