#!/usr/bin/env bash
# Anomalía q5_K down n=3: dedup de expertos frente a un despacho por token, con solape controlado (0/4/8 de 8 con el token 0).
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto
trap 'systemctl --user start power-profile-auto; say "power-profile-auto arrancado"' EXIT
say "build"; ( set -o pipefail; cd ../llama.cpp && cmake --build build --target test-backend-ops llama-server -j 12 2>&1 | tail -1 ) || { say "BUILD FALLÓ"; exit 1; }
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
OUT=logs/dedupov; mkdir -p $OUT
BIN=../llama.cpp/build/bin
run() { local tag=$1; shift; env_ok || say "AVISO: entorno cambiado antes de $tag"; say "perf $tag $*"
    env "$@" QWEN4_MMV_PERF=1 QWEN4_MMV_OV=1 LD_LIBRARY_PATH=$BIN $BIN/test-backend-ops perf -b Vulkan0 -o MUL_MAT_ID 2> $OUT/$tag.err \
        | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^  MUL_MAT' > $OUT/$tag.txt || say "FALLO $tag"; }
for r in 1 2; do run base-r$r; run nodedup-r$r GGML_VK_DISABLE_MMV_ID_DEDUP=1; done
run base-r3
say "QUEUE_DONE dedupov"
