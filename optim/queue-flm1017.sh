#!/usr/bin/env bash
# FLM 1.0.16 frente a 1.0.17 (flm1017.py). PLAN="alone:16 17 17 16|prof:16 17 17na|both:16 17 17 16"
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
OUT=${OUT:-logs/flm1017}; mkdir -p "$OUT"
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null 9>&- & TELE=$!
./mem-guard.sh 9>&- & GUARD=$!; bash ./memwatch.sh > "$OUT/memwatch-$(date +%H%M).csv" 2>/dev/null 9>&- & MW=$!
trap 'podman stop -t 5 flm1017 >/dev/null 2>&1; kill $TELE $GUARD $MW 2>/dev/null; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
IFS='|' read -ra SEGS <<< "${PLAN:-alone:16 17 17 16|prof:16 17 17na|both:16 17 17 16}"
for seg in "${SEGS[@]}"; do
  env_ok || { say "ABORTO: entorno"; exit 1; }
  COOL_PHASE_C=${COOL_PHASE_C:-58} ../.venv/bin/python -I flm1017.py "${seg%%:*}" "$OUT" "${seg#*:}" 9>&- || { say "ERROR en $seg"; exit 1; }
done
say "QUEUE_DONE flm1017"
