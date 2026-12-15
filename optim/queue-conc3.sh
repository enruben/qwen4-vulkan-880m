#!/usr/bin/env bash
# Fase 2b: como queue-conc.sh, con FLM en todos los núcleos (FLM_CPUS=0-19).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'podman stop -t 5 flm-conc >/dev/null 2>&1; kill $TELE $GUARD; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
i=0
for m in npu npu; do
  i=$((i+1)); env_ok || { say "ABORTO: entorno"; exit 1; }
  say "conc $m ($i) FLM_CPUS=0-19"; FLM_CPUS=0-19 /tmp/claude-1000/s/545556973280/scratchpad/venv/bin/python -I conc.py $m configs/q4-flmlike-c32-z5.json handoff/prompt8k.txt logs/conc3-$m-$i.json 2>&1 | tail -3
  timeout 30 tail -f /dev/null
done
say "QUEUE_DONE conc"
