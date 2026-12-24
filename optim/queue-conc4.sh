#!/usr/bin/env bash
# Fase 2c: el best UD-Q4_K_XL (CTX 32K) junto a FLM; memwatch para el mínimo de memoria libre.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!; bash ./memwatch.sh > logs/memwatch-conc4.csv 2>/dev/null & MW=$!
trap 'podman stop -t 5 flm-conc >/dev/null 2>&1; kill $TELE $GUARD $MW; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
i=0
for m in npu llama; do
  i=$((i+1)); env_ok || { say "ABORTO: entorno"; exit 1; }
  say "conc $m ($i) FLM_CPUS=0-19"; FLM_CPUS=0-19 /tmp/claude-1000/s/545556973280/scratchpad/venv/bin/python -I conc.py $m configs/q4-best-c32-z5.json handoff/prompt8k.txt logs/conc4-$m-$i.json 2>&1 | tail -3
  timeout 30 tail -f /dev/null
done
say "QUEUE_DONE conc"
