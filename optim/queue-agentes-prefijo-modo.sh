#!/usr/bin/env bash
# Prefijo compartido en MODE=agents ../serve.sh (agentes_prefijo.py con AGENTS=1): 4 agentes con el prefijo de OpenCode,
# iGPU sola, el proxy sin NPU. B = /hybrid?share=0; S = /hybrid?share=4096. ABBA.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
OUT=${OUT:-logs/agentes-prefijo-modo}; TAG=${TAG:-prefijo-modo}
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!; bash ./memwatch.sh > logs/memwatch-agentes-$TAG.csv 2>/dev/null & MW=$!
trap 'kill $TELE $GUARD $MW 2>/dev/null; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
[ "$(cat /sys/module/ttm/parameters/pages_limit)" -ge 10485760 ] || { say "ABORTO: ttm.pages_limit < 40 GiB"; exit 1; }
env_ok || { say "ABORTO: entorno"; exit 1; }
say "inicio: avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
AGENTS=1 COOL_PHASE_C=${COOL_PHASE_C:-60} ../.venv/bin/python -I agentes_prefijo.py "${REQ:-$HOME/.cache/qwen4-prefijo/opencode-req.json}" \
  "${ORDER:-B S S B}" $OUT 2>&1 | grep --line-buffered -v Warning
grep -c 'shared prefix failed' logs/agentes-prefijo-modo.server.log | sed 's/^/   fallos del prefijo compartido: /'
cp logs/agentes-prefijo-modo.server.log $OUT/server.log
say "QUEUE_DONE agentes-prefijo-modo"
