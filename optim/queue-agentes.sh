#!/usr/bin/env bash
# Bench de tarea multiagente (agentes.py): q4-best-hq4 con -np 4, iGPU sola. M = con MTP, N = sin MTP. Referencia c1
# (seq4) y 2/3/4 agentes a la vez, en ABBA (M N N M). Cada pasada empieza con la RAM < 60 °C. Necesita ttm.pages_limit >= 40 GiB.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
[ "$(cat /sys/module/ttm/parameters/pages_limit)" -ge 10485760 ] || { say "ABORTO: ttm.pages_limit < 40 GiB"; systemctl --user start power-profile-auto; exit 1; }
env_ok || { say "ABORTO: entorno"; systemctl --user start power-profile-auto; exit 1; }
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!; bash ./memwatch.sh > logs/memwatch-agentes.csv 2>/dev/null & MW=$!
bash ./ramtemp.sh > logs/ramtemp-agentes.csv 2>/dev/null & RT=$!
trap 'pkill -x llama-server; kill $TELE $GUARD $MW $RT 2>/dev/null; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
say "inicio: avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
COOL_PHASE_C=${COOL_PHASE_C:-60} ../.venv/bin/python -I agentes.py queue configs/q4-best-hq4.json \
  "${ORDER:-M:seq4 M:c2 M:c3 M:c4 N:seq4 N:c2 N:c3 N:c4 N:c4 N:c3 N:c2 N:seq4 M:c4 M:c3 M:c2 M:seq4}" logs/agentes
say "QUEUE_DONE agentes"
