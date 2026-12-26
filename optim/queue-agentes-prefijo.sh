#!/usr/bin/env bash
# Bench de prefijo compartido (agentes_prefijo.py): 4 agentes con el prefijo de OpenCode (~19K tokens), iGPU sola.
# B = cada slot hace su prefill; S = un prefill del prefijo, guardado y restaurado en los otros slots. ABBA (B S S B).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
[ "$(cat /sys/module/ttm/parameters/pages_limit)" -ge 10485760 ] || { say "ABORTO: ttm.pages_limit < 40 GiB"; systemctl --user start power-profile-auto; exit 1; }
env_ok || { say "ABORTO: entorno"; systemctl --user start power-profile-auto; exit 1; }
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!; bash ./memwatch.sh > logs/memwatch-agentes-prefijo.csv 2>/dev/null & MW=$!
RT=
trap 'pkill -x llama-server; kill $TELE $GUARD $MW $RT 2>/dev/null; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
say "inicio: avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
COOL_PHASE_C=${COOL_PHASE_C:-60} ../.venv/bin/python -I agentes_prefijo.py "${REQ:-$HOME/.cache/qwen4-prefijo/opencode-req.json}" \
  "${ORDER:-B S S B}" logs/agentes-prefijo 2>&1 | grep -v Warning
say "QUEUE_DONE agentes-prefijo"
