#!/usr/bin/env bash
# Tarea multiagente (agentes.py): NPU + iGPU (modo híbrido con expertos compartidos y tablas UD) frente a la iGPU sola.
#   B = llama-server normal (q4-best-hq4, -np 4), sin FLM: la referencia del 25-dic 00:22.
#   H / I = MODE=hybrid ../serve.sh con -np 4; H: ruta NPU activa, I: ruta NPU apagada (FLM cargado y parado).
# PLAN="B:M:c2 M:c4|Y:H:c2 I:c2 ...": tramos separados por |; B: pasos de agentes.py queue, Y: pasos de agentes_hyb.py.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
OUT=${OUT:-logs/agentes-hyb}; TAG=${TAG:-hyb}
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!; bash ./memwatch.sh > logs/memwatch-agentes-$TAG.csv 2>/dev/null & MW=$!
trap 'kill $TELE $GUARD $MW 2>/dev/null; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
[ "$(cat /sys/module/ttm/parameters/pages_limit)" -ge 10485760 ] || { say "ABORTO: ttm.pages_limit < 40 GiB"; exit 1; }
[ "$(cat /proc/sys/vm/compact_unevictable_allowed)" = 0 ] || { say "ABORTO: vm.compact_unevictable_allowed != 0"; exit 1; }
PY="../.venv/bin/python -I"; k=0
IFS='|' read -ra SEGS <<< "${PLAN:-B:M:c2 M:c4|Y:H:c2 I:c2 I:c4 H:c4 H:c4 I:c4 I:c2 H:c2|B:M:c4 M:c2}"
for seg in "${SEGS[@]}"; do
  k=$((k+1)); kind=${seg%%:*}; steps=${seg#*:}
  env_ok || { say "ABORTO: entorno"; exit 1; }
  say "tramo $k ($kind): $steps; avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
  if [ "$kind" = B ]; then
    COOL_PHASE_C=${COOL_PHASE_C:-60} $PY agentes.py queue configs/q4-best-hq4.json "$steps" $OUT/$k-base 2>&1 | grep -v Warning
  else
    COOL_PHASE_C=${COOL_PHASE_C:-60} $PY agentes_hyb.py $OUT/$k-hyb "$steps" 2>&1 | grep -v Warning
    grep -c 'npu failed' logs/agentes-hyb.server.log | sed 's/^/   fallos de la NPU: /'
    cp logs/agentes-hyb.server.log $OUT/$k-hyb/server.log
  fi
  timeout 20 tail -f /dev/null
done
say "QUEUE_DONE agentes-hyb"
