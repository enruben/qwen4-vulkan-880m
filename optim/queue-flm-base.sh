#!/usr/bin/env bash
# Base con IOMMU encendida (best hq4) y GGUF tipo FLM (expertos Q4_K + Q8_0), tras la descarga de FLM.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto' EXIT
for c in q4-best-hq4 q4-flmlike; do
  env_ok || { say "ABORTO: entorno"; exit 1; }
  say "bench $c (IOMMU on)"; python3 bench_llama.py run configs/$c.json --reps 3 --long 49152 2>&1 | grep -E '^[0-9:]+ (healthy|dec_|pp_|mem)|entorno|Error|error'
done
FLM="podman run --rm --network host --device /dev/accel/accel0 --ulimit memlock=-1:-1 --group-add keep-groups --security-opt label=disable -v $HOME/flm-models:/models flm:1.0.16"
for t in qwen4:35b-a3b qwen4-dflash2:35b-a3b; do
  env_ok || { say "ABORTO: entorno"; exit 1; }
  say "flm bench $t -c 32768"; $FLM flm bench $t -c 32768 --bench-iterations 3 > logs/flm-bench-${t%%:*}.log 2>&1; say "exit $?"
  tr '\r' '\n' < logs/flm-bench-${t%%:*}.log | grep -iE 'tps|tok/s|prefill|decod|ttft|error' | tail -20
done
say "QUEUE_DONE flm-base"
