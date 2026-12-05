#!/usr/bin/env bash
# Aceptación y decode en castellano, con enfriamiento de RAM a 55 °C: eh, d2t64, d2t32, eh, d2t64, d2t32.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55
say() { echo "$(date +%T) $*"; }
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
say "inicio: profile=$(cat /sys/firmware/acpi/platform_profile) ec=$(cat /sys/devices/platform/qc71_laptop/performance_mode) brave=$(pgrep -c -x brave)"
for c in q4-mtp1-eh q4-mtp1-d2t64 q4-mtp1-d2t32 q4-mtp1-eh q4-mtp1-d2t64 q4-mtp1-d2t32; do say "$(python3 acc_es.py configs/$c.json 2>&1 | tail -1)"; done
say "QUEUE_DONE es"
