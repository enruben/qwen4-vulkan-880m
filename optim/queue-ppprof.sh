#!/usr/bin/env bash
# Perfil por op del prefill (8K) con y sin MTP: ¿dónde se pierde el 11 %?
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
say "inicio: profile=$(cat /sys/firmware/acpi/platform_profile) ec=$(cat /sys/devices/platform/qc71_laptop/performance_mode)"
python3 prof_prefill.py configs/q4-base.json 8192 > logs/ppprof-base.txt 2>&1; head -1 logs/ppprof-base.txt
python3 prof_prefill.py configs/q4-mtp1.json 8192 > logs/ppprof-mtp1.txt 2>&1; head -1 logs/ppprof-mtp1.txt
say "QUEUE_DONE ppprof"
