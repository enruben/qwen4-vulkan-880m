#!/usr/bin/env bash
# Perfil por grafo del decode: base y mtp1-eh (300 tokens).
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
say "inicio: profile=$(cat /sys/firmware/acpi/platform_profile) ec=$(cat /sys/devices/platform/qc71_laptop/performance_mode)"
python3 prof_decode.py configs/q4-mtp1-eh.json 300 > logs/decprof-mtp1.txt 2>&1
python3 prof_decode.py configs/q4-base.json 300 > logs/decprof-base.txt 2>&1
say "QUEUE_DONE decprof"
