#!/usr/bin/env bash
# Umbral de ~49K: perfil por op del decode del best (dd3k) a ~46K y ~53K tokens de prompt.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
say "inicio: profile=$(cat /sys/firmware/acpi/platform_profile) ec=$(cat /sys/devices/platform/qc71_laptop/performance_mode)"
python3 prof_decode.py configs/q4-cmtp2-pf35-lazy-dd3k.json 128 54600 > logs/decprof3-46k.txt 2>&1
say "46k hecho"
python3 prof_decode.py configs/q4-cmtp2-pf35-lazy-dd3k.json 128 62900 > logs/decprof3-53k.txt 2>&1
say "QUEUE_DONE decprof3"
