#!/usr/bin/env bash
# Perfil por op del best (lazy) en prosa, 16K y 48K: dónde están los ~16-26 ms por paso fuera del ancho de banda.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
say "inicio: profile=$(cat /sys/firmware/acpi/platform_profile) ec=$(cat /sys/devices/platform/qc71_laptop/performance_mode)"
python3 prof_decode.py configs/q4-cmtp2-pf35-lazy.json 400 > logs/decprof2-short.txt 2>&1
python3 prof_decode.py configs/q4-cmtp2-pf35-lazy.json 128 16384 > logs/decprof2-16k.txt 2>&1
python3 prof_decode.py configs/q4-cmtp2-pf35-lazy.json 128 49152 > logs/decprof2-48k.txt 2>&1
say "QUEUE_DONE decprof2"
