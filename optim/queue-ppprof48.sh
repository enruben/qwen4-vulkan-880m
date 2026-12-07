#!/usr/bin/env bash
# Perfil por op del prefill del best (q4-best-nmax3): 16K frío y 45K frío + 3,4K incremental. RAM ≤ 60 °C por petición.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
export COOL_PHASE_C=60
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto' EXIT
say "inicio: profile=$(cat /sys/firmware/acpi/platform_profile) ec=$(cat /sys/devices/platform/qc71_laptop/performance_mode) clam=$(systemctl is-active clamscan-weekly.service)"
python3 prof_prefill.py configs/q4-best-nmax3.json 16384 > logs/ppprof-best-16k.txt 2>&1; grep -E '^q4-' logs/ppprof-best-16k.txt
python3 prof_prefill.py configs/q4-best-nmax3.json 45000 3400 > logs/ppprof-best-48k.txt 2>&1; grep -E '^q4-' logs/ppprof-best-48k.txt
say "QUEUE_DONE ppprof48"
