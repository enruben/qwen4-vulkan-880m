#!/usr/bin/env bash
# Decode frente a temperatura de la RAM (heat.py) con la base refrigerada, best actual (best-config.json).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
while [ "$(( $(cat /sys/class/hwmon/hwmon8/temp1_input)/1000 ))" -gt 58 ]; do sleep 10; done
say "heat base refrigerada $(./fan.sh 2>&1 | tail -1)"; python3 heat.py best-config.json 16 2>&1 | grep -vE '^\s*$'
say "fin $(./fan.sh 2>&1 | tail -1)"
say "QUEUE_DONE heat-base"
