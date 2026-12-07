#!/usr/bin/env bash
# Decode frente a temperatura de la RAM (heat.py), best dd3k.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
while [ "$(( $(cat /sys/class/hwmon/hwmon8/temp1_input)/1000 ))" -gt 58 ]; do sleep 10; done
say "heat dd3k"; python3 heat.py configs/q4-cmtp2-pf35-lazy-dd3k.json 10 2>&1 | grep -vE '^\s*$'
say "QUEUE_DONE heat"
