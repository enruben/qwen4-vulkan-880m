#!/usr/bin/env bash
# Cada 2 s: hora, temperatura de los dos DDR5 (spd5118, °C), CPU de kcompactd0 (ticks acumulados).
while true; do
  echo "$(date +%T),$(( $(cat /sys/class/hwmon/hwmon8/temp1_input)/100 )),$(( $(cat /sys/class/hwmon/hwmon9/temp1_input)/100 )),$(awk '{print $14+$15}' /proc/$(pgrep -x kcompactd0)/stat)"
  sleep 2
done
