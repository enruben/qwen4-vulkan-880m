#!/usr/bin/env bash
# Para llama-server de forma ordenada si MemAvailable baja de 1,5 GiB (la RAM es memoria unificada con la GPU).
cd "$(dirname "$0")"
while true; do
  a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if [ "$a" -lt 1572864 ]; then
    p=$(pgrep -x llama-server) && { echo "$(date +%T) mem-guard: MemAvailable ${a} kB, paro llama-server $p" | tee -a logs/mem-guard.log; kill -TERM $p; }
    timeout 30 tail -f /dev/null
  fi
  timeout 1 tail -f /dev/null
done
