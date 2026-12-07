#!/usr/bin/env bash
# Cada 2 s: procesos (que no son llama-server) con uso de GPU (delta de drm-engine-gfx, ms) y los 3 de más CPU.
# Salida: hora;gpu pid:comm:ms ...;cpu comm:% ...  (logs/gpuwatch.log)
declare -A prev
while true; do
  declare -A cur=()
  for f in /proc/[0-9]*/fdinfo/*; do
    l=$(grep -E '^drm-(client-id|engine-gfx):' "$f" 2>/dev/null) || continue
    [ -z "$l" ] && continue
    pid=${f#/proc/}; pid=${pid%%/*}
    cid=$(awk '/client-id/{print $2}' <<<"$l"); ns=$(awk '/engine-gfx/{print $2}' <<<"$l")
    [ -n "$cid" ] && [ -n "$ns" ] && cur["$pid:$cid"]=$ns
  done 2>/dev/null
  out=""
  for k in "${!cur[@]}"; do
    pid=${k%%:*}; c=$(cat /proc/$pid/comm 2>/dev/null)
    [ "$c" = llama-server ] && { prev[$k]=${cur[$k]}; continue; }
    d=$(( (${cur[$k]} - ${prev[$k]:-${cur[$k]}}) / 1000000 ))
    [ $d -gt 5 ] && out+=" $pid:$c:${d}"
    prev[$k]=${cur[$k]}
  done
  cpu=$(top -b -n1 -o %CPU -w 200 | awk 'NR>7 && $12!="llama-server" && $12!="top" {printf " %s:%s", $12, $9; if(++n==3) exit}')
  echo "$(date +%T);gpu$out;cpu$cpu"
  unset cur
  sleep 2
done
