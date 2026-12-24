#!/usr/bin/env bash
# Cada 2 s: MemAvailable, zram en RAM y la memoria de llama-server, q4m_run y el proxy (anon/file/shmem, MiB), y los
# 3 procesos que más RSS ganaron desde la muestra anterior. Salida: una línea por muestra.
declare -A prev
while true; do
  l=""; for n in llama-server q4m_run; do p=$(pgrep -x $n | head -1)
    [ -n "$p" ] && l+=" $n=$(awk '/RssAnon|RssFile|RssShmem/{printf "%d/", $2/1024}' /proc/$p/status)"; done
  p=$(pgrep -f hybrid_proxy.py | head -1); [ -n "$p" ] && l+=" proxy=$(awk '/RssAnon/{printf "%d", $2/1024}' /proc/$p/status)"
  g=$(ps -eo pid=,rss=,comm= | while read pid rss c; do d=$(( rss - ${prev[$pid]:-$rss} )); echo "$d $c"; echo "P $pid $rss" >&3; done 3>/tmp/claude-1000/s/293293042247/scratchpad/pm.$$ | sort -rn | head -3 | awk '{printf "%s+%dM ", $2, $1/1024}')
  while read _ pid rss; do prev[$pid]=$rss; done < /tmp/claude-1000/s/293293042247/scratchpad/pm.$$
  echo "$(date +%T) avail=$(awk '/MemAvailable/{printf "%.2f", $2/1048576}' /proc/meminfo)G zram=$(awk '{printf "%.1f", $3/1073741824}' /sys/block/zram0/mm_stat)G$l | $g"
  sleep 2
done
