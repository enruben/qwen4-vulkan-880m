#!/usr/bin/env bash
# Cada 5 s: fallos mayores y swap de llama-server, MemAvailable, pswpin/pswpout, GTT usada (MiB) y su límite TTM
# (pages_limit), memoria DRM residente del servidor (MiB). Salida CSV (logs/memwatch2.csv).
D=/sys/class/drm/card1/device
echo "time,srv_majflt,srv_swap_kb,avail_kb,pswpin,pswpout,gtt_mib,ttm_limit_mib,srv_drm_mib,pgmigrate,compact_scanned,kcompactd_ticks,kswapd_ticks,vram_used_mib,srv_vram_mib,srv_gtt_mib"
while true; do
  p=$(pgrep -x llama-server | head -1); mf=; sw=; drm=; vg=,
  if [ -n "$p" ]; then
    mf=$(awk '{print $12}' /proc/$p/stat 2>/dev/null); sw=$(awk '/VmSwap/{print $2}' /proc/$p/status 2>/dev/null)
    drm=$(cat /proc/$p/fdinfo/* 2>/dev/null | awk '/^drm-client-id/{n=!($2 in s); s[$2]=1} /^drm-resident-/{if(n)t+=$2} END{printf "%d", t/1024}')
    vg=$(cat /proc/$p/fdinfo/* 2>/dev/null | awk '/^drm-client-id/{n=!($2 in s); s[$2]=1} /^drm-resident-vram/{if(n)v+=$2} /^drm-resident-gtt/{if(n)g+=$2} END{printf "%d,%d", v/1024, g/1024}')
  fi
  echo "$(date +%T),$mf,$sw,$(awk '/MemAvailable/{print $2}' /proc/meminfo),$(awk '/pswpin/{print $2}' /proc/vmstat),$(awk '/pswpout/{print $2}' /proc/vmstat),$(( $(cat $D/mem_info_gtt_used)/1048576 )),$(( $(cat /sys/module/ttm/parameters/pages_limit)/256 )),$drm,$(awk '/^pgmigrate_success/{print $2}' /proc/vmstat),$(awk '/^compact_migrate_scanned/{print $2}' /proc/vmstat),$(awk '{print $14+$15}' /proc/$(pgrep -x kcompactd0)/stat),$(awk '{print $14+$15}' /proc/$(pgrep -x kswapd0)/stat),$(( $(cat $D/mem_info_vram_used)/1048576 )),$vg"
  timeout 5 tail -f /dev/null
done
