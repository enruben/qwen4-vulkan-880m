#!/usr/bin/env bash
# Muestrea cada segundo: hora, sclk, mclk, fclk (MHz activos), potencia GPU (W), temp GPU, busy %, perfil.
D=/sys/class/drm/card1/device; H=$(grep -l amdgpu /sys/class/hwmon/hwmon*/name | head -1 | xargs dirname)
cur(){ awk '/\*/{gsub("Mhz","",$2); print $2}' "$1"; }
echo "time,sclk,mclk,fclk,gpu_w,gpu_c,busy,profile"
while true; do
  echo "$(date +%T),$(cur $D/pp_dpm_sclk),$(cur $D/pp_dpm_mclk),$(cur $D/pp_dpm_fclk),$(awk '{printf "%.1f",$1/1e6}' $H/power1_average 2>/dev/null || awk '{printf "%.1f",$1/1e6}' $H/power1_input),$(($(cat $H/temp1_input)/1000)),$(cat $D/gpu_busy_percent),$(cat /sys/firmware/acpi/platform_profile)"
  sleep 1
done
