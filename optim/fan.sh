#!/usr/bin/env bash
# Ventilador del portátil (qc71_laptop) al máximo durante las cargas largas, o de vuelta a automático.
# La DDR5 se estrangula a ~80 °C (−40 % de ancho de banda, PLAN.md 07-dic). Necesita root: sudo ./fan.sh max | auto | estado
set -e
H=$(dirname "$(ls /sys/devices/platform/qc71_laptop/hwmon/*/pwm1)")
case "${1:-estado}" in
  max)  echo 1 > "$H/pwm1_enable"; echo 255 > "$H/pwm1"; [ -e "$H/pwm2" ] && echo 255 > "$H/pwm2" || true ;;
  auto) echo 2 > "$H/pwm1_enable" ;;
esac
F=$(dirname "$(ls /sys/devices/platform/qc71_laptop/hwmon/*/fan1_input)")
echo "pwm1_enable=$(cat $H/pwm1_enable) pwm1=$(cat $H/pwm1) pwm2=$(cat $H/pwm2 2>/dev/null) fan1=$(cat $F/fan1_input) fan2=$(cat $F/fan2_input) rpm"
