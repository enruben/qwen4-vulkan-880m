#!/usr/bin/bash
# Devuelve el portátil al entorno normal: perfil balanced-audio-on y EC en modo 2.
set -euo pipefail
tuned-adm profile balanced-audio-on
echo 2 > /sys/devices/platform/qc71_laptop/performance_mode
