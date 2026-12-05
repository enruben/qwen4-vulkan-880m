#!/usr/bin/bash
# Entorno de medida para el banco de Qwen4: perfil de rendimiento y ventilador EC en modo 3.
# Se deshace con env-restaura.sh (balanced-audio-on, EC 2).
set -euo pipefail
tuned-adm profile throughput-performance
echo 3 > /sys/devices/platform/qc71_laptop/performance_mode
