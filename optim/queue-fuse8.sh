#!/usr/bin/env bash
# Fusiones de la verificación MTP (MUL_MAT_ID_MUL con n tokens, UNARY_MUL con z estridado): equivalencia, perfil y A/B frente a eac40ba.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55
say() { echo "$(date +%T) $*"; }
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
say "equiv mtp"; python3 equiv_q4.py configs/q4-mtp1-fuse8.json logs/eq-f8-mtp.json logs/eq-ref-mtp.json
say "equiv base"; python3 equiv_q4.py configs/q4-base-fuse5.json logs/eq-f8-base.json logs/eq-ref-base.json
say "perfil mtp"; python3 prof_decode.py configs/q4-mtp1-fuse8.json 300 > logs/decprof-mtp-fuse8.txt 2>&1; head -2 logs/decprof-mtp-fuse8.txt; python3 prof_ops.py logs/q4-mtp1-fuse8-decprof.server.log 8 2
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (dec_short|pp_|healthy)|entorno|Error|error' ; }
for c in q4-mtp1-fuse7ref q4-mtp1-fuse8 q4-mtp1-fuse7ref q4-mtp1-fuse8; do b $c; done
say "QUEUE_DONE fuse8"
