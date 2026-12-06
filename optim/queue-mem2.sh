#!/usr/bin/env bash
# mmap sin lectura perezosa y cabeza CodeMTP en Q5_K, frente al best (pf35).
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
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (dec_short|pp_|healthy)|entorno|Error|error' ; }
python3 acc_pos.py configs/q4-cmtp3-q5k.json --n-max 3 2>&1 | grep -E "acc-|murió|Error"
for c in q4-cmtp2-pf35 q4-cmtp2-pf35-mmap-nolazy q4-cmtp2-pf35-q5k q4-cmtp2-pf35 q4-cmtp2-pf35-q5k q4-cmtp2-pf35-mmap-nolazy; do b $c; done
say "QUEUE_DONE mem2"
