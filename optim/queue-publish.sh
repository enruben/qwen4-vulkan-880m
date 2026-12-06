#!/usr/bin/env bash
# Calificación de la build publicada (install.sh en checkout limpio) frente a upstream a274a39 sin parches.
# Equivalencia greedy con el best, luego upstream / repo / upstream / repo con --long 49152 (agujas a 16K y 48K).
cd "$(dirname "$0")"; ulimit -c 0
C=~/Documentos/qwen4-cleanbuild
say() { echo "$(date +%T) $*"; }
if [ ! -x $C/upstream/build/bin/llama-server ]; then
  say "build upstream a274a39"
  ( set -e; cd $C/repo/llama.cpp; [ -d $C/upstream ] || git worktree add -q --detach $C/upstream a274a39
    cd $C/upstream && cmake -S . -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null \
    && cmake --build build --target llama-server -j 12 2>&1 | tail -1 ) || { say "BUILD UPSTREAM FALLÓ"; exit 1; }
fi
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (dec_short|pp_|healthy|mem)|entorno|Error|error' ; }
say "equiv clean frente a best (eq-dd3k)"; python3 equiv_q4.py configs/q4-clean.json logs/eq-clean.json logs/eq-dd3k.json 2>&1 | tail -5
for c in q4-upstream q4-clean q4-upstream q4-clean; do b $c --long 49152; done
say "QUEUE_DONE publish"
