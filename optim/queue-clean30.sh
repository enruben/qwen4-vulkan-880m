#!/usr/bin/env bash
# Calificación: build limpio de a274a39 + parches 0001-0030 (como install.sh), greedy frente al build de desarrollo y una ronda de bench.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
W=$HOME/Documentos/qwen4/llama.cpp-clean23
say "worktree reset + git am"
git -C "$W" am --abort >/dev/null 2>&1
git -C "$W" checkout -q --detach a274a3948 && git -C "$W" reset -q --hard a274a3948 || { say "RESET FALLÓ"; exit 1; }
( cd "$W" && git -c user.name=installer -c user.email=installer@localhost am -q --committer-date-is-author-date ../patches/*.patch ) || { say "GIT AM FALLÓ"; exit 1; }
git -C "$W" log --oneline -1
say "build (install.sh flags)"
( cd "$W" && cmake -S . -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null && nice cmake --build build --target llama-server -j 10 2>&1 | grep -E "error|Built target llama-server$" ) || { say "BUILD FALLÓ"; exit 1; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto' EXIT
say "equiv referencia pm5d2 (desarrollo)"; python3 equiv_q4.py configs/q4-best-pm5d2.json logs/eq-pm5d2.json 2>&1 | tail -2
say "equiv clean30 frente a pm5d2"; python3 equiv_q4.py configs/q4-clean30.json logs/eq-clean30.json logs/eq-pm5d2.json 2>&1 | grep -E "IGUAL|DIFIERE|prompt"
say "equiv largo 16K"; for c in q4-best-pm5d2 q4-clean30; do python3 eq_long.py configs/$c.json logs/eqlong-$c.json LLAMA_ARG_CTX_CHECKPOINTS=0 LLAMA_ARG_CACHE_RAM=0 2>&1 | tail -1; done
python3 -c "import json; a=json.load(open('logs/eqlong-q4-best-pm5d2.json')); b=json.load(open('logs/eqlong-q4-clean30.json')); print('eq_long', 'IGUAL' if a.get('text')==b.get('text') else 'DIFIERE')"
env_ok || say "AVISO: entorno"
say "bench q4-clean30"; python3 bench_llama.py run configs/q4-clean30.json --reps 3 --agent 32768,49152 --edit 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error'
say "QUEUE_DONE clean30"
