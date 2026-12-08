#!/usr/bin/env bash
# Calificación: build limpio de a274a39 + parches 0001-0023 (como install.sh), greedy y una ronda de bench.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
W=$HOME/Documentos/qwen4/llama.cpp-clean23
say "worktree + git am"
if [ ! -d "$W" ]; then git -C ../llama.cpp worktree add -q --detach "$W" a274a3948 || { say "WORKTREE FALLÓ"; exit 1; }; fi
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
say "equiv clean23 frente a lippoff"; python3 equiv_q4.py configs/q4-clean23.json logs/eq-clean23.json logs/eq-lippoff.json 2>&1 | tail -5
say "equiv largo 16K"; python3 eq_long.py configs/q4-clean23.json logs/eqlong-clean23-1.json
env_ok || say "AVISO: entorno"
say "bench q4-clean23"; python3 bench_llama.py run configs/q4-clean23.json --reps 3 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error'
say "QUEUE_DONE clean23"
