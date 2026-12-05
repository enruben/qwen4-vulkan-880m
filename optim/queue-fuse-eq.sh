#!/usr/bin/env bash
# Fusiones GDN+CPY y HC_POST_GATE: equivalencia greedy (fusión off/on, con y sin MTP), test-backend-ops y perfil de decode.
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say() { echo "$(date +%T) $*"; }
systemctl --user stop power-profile-auto
./mem-guard.sh & GUARD=$!
trap 'kill $GUARD; systemctl --user start power-profile-auto' EXIT
say "inicio"
LD_LIBRARY_PATH=../llama.cpp/build/bin ../llama.cpp/build/bin/test-backend-ops -b Vulkan0 -o GATED_DELTA_NET 2>&1 | tail -3
python3 equiv_q4.py configs/q4-base.json logs/eq-base-nofuse.json GGML_VK_DISABLE_FUSION=1 | tail -1
python3 equiv_q4.py configs/q4-base.json logs/eq-base-fuse.json logs/eq-base-nofuse.json
python3 equiv_q4.py configs/q4-mtp1-d2t64.json logs/eq-mtp-nofuse.json GGML_VK_DISABLE_FUSION=1 | tail -1
python3 equiv_q4.py configs/q4-mtp1-d2t64.json logs/eq-mtp-fuse.json logs/eq-mtp-nofuse.json
python3 prof_decode.py configs/q4-base.json 300 > logs/decprof-base-fuse.txt 2>&1; head -1 logs/decprof-base-fuse.txt
python3 prof_decode.py configs/q4-mtp1-d2t64.json 300 > logs/decprof-mtp-fuse.txt 2>&1; head -1 logs/decprof-mtp-fuse.txt
say "QUEUE_DONE fuse-eq"
