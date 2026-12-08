#!/usr/bin/env bash
# Top-k radix con orden de salida determinista: tests y 4 corridas del documento de 16K (¿desaparece el no determinismo?).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
L=../llama.cpp; B=$L/build/bin
say "build"; cmake --build $L/build --target llama-server test-backend-ops -j 12 2>&1 | grep -E 'error|Built target (llama-server|test-backend-ops)' | head
export LD_LIBRARY_PATH=$B
say "test TOP_K"; $B/test-backend-ops test -o TOP_K -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -5
say "test FLASH_ATTN_EXT"; $B/test-backend-ops test -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | grep -E "tests passed|FAIL" | head -3
say "equiv corto"; python3 equiv_q4.py configs/q4-best-mmidmul.json logs/eq-topkdet.json logs/eq-lippoff.json 2>&1 | tail -5
for i in 1 2 3 4 5 6; do python3 eq_long.py configs/q4-best-mmidmul.json logs/eqlong-topkdet-$i.json; done
for f in logs/eqlong-topkdet-*.json; do python3 -c "import json; print('$f', repr(json.load(open('$f'))['text'][:40]))"; done
say "QUEUE_DONE topkdet"
