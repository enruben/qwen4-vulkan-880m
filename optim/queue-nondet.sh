#!/usr/bin/env bash
# Origen del no determinismo del primer token tras un prefill de 16K: 6 corridas por variante, cada una apaga una cosa.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
say "build"; ( cd ../llama.cpp && cmake --build build --target llama-server -j 12 2>&1 | tail -1 )
for V in GGML_VK_FA_SPARSE_PREFILL=999999 GGML_VK_DISABLE_FUSION=1 GGML_VK_DISABLE_GRAPH_OPTIMIZE=1 GGML_VK_SERIALIZE_SUBMISSIONS=1; do
  tag=$(echo "$V" | sed 's/GGML_VK_//; s/=.*//' | tr 'A-Z_' 'a-z-')
  say "variante $V"
  for i in 1 2 3 4 5 6; do python3 eq_long.py configs/q4-best-mmidmul.json logs/eqlong-nd-$tag-$i.json 16384 $V > /dev/null; done
  for i in 1 2 3 4 5 6; do python3 -c "import json; print('  $tag-$i', repr(json.load(open('logs/eqlong-nd-$tag-$i.json'))['text'][:30]))"; done
done
say "QUEUE_DONE nondet"
