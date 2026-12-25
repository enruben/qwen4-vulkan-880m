#!/usr/bin/env bash
# kld2, parte D: ¿qué parte del estado de FLM (tablas UD) lleva el exceso de KLD? Mezclas sobre el estado nativo + control de repetición.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
PY="../.venv/bin/python -I"; H=$PWD/handoff/kld2; S=$H/states
say "lock tomado; disco $(df -BG --output=avail . | tail -1)"
for d in q2k q8k q16k; do
  $PY kld2.py mix $S/$d-ref.bin $H/shud/$d.snap $S/$d-mixkv.bin kv,idx 2>&1 | grep -v Warning
  $PY kld2.py mix $S/$d-ref.bin $H/shud/$d.snap $S/$d-mixrec.bin conv,ssm,ple 2>&1 | grep -v Warning
done
KLD_DOCS=q2k,q8k,q16k $PY kld2.py walk configs/q4-best-hq4.json $H/walk-mix.json "ref2=$S/{doc}-ref.bin" "flm-kv+idx=$S/{doc}-mixkv.bin" "flm-rec=$S/{doc}-mixrec.bin" 2>&1 | grep -v Warning
rm -f $S/*-mixkv.bin $S/*-mixrec.bin
say "QUEUE_DONE kld2d"
