#!/usr/bin/env bash
# Prueba funcional del bench agéntico (--agent 8192 --agent-only) con el best dd3k.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=60
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
say "bench q4-cmtp2-pf35-lazy-dd3k --agent 8192 --agent-only"
python3 bench_llama.py run configs/q4-cmtp2-pf35-lazy-dd3k.json --agent 8192 --agent-only 2>&1 | grep -E '^[0-9:]+ |"agent_|error|Error|Traceback'
tail -1 ledger.jsonl | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(json.dumps({k:v for k,v in d.items() if k.startswith("agent") or k in ("ok","error","flags")}))'
say "QUEUE_DONE agent-test"
