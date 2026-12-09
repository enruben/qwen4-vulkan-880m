#!/usr/bin/env bash
# #8.1: cabeza del borrador d2t-64k en Q4_K / Q5_K frente a Q6_K (pm5d2). Aceptación ABCCBA (acc_pos n5) + bench ABBA de Q4_K.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT

a() { say "acc $1 ($2)"; python3 acc_pos.py configs/$1.json --n-max 5 --tag $2 2>&1 | tail -2; python3 -c "
import json; r=[json.loads(l) for l in open('logs/acc_pos.jsonl')][-1]
print(r['name'], 'acc', r['acc_rate'], 'tok/paso', r['tok_per_step'], 'pos', [round(x,3) for x in r['pos']])"; }
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --reps 6 --agent 32768,49152 --edit 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_short|pp_)|entorno|Error|error' ; }
a q4-best-pm5d2 r1; a q4-best-hq4 r1; a q4-best-hq5 r1
a q4-best-hq5 r2; a q4-best-hq4 r2; a q4-best-pm5d2 r2
say "ACC_DONE"
for c in q4-best-pm5d2 q4-best-hq4 q4-best-hq4 q4-best-pm5d2; do b $c; done
say "QUEUE_DONE q4head"
