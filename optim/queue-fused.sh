#!/usr/bin/env bash
# gate/up de expertos fusionados (fuse_gate_up.py) frente al original: equivalencia greedy por ids y ABBA de velocidad.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say "lock tomado"
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
mem_ok() { [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 30 ] && ! pgrep -x llama-server >/dev/null && ! pgrep -f q4m_run >/dev/null; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!; bash ./memwatch.sh > logs/memwatch-fused.csv 2>/dev/null & MW=$!
trap 'pkill -x llama-server; kill $TELE $GUARD $MW; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
check() { env_ok || { say "ABORTO: entorno"; exit 1; }; mem_ok || { say "ABORTO: memoria $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB o servidor activo"; exit 1; }; }
O=configs/q4-best-c32-z5.json; F=configs/q4-best-c32-z5-fused.json
if [ -z "$SKIP_EQ" ]; then
  check; say "eq orig 1"; python3 equiv_fused.py $O logs/eqf-orig1.json
  check; say "eq fused 1"; python3 equiv_fused.py $F logs/eqf-fused1.json logs/eqf-orig1.json
  check; say "eq fused 2"; python3 equiv_fused.py $F logs/eqf-fused2.json logs/eqf-fused1.json
  check; say "eq orig 2 (control)"; python3 equiv_fused.py $O logs/eqf-orig2.json logs/eqf-orig1.json
  python3 -c "
import json; a=json.load(open('logs/eqf-orig2.json')); b=json.load(open('logs/eqf-fused2.json'))
for k in a: print(k, 'orig2 vs fused2 ids', 'IGUALES' if a[k]['tokens']==b[k]['tokens'] else 'DIFIEREN')"
fi
[ -n "$SKIP_BENCH" ] && { say "QUEUE_DONE fused (sin bench)"; exit 0; }
i=0
for c in $O $F $F $O; do
  i=$((i+1)); check
  say "bench $i $c: avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
  python3 bench_llama.py run $c --reps 6 --prefill 16384 > logs/bench-fused-$i.json 2>&1
  python3 -c "
import json; d=json.loads(open('ledger.jsonl').read().strip().splitlines()[-1])
print({k:d.get(k) for k in ('name','ok','startup_s','dec_short','dec_short_all','draft_accept','pp_16384','dec_16384','accept_16384','mem_gib','flags')})"
done
say "QUEUE_DONE fused"
