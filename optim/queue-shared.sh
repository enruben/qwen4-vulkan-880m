#!/usr/bin/env bash
# Expertos en un memfd compartible (Vulkan0_Shared, GGML_VK_SHARED_EXPERTS) frente a la asignación normal, mismo GGUF
# fusionado: memoria + manifiesto, equivalencia greedy por ids, ABBA de velocidad.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say "lock tomado"
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
mem_ok() { [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 30 ] && ! pgrep -x llama-server >/dev/null && ! pgrep -f q4m_run >/dev/null; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!; bash ./memwatch.sh > logs/memwatch-shared.csv 2>/dev/null & MW=$!
trap 'pkill -x llama-server; kill $TELE $GUARD $MW; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
# otro agente compila o ejecuta q4m_run (NPU): esperar hasta 30 min antes de abortar
check() { env_ok || { say "ABORTO: entorno"; exit 1; }; for _ in $(seq 360); do mem_ok && return; timeout 5 tail -f /dev/null; done
          say "ABORTO: memoria $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB o servidor activo"; exit 1; }
N=configs/q4-best-c32-z5-fused.json; S=configs/q4-best-c32-z5-fused-shared.json
# STEPS: subconjunto de "memn mems eq1 eq2 bench" (por defecto todos)
STEPS=${STEPS:-memn mems eq1 eq2 bench}; has() { [[ " $STEPS " == *" $1 "* ]]; }
has memn && { check; say "mem normal"; python3 shared_mem.py $N; }
has mems && { check; say "mem shared"; python3 shared_mem.py $S; }
has eq1 && {
  check; say "eq normal 1"; python3 equiv_fused.py $N logs/eqs-normal1.json
  check; say "eq shared 1"; python3 equiv_fused.py $S logs/eqs-shared1.json logs/eqs-normal1.json
  check; say "eq shared 2"; python3 equiv_fused.py $S logs/eqs-shared2.json logs/eqs-shared1.json; }
if has eq2; then
  check; say "eq normal 2 (control)"; python3 equiv_fused.py $N logs/eqs-normal2.json logs/eqs-normal1.json
  python3 -c "
import json; a=json.load(open('logs/eqs-normal2.json')); b=json.load(open('logs/eqs-shared2.json'))
for k in a: print(k, 'normal2 vs shared2 ids', 'IGUALES' if a[k]['tokens']==b[k]['tokens'] else 'DIFIEREN', 'first_top', 'IGUALES' if a[k]['first_top']==b[k]['first_top'] else 'DIFIEREN')"
fi
has bench || { say "QUEUE_DONE shared (sin bench)"; exit 0; }
i=0
for c in $N $S $S $N; do
  i=$((i+1)); check
  say "bench $i $c: avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
  python3 bench_llama.py run $c --reps 6 --prefill 16384 > logs/bench-shared-$i.json 2>&1
  python3 -c "
import json; d=json.loads(open('ledger.jsonl').read().strip().splitlines()[-1])
print({k:d.get(k) for k in ('name','ok','startup_s','dec_short','dec_short_all','draft_accept','pp_16384','dec_16384','accept_16384','mem_gib','flags')})"
done
say "QUEUE_DONE shared"
