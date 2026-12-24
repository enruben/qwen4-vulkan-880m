#!/usr/bin/env bash
# Modo híbrido de extremo a extremo: serve.sh MODE=hybrid real (llama UD + q4m_run --serve + proxy), dos agentes (e2e.py).
# tN: B a la NPU salvo sus últimos N tokens (prefill en la iGPU, llenan la caché del borrador MTP).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!; bash ./memwatch.sh > logs/memwatch-tail.csv 2>/dev/null & MW=$!; ./procmem.sh > logs/procmem-tail.log 2>/dev/null & PM=$!
SRV=
stop_srv() {
  [ -n "$SRV" ] && kill -TERM $SRV 2>/dev/null
  for _ in $(seq 30); do pgrep -x llama-server >/dev/null || pgrep -f hybrid_proxy.py >/dev/null || break; timeout 2 tail -f /dev/null; done
  pkill -f hybrid_proxy.py; pkill -x llama-server; podman stop -t 5 qwen4-npu-8090 >/dev/null 2>&1; SRV=
}
trap 'stop_srv; kill $TELE $GUARD $MW $PM; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
M=~/.lmstudio/models
i=${FIRST:-0}
for m in ${ORDER:-t512 t0 igpu t2048 t512}; do
  i=$((i+1)); env_ok || { say "ABORTO: entorno"; exit 1; }
  case $m in igpu) nmin=100000000; tail=0 ;; t*) nmin=4096; tail=${m#t} ;; hyb) nmin=4096; tail=0 ;; esac
  say "e2e $m ($i): avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
  UBATCH=512 MODE=hybrid NPU_MIN=$nmin NPU_TAIL=$tail MODEL=$M/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    SHARDS=$PWD/d2t/d2t-64k-q4_K.gguf,$M/qwen4-drafts/codemtp-blk40-q8.gguf FLM_MODEL=$HOME/flm-models/models/Qwen4-35B-A3B-NPU2 \
    STATE_DIR=$PWD/handoff/e2e ../serve.sh > logs/e2e-$m-$i.server.log 2>&1 & SRV=$!
  t0=$SECONDS
  until grep -q 'npu: ready' logs/e2e-$m-$i.server.log; do
    kill -0 $SRV 2>/dev/null || { say "serve.sh murió"; tail -5 logs/e2e-$m-$i.server.log; exit 1; }
    [ $((SECONDS - t0)) -gt 900 ] && { say "sin npu ready en 15 min"; exit 1; }
    timeout 2 tail -f /dev/null
  done
  say "listo en $((SECONDS - t0)) s, avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
  ../.venv/bin/python -I e2e.py http://127.0.0.1:8090 handoff/prompt8k.txt 3 logs/e2e-$m-$i.json 2>&1 | grep -v frozen
  grep 'prefill on' logs/e2e-$m-$i.server.log | tail -4
  stop_srv
  timeout 30 tail -f /dev/null
done
say "QUEUE_DONE e2e"
