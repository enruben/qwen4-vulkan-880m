#!/usr/bin/env bash
# Fase 0c: FLM sin caché de prefijos, llama CTX 32K; en B la carga de FLM empieza cuando llama responde; sin espera térmica en B.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=58 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service && [ "$(cat /sys/class/power_supply/AC*/online | head -1)" = 1 ]; }
mem() { say "mem: $(free -m | awk '/Mem:/{printf "used %d MiB, avail %d MiB", $3, $7} /Swap:/{printf ", swap %d MiB", $3}')"; }
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
bash ./memwatch.sh > logs/memwatch-p0c.csv 2>/dev/null & MW=$!
LOAD=
trap '[ -n "$LOAD" ] && kill $LOAD 2>/dev/null; podman stop -t 30 flm-p0 >/dev/null 2>&1; kill $TELE $GUARD $MW; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
env_ok || { say "ABORTO: entorno"; exit 1; }
mem
say "arranco FLM serve qwen4:35b-a3b"
podman run -d --rm --name flm-p0 --network host --device /dev/accel/accel0 --ulimit memlock=-1:-1 --group-add keep-groups --security-opt label=disable -v $HOME/flm-models:/models flm:1.0.16 flm serve qwen4:35b-a3b -c 32768 --prefix-slots 0 >/dev/null || { say "FLM no arranca"; exit 1; }
for i in $(seq 120); do curl -sf http://127.0.0.1:52625/v1/models >/dev/null && break; timeout 5 tail -f /dev/null; done
say "FLM responde; calentamiento"
python3 flm_load.py logs/flm-p0c-warm.csv --n 1 --chars 2000; cat logs/flm-p0c-warm.csv
mem
say "FLM solo: 3 prefills ~16K"
python3 flm_load.py logs/flm-p0c-alone.csv --n 3; cat logs/flm-p0c-alone.csv
mem
env_ok || { say "ABORTO: entorno"; exit 1; }
say "A: best con FLM residente y parado"
python3 bench_llama.py run configs/q4-flmlike-c32.json --reps 6 2>&1 | tee logs/p0c-A.log | grep -E '^[0-9:]+ (healthy|dec_|pp_)|entorno|Error|error|mem'
mem
env_ok || { say "ABORTO: entorno"; exit 1; }
say "B: best mientras FLM hace prefills ~16K sin parar"
( until curl -sf http://127.0.0.1:8090/health >/dev/null; do timeout 2 tail -f /dev/null; done; exec python3 flm_load.py logs/flm-p0c-conc.csv ) & LOAD=$!
COOL_C=85 COOL_PHASE_C=85 python3 bench_llama.py run configs/q4-flmlike-c32.json --reps 6 2>&1 | tee logs/p0c-B.log | grep -E '^[0-9:]+ (healthy|dec_|pp_)|entorno|Error|error|mem'
pkill -P $LOAD 2>/dev/null; kill $LOAD 2>/dev/null; LOAD=; cat logs/flm-p0c-conc.csv
mem
say "QUEUE_DONE npu-p0c"
