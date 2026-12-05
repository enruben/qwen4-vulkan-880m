#!/usr/bin/env bash
# Fusiones GDN+CPY y HC_POST_GATE: equivalencia greedy frente a la referencia y A/B de velocidad (ref, nuevo, ref, nuevo).
cd "$(dirname "$0")"; ulimit -c 0
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55
say() { echo "$(date +%T) $*"; }
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
say "inicio: profile=$(cat /sys/firmware/acpi/platform_profile) ec=$(cat /sys/devices/platform/qc71_laptop/performance_mode) brave=$(pgrep -c -x brave)"
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
say "equiv base: ref"; python3 equiv_q4.py configs/q4-base-ref.json logs/eq-ref-base.json | tail -1
say "equiv base: nuevo frente a ref"; python3 equiv_q4.py configs/q4-base-fuse.json logs/eq-new-base.json logs/eq-ref-base.json
say "equiv base: nuevo frente a solo HC_POST_GATE (22:10)"; python3 - <<'PY'
import json
a=json.load(open("logs/eq-base-fuse.json")); b=json.load(open("logs/eq-new-base.json"))
print(["IGUAL" if x==y else "DIFIERE" for x,y in zip(a,b)])
PY
say "equiv mtp: ref"; python3 equiv_q4.py configs/q4-mtp1-d2t64-ref.json logs/eq-ref-mtp.json | tail -1
say "equiv mtp: nuevo frente a ref"; python3 equiv_q4.py configs/q4-mtp1-fuse.json logs/eq-new-mtp.json logs/eq-ref-mtp.json
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $*"; python3 bench_llama.py run configs/$1.json "${@:2}" 2>&1 | grep -E '^[0-9:]+ (RAM|dec_short|pp_|healthy)|entorno|Error|error' ; }
for c in q4-mtp1-d2t64-ref q4-mtp1-fuse q4-mtp1-d2t64-ref q4-mtp1-fuse q4-base-ref q4-base-fuse; do b $c --long 49152; done
python3 - <<'PY2'
import json
for l in list(open("ledger.jsonl"))[-6:]:
    r = json.loads(l); print(r["name"], "dec", r.get("dec_short"), "acc", r.get("draft_accept"), "pp16K", r.get("pp_16384"), "dec16K", r.get("dec_16384"),
        "pp48K", r.get("pp_49152"), "dec48K", r.get("dec_49152"), "mem", r.get("mem_gib"), "needles", r.get("needles_16384"), r.get("needles_49152"), r.get("flags"))
PY2
say "QUEUE_DONE fuse-ab"
