#!/usr/bin/env bash
# Calificación de la build publicada con los parches 0017-0018 y el serve.sh nuevo (best q4-best-nmax3 sin lipp):
# install.sh en el checkout limpio, equivalencia greedy con el best, y upstream / repo / upstream / repo
# con --long 49152 y el bench agéntico a 32K y 48K. RAM < 60 °C por fase.
cd "$(dirname "$0")"; HERE=$PWD; ulimit -c 0
C=~/Documentos/qwen4-cleanbuild
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
export COOL_C=55 COOL_PHASE_C=60
env_ok() { [ "$(cat /sys/firmware/acpi/platform_profile)" = performance ] && [ "$(cat /sys/devices/platform/qc71_laptop/performance_mode)" = 3 ] && ! pgrep -x brave >/dev/null && ! systemctl -q is-active clamscan-weekly.service; }
say "install.sh en $C/repo"
{ cd $C/repo && git pull -q --ff-only && MODEL_DIR=$C/models ./install.sh; } > logs/publish2-install.log 2>&1 || { say "INSTALL FALLÓ (logs/publish2-install.log)"; exit 1; }
cd "$HERE"
grep -E 'Applying|already has|Done' logs/publish2-install.log | tail -3
[ "$(git -C $C/repo/llama.cpp log --oneline a274a39..HEAD | wc -l)" = 18 ] || { say "la rama limpia no tiene 18 parches"; exit 1; }
systemctl --user stop power-profile-auto
bash ./telemetry.sh >> logs/telemetry.csv 2>/dev/null & TELE=$!
./mem-guard.sh & GUARD=$!
trap 'kill $TELE $GUARD; systemctl --user start power-profile-auto; say "telemetría parada, power-profile-auto arrancado"' EXIT
env_ok || { say "ABORTO: entorno no válido"; exit 1; }
say "equiv clean frente a best n_max 3 (eq-lippoff)"; python3 equiv_q4.py configs/q4-clean.json logs/eq-clean2.json logs/eq-lippoff.json 2>&1 | grep -E 'IGUAL|DIFIERE|hecho'
b() { env_ok || say "AVISO: entorno cambiado antes de $1"; say "bench $1"; python3 bench_llama.py run configs/$1.json --long 49152 --agent 32768,49152 2>&1 | grep -E '^[0-9:]+ (agent|healthy|dec_|pp_|long|mem|needle)|entorno|Error|error' ; }
for c in q4-upstream q4-clean q4-upstream q4-clean; do b $c; done
say "QUEUE_DONE publish2"
