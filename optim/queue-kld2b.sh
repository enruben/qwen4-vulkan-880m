#!/usr/bin/env bash
# kld2, parte B: volcados de FLM (expertos UD compartidos) con sus tablas y con las tablas IQ4_NL del GGUF UD
# (Q4M_EMBD_IQ4NL / Q4M_PLE_IQ4NL, q4m_run de build/qwen4_moe_npu_ud), y recorrido de todas las variantes en llama.cpp.
#   STEPS="flm walk"  VARIANTS="shud sh"  (por defecto todo)
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
[ "$(cat /proc/sys/vm/compact_unevictable_allowed)" = 0 ] || { say "ABORTO: vm.compact_unevictable_allowed != 0"; exit 1; }
Q=$HOME/Documentos/qwen4
BIN=$Q/fastflowlm/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu_ud/bin
FLM_MODEL=$HOME/flm-models/models/Qwen4-35B-A3B-NPU2
XCL=/opt/fastflowlm/share/flm/xclbins/Qwen4-35B-A3B-NPU2
FUSED=$HOME/.lmstudio/models/qwen4-test/Qwen4-35B-A3B-UD-Q4_K_XL-fused.gguf
EMBD=/ud.gguf,24433700864; PLE=/ud.gguf,24719765504
PY="$Q/.venv/bin/python -I"
H=$PWD/handoff/kld2
NAME=flm-kld2
STEPS=${STEPS:-flm walk}; VARIANTS=${VARIANTS:-shud sh}
trap 'podman stop -t 5 $NAME >/dev/null 2>&1; say "limpieza hecha"' EXIT
need() { local a; a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge "$1" ] || { say "ABORTO: $a GiB disponibles, hacen falta $1"; exit 1; }; }
run() {   # run TAG IDS.json [-e VAR=...]...
  local tag=$1 ids=$2; shift 2
  need 30; mkdir -p $H/$tag
  say "$tag: avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB, disco $(df -BG --output=avail . | tail -1)"
  $PY $Q/tools/flm_shared_launch.py --gguf $FUSED --manifest $H/manifest.json -- \
    podman run --rm --init --name $NAME --network none --device /dev/accel/accel0 --ulimit memlock=-1:-1 \
    --group-add keep-groups --security-opt label=disable -v $FLM_MODEL:/model:ro -v $H:/h -v $BIN:/b:ro -v $FUSED:/ud.gguf:ro \
    -e Q4M_SHARED_MANIFEST=/h/manifest.json "$@" localhost/flm-dev:1.0.16 \
    /b/q4m_run --chunk 2048 --max-len 32768 --npu $XCL/decode.xclbin --prefill /b/prefill_overlay_gguf.xclbin --dump /h/$tag /model /h/$ids \
    > logs/kld2/flm-$tag.log 2>&1
  say "$tag: rc $?; $(grep -c dump: logs/kld2/flm-$tag.log) volcados; $(grep -ciE 'nan|non-finite' logs/kld2/flm-$tag.log) líneas con nan; $(grep -c 'IQ4_NL' logs/kld2/flm-$tag.log) tablas IQ4_NL"
  grep -h "dump:\|rror" logs/kld2/flm-$tag.log
}
$PY - <<'PYE'
import json
d = json.load(open('handoff/kld2/docs.json'))
json.dump({k: d[k] for k in ('q4k', 'p12k', 'q32k')}, open('handoff/kld2/docs-new.json', 'w'))
json.dump({k: d[k] for k in ('q2k', 'q8k', 'q16k')}, open('handoff/kld2/docs-old.json', 'w'))
PYE
if [[ " $STEPS " == *" flm "* ]]; then
  for v in $VARIANTS; do case $v in
    shud)  run shud docs.json -e Q4M_EMBD_IQ4NL=$EMBD -e Q4M_PLE_IQ4NL=$PLE ;;
    sh)    run sh docs-new.json; for d in q2k q8k q16k; do ln -sf $PWD/handoff/kld/shared1/$d.snap $H/sh/$d.snap; done ;;
    shemb) run shemb docs-old.json -e Q4M_EMBD_IQ4NL=$EMBD ;;
    shple) run shple docs-old.json -e Q4M_PLE_IQ4NL=$PLE ;;
    *) run $v ${IDS:-docs-old.json} $EXTRA ;;
  esac; done
fi
if [[ " $STEPS " == *" walk "* ]]; then
  need 40
  WV=${WALK:-"ref=$H/states/{doc}-ref.bin c1500s=$H/states/{doc}-c1500.bin ub512=$H/states/{doc}-ub512.bin f32=$H/states/{doc}-f32.bin own=$PWD/handoff/kld/own/{doc}.snap sh=$H/sh/{doc}.snap shud=$H/shud/{doc}.snap"}
  $PY kld2.py walk configs/q4-best-hq4.json ${OUT:-$H/walk-main.json} $WV 2>&1 | grep -v Warning
fi
say "QUEUE_DONE kld2b"
