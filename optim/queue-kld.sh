#!/usr/bin/env bash
# KLD del traspaso NPU -> llama.cpp en 129 posiciones por documento (q2k/q8k/q16k), frente al ruido propio del motor.
# 1) Volcados nuevos de FLM (con mlock + vm.compact_unevictable_allowed=0): own (pesos y xclbin de FLM) y shared ×2
#    (expertos del GGUF UD fusionado en un memfd, xclbin GGUF). 2) llama.cpp q4-best-hq4: native, split, own, shared1,
#    shared2 y los volcados viejos (shx3/shared, antes del arreglo). 3) Suelos: otro proceso con la misma config y ub 512.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say "lock tomado; $(free -g | awk '/Mem/{print "avail " $7 " GiB"}'); compact_unevictable_allowed=$(cat /proc/sys/vm/compact_unevictable_allowed)"
[ "$(cat /proc/sys/vm/compact_unevictable_allowed)" = 0 ] || { say "ABORTO: vm.compact_unevictable_allowed != 0"; exit 1; }
Q=$HOME/Documentos/qwen4
BIN=$Q/fastflowlm/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin
FLM_MODEL=$HOME/flm-models/models/Qwen4-35B-A3B-NPU2
XCL=/opt/fastflowlm/share/flm/xclbins/Qwen4-35B-A3B-NPU2
FUSED=$HOME/.lmstudio/models/qwen4-test/Qwen4-35B-A3B-UD-Q4_K_XL-fused.gguf
PY=$Q/.venv/bin/python
H=$PWD/handoff/kld
mkdir -p $H/own $H/shared1 $H/shared2 logs/kld
cp handoff/q_ids.json $H/
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
NAME=flm-kld
trap 'podman stop -t 5 $NAME >/dev/null 2>&1; pkill -x llama-server; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
need() { local a; a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge "$1" ] || { say "ABORTO: $a GiB disponibles, hacen falta $1"; exit 1; }; }
run() {   # run TAG own|shared PREFILL_XCLBIN
  local tag=$1 mode=$2 pre=$3 pfx=()
  local podman=(podman run --rm --init --name $NAME --network none --device /dev/accel/accel0 --ulimit memlock=-1:-1
    --group-add keep-groups --security-opt label=disable -v $FLM_MODEL:/model:ro -v $H:/h -v $BIN:/b:ro)
  if [ $mode = shared ]; then
    need 30; podman+=(-e Q4M_SHARED_MANIFEST=/h/manifest.json)
    pfx=($PY -I $Q/tools/flm_shared_launch.py --gguf $FUSED --manifest $H/manifest.json --)
  else need 26; fi
  say "$tag: avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
  "${pfx[@]}" "${podman[@]}" localhost/flm-dev:1.0.16 \
    /b/q4m_run --chunk 2048 --max-len 32768 --npu $XCL/decode.xclbin --prefill "$pre" --dump /h/$tag /model /h/q_ids.json \
    > logs/kld/flm-$tag.log 2>&1
  say "$tag: rc $?; $(grep -c dump: logs/kld/flm-$tag.log) volcados; $(grep -ciE 'nan|non-finite' logs/kld/flm-$tag.log) líneas con nan"
  grep -h "dump:" logs/kld/flm-$tag.log
}
[ -f $H/own/q16k.snap ] && [ -z "$REDO_OWN" ] && say "own: reuso los volcados" || run own own $XCL/prefill_overlay.xclbin
run shared1 shared /b/prefill_overlay_gguf.xclbin
run shared2 shared /b/prefill_overlay_gguf.xclbin
for q in q2k q8k q16k; do cmp -s $H/shared1/$q.snap $H/shared2/$q.snap && say "$q: shared repetible byte a byte" || say "$q: shared DISTINTO entre ejecuciones"; done
need 40
say "llama ub2048: native split own shared1 shared2 oldshared"
$PY -I kld_handoff.py collect configs/q4-best-hq4.json logs/kld/main.json native split own=$H/own shared1=$H/shared1 \
  shared2=$H/shared2 oldshared=$PWD/handoff/shx3/shared 2>&1 | grep -v Warning
say "llama ub2048, otro proceso: native"
$PY -I kld_handoff.py collect configs/q4-best-hq4.json logs/kld/proc2.json native 2>&1 | grep -v Warning
say "llama ub512: native"
$PY -I kld_handoff.py collect configs/q4-best-hq4-ub512.json logs/kld/ub512.json native 2>&1 | grep -v Warning
$PY -I kld_handoff.py report logs/kld/main.json logs/kld/proc2.json logs/kld/ub512.json 2>&1 | grep -v Warning
say "QUEUE_DONE kld"
