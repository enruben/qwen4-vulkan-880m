#!/usr/bin/env bash
# Pesos compartidos, paso 3: kernel GGUF nuevo (reparto por núcleo, x permutada en gate|up, down en dq).
# Prefill + volcado de q2k/q8k/q16k con: un calentamiento (shared q2k), own (pesos y xclbin de FLM), shared ×2 (memfd del
# GGUF UD fusionado, xclbin GGUF), una comprobación Q4M_EXP_RERUN=1 (q2k) y own con el xclbin GGUF. Memoria cada segundo.
# Después: los volcados restaurados en llama.cpp UD (q4-best-hq4) frente al prefill nativo UD (handoff/q*/ud).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say "lock tomado; $(free -g | awk '/Mem/{print "avail " $7 " GiB"}')"
Q=$HOME/Documentos/qwen4
BIN=$Q/fastflowlm/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin
FLM_MODEL=$HOME/flm-models/models/Qwen4-35B-A3B-NPU2
XCL=/opt/fastflowlm/share/flm/xclbins/Qwen4-35B-A3B-NPU2
FUSED=$HOME/.lmstudio/models/qwen4-test/Qwen4-35B-A3B-UD-Q4_K_XL-fused.gguf
PY=$Q/.venv/bin/python
H=$PWD/handoff/shx3
mkdir -p $H/warm $H/own $H/shared $H/own-gx $H/shared2 $H/rerun logs
cp handoff/q_ids.json $H/
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
NAME=flm-shx3
MW=
trap 'podman stop -t 5 $NAME >/dev/null 2>&1; [ -n "$MW" ] && kill $MW; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT

# memoria cada segundo: MemAvailable, Shmem, Mlocked (sistema) y VmPin/VmLck/RssAnon/RssFile/RssShmem de q4m_run (MiB);
# para la ejecución si MemAvailable baja de 1,5 GiB
memwatch() {
  echo "time,avail_mib,shmem_mib,mlocked_mib,pin_mib,lck_mib,anon_mib,file_mib,shm_mib"
  while true; do
    p=$(pgrep -x q4m_run | head -1); s=",,,,"
    [ -n "$p" ] && s=$(awk '/^VmPin|^VmLck|^RssAnon|^RssFile|^RssShmem/{v[$1]=int($2/1024)} END{printf "%s,%s,%s,%s,%s", v["VmPin:"], v["VmLck:"], v["RssAnon:"], v["RssFile:"], v["RssShmem:"]}' /proc/$p/status 2>/dev/null)
    a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    echo "$(date +%T),$a,$(awk '/^Shmem:/{print int($2/1024)}' /proc/meminfo),$(awk '/^Mlocked:/{print int($2/1024)}' /proc/meminfo),$s"
    [ "$a" -lt 1536 ] && { echo "$(date +%T) memwatch: MemAvailable $a MiB, paro $NAME" >&2; podman stop -t 2 $NAME >/dev/null 2>&1; }
    timeout 1 tail -f /dev/null
  done
}

need() {   # GiB disponibles antes de una ejecución
  local a; a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ "$a" -ge "$1" ] || { say "ABORTO: $a GiB disponibles, hacen falta $1"; exit 1; }
}

# run TAG MODE(own|shared) PREFILL_XCLBIN [QUERIES...] (env: EXTRA, podman -e options)
run() {
  local tag=$1 mode=$2 pre=$3 pfx=(); shift 3; local qs=("$@"); [ ${#qs[@]} -gt 0 ] || qs=(/h/q_ids.json)
  memwatch > logs/memwatch-shx3-$tag.csv 2> >(tee -a logs/shx3-$tag.log >&2) & MW=$!
  local podman=(podman run --rm --init --name $NAME --network none --device /dev/accel/accel0 --ulimit memlock=-1:-1
    --group-add keep-groups --security-opt label=disable -e Q4M_NPU_PROF=1 $EXTRA
    -v $FLM_MODEL:/model:ro -v $H:/h -v $BIN:/b:ro)
  if [ $mode = shared ]; then
    need 30
    podman+=(-e Q4M_SHARED_MANIFEST=/h/manifest.json)
    pfx=($PY -I $Q/tools/flm_shared_launch.py --gguf $FUSED --manifest $H/manifest.json --)
  else
    need 26
  fi
  say "$tag: avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
  "${pfx[@]}" "${podman[@]}" localhost/flm-dev:1.0.16 \
    /b/q4m_run --chunk 2048 --max-len 32768 --npu $XCL/decode.xclbin --prefill "$pre" --dump /h/$tag /model "${qs[@]}" \
    >> logs/shx3-$tag.log 2>&1
  local rc=$?
  kill $MW; MW=
  say "$tag: rc $rc; $(grep -c dump: logs/shx3-$tag.log) volcados"
  grep -E "dump:|shared experts|GB of weights|flm_shared_launch|error|q4m_run:" logs/shx3-$tag.log | tail -8
}

# el xclbin GGUF recién compilado junto a q4m_run; q4m_run debe ser más nuevo que la cabecera del overlay que copia
OVL=$Q/fastflowlm/flm-dev-kit/FLM_Xclbin/Qwen4/prefill_overlay
GX=$BIN/prefill_overlay_gguf.xclbin
cp $OVL/build/xclbins/overlay.xclbin $GX && say "xclbin GGUF: $(sha256sum < $GX | cut -c1-16)"
[ $OVL/host/overlay_host.hpp -nt $BIN/q4m_run ] && { say "ABORTO: overlay_host.hpp cambió después de compilar q4m_run"; exit 1; }
run warm shared /b/prefill_overlay_gguf.xclbin /h/q_ids.json /dev/null q2k
run own own $XCL/prefill_overlay.xclbin
run shared shared /b/prefill_overlay_gguf.xclbin
run shared2 shared /b/prefill_overlay_gguf.xclbin
EXTRA="-e Q4M_EXP_RERUN=1" run rerun shared /b/prefill_overlay_gguf.xclbin /h/q_ids.json /dev/null q2k
grep -c "rerun layer" logs/shx3-rerun.log | sed 's/^/rerun: capas con diferencias o no finitos: /'
run own-gx own /b/prefill_overlay_gguf.xclbin
for q in q2k q8k q16k; do
  cmp -s $H/own/$q.snap $H/own-gx/$q.snap && say "$q: own con el xclbin GGUF idéntico byte a byte" || say "$q: own con el xclbin GGUF DISTINTO"
  cmp -s $H/shared/$q.snap $H/shared2/$q.snap && say "$q: shared repetible byte a byte" || say "$q: shared DISTINTO entre ejecuciones"
done
for t in own shared shared2 own-gx; do grep -h "dump:" logs/shx3-$t.log | sed "s/^/$t /"; done

# calidad: restaurar en llama.cpp UD frente al prefill nativo UD (handoff/q*/ud/native.json)
for q in q2k q8k q16k; do
  for tag in own shared; do
    $PY -I -c "
import sys,json; sys.path.insert(0,'$Q/tools'); import flm_state as C
ids=json.load(open('handoff/$q/ud/ids.json'))['p']['ids']; C.serialize('$H/$tag/$q.snap', ids, 'handoff/$q/ud/flm-$tag.bin')"
    need 30
    say "$q restaurar $tag en UD"; python3 handoff.py restore configs/q4-best-hq4.json flm-$tag.bin $PWD/handoff/$q/ud $tag 2>&1 | tail -3
    rm -f handoff/$q/ud/flm-$tag.bin
  done
done
say "QUEUE_DONE shx3"
