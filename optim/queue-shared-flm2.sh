#!/usr/bin/env bash
# Pesos compartidos, paso 2b: xclbin GGUF actual (escalas más rápidas): velocidad ×2 con la herramienta de prueba y una
# ejecución contra el memfd real de llama-server (q4-best-c32-z5-fused-shared, GGML_VK_SHARED_EXPERTS).
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
say "lock tomado; $(free -g | awk '/Mem/{print "avail " $7 " GiB"}')"
Q=$HOME/Documentos/qwen4
BIN=$Q/fastflowlm/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin
OVL=$Q/fastflowlm/flm-dev-kit/FLM_Xclbin/Qwen4/prefill_overlay
FLM_MODEL=$HOME/flm-models/models/Qwen4-35B-A3B-NPU2
XCL=/opt/fastflowlm/share/flm/xclbins/Qwen4-35B-A3B-NPU2
FUSED=$HOME/.lmstudio/models/qwen4-test/Qwen4-35B-A3B-UD-Q4_K_XL-fused.gguf
PY=$Q/.venv/bin/python
H=$PWD/handoff/shx
mkdir -p $H/warm $H/s3a $H/s3b $H/real
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
NAME=flm-shx; MW=
trap 'podman stop -t 5 $NAME >/dev/null 2>&1; pkill -x llama-server; [ -n "$MW" ] && kill $MW; systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
memwatch() {
  echo "time,avail_mib,shmem_mib,mlocked_mib,pin_mib,lck_mib,anon_mib,file_mib,shm_mib,llama_shm_mib"
  while true; do
    p=$(pgrep -x q4m_run | head -1); s=",,,,"
    [ -n "$p" ] && s=$(awk '/^VmPin|^VmLck|^RssAnon|^RssFile|^RssShmem/{v[$1]=int($2/1024)} END{printf "%s,%s,%s,%s,%s", v["VmPin:"], v["VmLck:"], v["RssAnon:"], v["RssFile:"], v["RssShmem:"]}' /proc/$p/status 2>/dev/null)
    l=$(pgrep -x llama-server | head -1); ls=; [ -n "$l" ] && ls=$(awk '/^RssShmem/{print int($2/1024)}' /proc/$l/status 2>/dev/null)
    a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    echo "$(date +%T),$a,$(awk '/^Shmem:/{print int($2/1024)}' /proc/meminfo),$(awk '/^Mlocked:/{print int($2/1024)}' /proc/meminfo),$s,$ls"
    [ "$a" -lt 1536 ] && { echo "$(date +%T) memwatch: MemAvailable $a MiB, paro $NAME" >&2; podman stop -t 2 $NAME >/dev/null 2>&1; }
    timeout 1 tail -f /dev/null
  done
}
need() { local a; a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge "$1" ] || { say "ABORTO: $a GiB, hacen falta $1"; exit 1; }; }
cp $OVL/build/xclbins/overlay.xclbin $BIN/prefill_overlay_gguf.xclbin; say "xclbin GGUF: $(sha256sum < $BIN/prefill_overlay_gguf.xclbin | cut -c1-16)"
PODMAN=(podman run --rm --init --name $NAME --network none --device /dev/accel/accel0 --ulimit memlock=-1:-1 --group-add keep-groups
  --security-opt label=disable -e Q4M_NPU_PROF=1 -e Q4M_SHARED_MANIFEST=/h/manifest.json -v $FLM_MODEL:/model:ro -v $H:/h -v $BIN:/b:ro
  localhost/flm-dev:1.0.16 /b/q4m_run --chunk 2048 --max-len 32768 --npu $XCL/decode.xclbin --prefill /b/prefill_overlay_gguf.xclbin)
# run TAG KEYS...: herramienta de prueba (memfd copiado del GGUF)
run() {
  local tag=$1; shift; need 30
  memwatch > logs/memwatch-shx-$tag.csv 2>/dev/null & MW=$!
  say "$tag: avail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
  $PY -I $Q/tools/flm_shared_launch.py --gguf $FUSED --manifest $H/manifest.json -- "${PODMAN[@]}" --dump /h/$tag /model /h/q_ids.json /dev/null "$@" > logs/shx-$tag.log 2>&1
  kill $MW; MW=
  grep -E "dump:|exp_gu|exp_dn|error|q4m_run:" logs/shx-$tag.log
}
# el primer proceso con un xclbin distinto del anterior da NaN esporádicos (ver PLAN): uno de calentamiento
run warm q2k
run s3a q2k q8k q16k
run s3b q2k q8k q16k
need 40
memwatch > logs/memwatch-shx-real.csv 2>/dev/null & MW=$!
say "real: llama-server con expertos en memfd + FLM sobre su memfd"
python3 shared_flm_real.py configs/q4-best-c32-z5-fused-shared.json $H/llama-manifest.json $H/manifest.json -- \
  "${PODMAN[@]}" --dump /h/real /model /h/q_ids.json /dev/null q2k q8k q16k > logs/shx-real.log 2>&1
kill $MW; MW=
grep -E "llama-server pid|flm_shared|dump:|exp_gu|exp_dn|error|q4m_run:|flm rc" logs/shx-real.log
for q in q2k q8k q16k; do
  for t in s3b real shared2; do cmp -s $H/s3a/$q.snap $H/$t/$q.snap && r=igual || r=DISTINTO; echo "$q s3a vs $t: $r"; done
done
say "QUEUE_DONE shx2"
