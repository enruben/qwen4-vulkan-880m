#!/usr/bin/env bash
# Calidad del traspaso FLM -> llama.cpp en 3 prompts: nativo flmlike, nativo UD (calibración), FLM restaurado.
cd "$(dirname "$0")"; ulimit -c 0
say() { echo "$(date +%T) $*"; }
exec 9>/tmp/inkling-hillclimb.lock; flock 9
PY=/tmp/claude-1000/s/545556973280/scratchpad/venv/bin/python
systemctl --user stop power-profile-auto; echo performance > /sys/firmware/acpi/platform_profile
trap 'systemctl --user start power-profile-auto; say "limpieza hecha"' EXIT
for q in q2k q8k q16k; do
  D=$PWD/handoff/$q
  say "$q nativo flmlike"; python3 handoff.py native configs/q4-flmlike-c32.json $D/prompt.txt $D 2>&1 | tail -2
  say "$q nativo UD"; python3 handoff.py native configs/q4-best-hq4.json $D/prompt.txt $D/ud 2>&1 | tail -2
done
$PY -I -c "
import json
d={q: json.load(open(f'handoff/{q}/ids.json'))['p'] for q in ('q2k','q8k','q16k')}
json.dump(d, open('handoff/q_ids.json','w'))"
say "FLM: prefill + volcado de los 3"
podman run --rm --network none --device /dev/accel/accel0 --ulimit memlock=-1:-1 --group-add keep-groups --security-opt label=disable \
  -v $HOME/flm-models/models/Qwen4-35B-A3B-NPU2:/model:ro -v $PWD/handoff:/h \
  -v /tmp/claude-1000/s/545556973280/scratchpad/flm/v1016/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin:/b:ro flm-dev:1.0.16 \
  /b/q4m_run --chunk 2048 --max-len 32768 --npu /opt/fastflowlm/share/flm/xclbins/Qwen4-35B-A3B-NPU2/decode.xclbin \
  --prefill /opt/fastflowlm/share/flm/xclbins/Qwen4-35B-A3B-NPU2/prefill_overlay.xclbin --dump /h /model /h/q_ids.json 2>&1 | grep dump
for q in q2k q8k q16k; do
  $PY -I -c "
import sys,json; sys.path.insert(0,'.'); import flm2llama as C
ids=json.load(open('handoff/$q/ids.json'))['p']['ids']; C.serialize('handoff/$q.snap', ids, 'handoff/$q/flm.bin')"
  say "$q restaurar FLM"; python3 handoff.py restore configs/q4-flmlike-c32.json flm.bin $PWD/handoff/$q flm 2>&1 | tail -3
done
say "QUEUE_DONE hq"
