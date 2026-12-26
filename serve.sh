#!/usr/bin/env bash
# Start llama-server with the best measured configuration: patched Vulkan build, Qwen4-35B-A3B UD-Q4_K_XL, MTP draft
# with the CodeMTP head (adaptive depth: 1 token always, a 2nd and 3rd when p >= 0.35) and the 64K draft vocabulary,
# sparse attention in prefill and 2048-token batches.
# OpenAI-compatible API at http://$HOST:$PORT/v1, model alias "qwen4-35b-a3b".
# Override with environment variables, e.g.  CTX=32768 PORT=8091 ./serve.sh
# Extra arguments are passed to llama-server.
#
# MODE=hybrid ./serve.sh: two agents at once, long prefills on the NPU (FastFlowLM) while the other agent keeps decoding
# on the iGPU. Experimental, needs HYBRID=1 ./install.sh first; see "Hybrid mode" in README.md.
#   HYBRID_SLOTS=4     agents (llama-server slots); CTX is split between them.
#   HYBRID_SHARED=1    one copy of the routed experts for both engines (MODEL must be the fused GGUF of
#                      optim/fuse_gate_up.py) and the NPU reads llama.cpp's token and n-gram tables (IQ4_NL) from it.
#
# MODE=agents ./serve.sh: several agents at once on the iGPU alone, one slot each. Prompts that arrive together and
# start with the same tokens (the tools and system prompt of one client) get that prefix prefilled once: one slot
# prefills it and the others restore it (tools/hybrid_proxy.py --no-npu). 4 agents with a 19K-token common prefix:
# 373 s against 492 s (optim/PLAN.md, 26-dic).
#   AGENT_SLOTS=4      agents (llama-server slots); CTX is split between them (4 x 56K by default).
#   SHARE_MIN=4096     fewest common prefix tokens worth one shared prefill; 0 turns it off.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HERE/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HERE/models}"
MODEL="${MODEL:-$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"
MODE="${MODE:-normal}"
case "$MODE" in
  normal) CTX="${CTX:-65536}" ;;
  hybrid) CTX="${CTX:-32768}" ;;   # split between the slots (2 x 16K); 64K does not fit unless HYBRID_SHARED=1
  agents) CTX="${CTX:-229376}" ;;  # split between the slots (4 x 56K)
  *) echo "MODE must be normal, agents or hybrid" >&2; exit 2 ;;
esac

# MTP draft: CodeMTP head (patch 0012) + d2t table (patch 0002), both loaded as extra shards in one --shard option.
# The d2t draft LM head is Q4_K (requantized from Q6_K): copy and long-context decode +2–3 %, prose −1 %.
SHARDS="${SHARDS:-$MODEL_DIR/qwen4-d2t-64k-q4_K.gguf,$MODEL_DIR/qwen4-codemtp-blk40-q8_0.gguf}"
SPEC=(--spec-type draft-mtp --spec-draft-n-max "${DRAFT_MAX:-5}" --spec-draft-p-min 0.35 --shard "$SHARDS")
[ "${MTP:-1}" = 0 ] && SPEC=()
export LLAMA_SPEC_P_MIN_FROM="${LLAMA_SPEC_P_MIN_FROM:-1}"      # the 1st draft token always, the next only if p >= 0.35
# Up to 5 draft tokens (patch 0030): position thresholds, the 4th and 5th only after a verify that accepted >= 2 tokens
# (copy and code runs, not prose), expert lists for the 6-token verify. Copy +8 %, code +2 %, prose unchanged.
export LLAMA_SPEC_P_MIN_POS="${LLAMA_SPEC_P_MIN_POS:-0,0.35,0.35,0.7,0.85}"
export LLAMA_SPEC_P_CONT_POS="${LLAMA_SPEC_P_CONT_POS:-0,0,0.6,0.7}"
export LLAMA_SPEC_DEEP_FROM="${LLAMA_SPEC_DEEP_FROM:-3}"
export LLAMA_SPEC_DEEP_ACC="${LLAMA_SPEC_DEEP_ACC:-2}"
export GGML_VK_MMV_ID_LIST_MAX_N="${GGML_VK_MMV_ID_LIST_MAX_N:-8}"
export LLAMA_MTP_HNORM_GLOBAL="${LLAMA_MTP_HNORM_GLOBAL:-1}"    # MTP hnorm over all streams, as CodeMTP was trained

# Memory: the per-layer token table (10.7 GiB) stays on the CPU and is read lazily from the mmapped file
# (32.5 GiB in use with the 2048-token batches, 10.7 GiB more without it). LOW_MEMORY=0 loads it into RAM.
# (one -ot only: a second one replaces the first)
OT=per_layer_token_embd=CPU
if [ "$MODE" = hybrid ] && [ "${HYBRID_SHARED:-0}" = 1 ]; then
  OT="$OT,ffn_(gate_up|down)_exps=Vulkan0_Shared"   # the routed experts in a memfd the NPU engine maps (patch 0031)
fi
MEM=(-ot "$OT" --lazy-mode on)
[ "${LOW_MEMORY:-1}" = 0 ] && MEM=(-ot "$OT")

# Expert matmuls of the 3-token MTP verify: one dispatch per token for the down matrices (k=512), +1.2 % decode.
export GGML_VK_MMV_ID_DEDUP_N3_MIN_K="${GGML_VK_MMV_ID_DEDUP_N3_MIN_K:-1024}"
# 4 GiB Vulkan sub-allocation blocks: the 64K compute buffer fits in large chunks.
export GGML_VK_SUBALLOCATION_BLOCK_SIZE="${GGML_VK_SUBALLOCATION_BLOCK_SIZE:-4294967296}"
# Prefill: attention reads only the KV positions the indexer selected once the context passes 8K (patch 0018),
# four tokens share one gather on the flip shader (patch 0021); the indexer scores the pooled keys in place (patch 0017).
export GGML_VK_FA_SPARSE_PREFILL="${GGML_VK_FA_SPARSE_PREFILL:-8192}"
export GGML_VK_FA_SPARSE_TILE="${GGML_VK_FA_SPARSE_TILE:-4}"
export LLAMA_QSA_INDEXER_ROWS="${LLAMA_QSA_INDEXER_ROWS:-1}"
# MTP verify: the 2-4 tokens share one sparse attention gather (patch 0024); the pooled keys sit in rotated rows,
# so the indexer reads them from more DRAM channels, and 16 lanes score each key (patch 0025). About -1.2 ms per step.
export GGML_VK_FA_SPARSE_VERIFY="${GGML_VK_FA_SPARSE_VERIFY:-1}"
export LLAMA_QSA_REP_ROTATE="${LLAMA_QSA_REP_ROTATE:-1}"
export GGML_VK_LI_CL="${GGML_VK_LI_CL:-2}"
# Prefill: a batch with no output rows only fills the MTP layer caches (patch 0026); the PLE conv runs as one dilated
# SSM_CONV in f32 (patch 0027). +2-4 % prefill.
export LLAMA_MTP_KV_ONLY="${LLAMA_MTP_KV_ONLY:-1}"
export LLAMA_PLE_CONV_SSM="${LLAMA_PLE_CONV_SSM:-1}"
# Prefill: the GDN conv reads its state window and the new tokens in place, without the CONCAT copy (patch 0028).
export GGML_VK_CONV_CAT="${GGML_VK_CONV_CAT:-1}"
# Prefill: the sparse attention builds its token list from the indexer picks, without the 168 MB QSA mask (patch 0029).
export GGML_VK_FA_SPARSE_LIST="${GGML_VK_FA_SPARSE_LIST:-1}"
# 2048-token batches: fewer passes over the experts, +17 % prefill at 32-48K, +1.45 GiB. UBATCH=512 saves the memory.
UB="${UBATCH:-2048}"
export LD_LIBRARY_PATH="$LLAMA_DIR/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Recommended sampling for Qwen4 (thinking mode).
LLAMA=("$LLAMA_DIR/build/bin/llama-server" -m "$MODEL" --alias qwen4-35b-a3b --jinja
  -c "$CTX" -ngl 999 -fa on -b "$UB" -ub "$UB" "${MEM[@]}" "${SPEC[@]}"
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
[ "$MODE" = normal ] && exec "${LLAMA[@]}" --host "$HOST" --port "$PORT" -np 1 "$@"
# Hybrid mode: no host prompt cache. llama-server keeps the prompts its slots drop in RAM (8 GiB by default), and the
# proxy already sends each conversation back to its slot. Measured with 4 agents: 12.1 GiB available at the lowest
# point against 2.2 GiB, same task time. CACHE_RAM=8192 brings it back (more conversations than slots).
LLAMA+=(--cache-ram "${CACHE_RAM:-0}")

if [ "$MODE" = agents ]; then
  SLOTS="${AGENT_SLOTS:-4}"
  INNER_PORT="${INNER_PORT:-$((PORT + 1))}"
  STATE_DIR="${STATE_DIR:-$HERE/.hybrid-state}"   # the shared prefix as a slot file (0.7 GB for 19K tokens); on disk
  mkdir -p "$STATE_DIR"
  rm -f "${STATE_DIR:?}"/share*.bin
  PY="$HERE/.venv/bin/python"; [ -x "$PY" ] || PY=python3
  "${LLAMA[@]}" --host 127.0.0.1 --port "$INNER_PORT" -np "$SLOTS" --slot-save-path "$STATE_DIR" "$@" &
  LLAMA_PID=$!
  PROXY_PID=
  trap 'kill $PROXY_PID $LLAMA_PID 2>/dev/null; wait $PROXY_PID $LLAMA_PID 2>/dev/null' EXIT
  trap 'exit 130' INT TERM
  "$PY" -I "$HERE/tools/hybrid_proxy.py" --listen "$HOST:$PORT" --upstream "http://127.0.0.1:$INNER_PORT" \
    --slots "$SLOTS" --state-dir "$STATE_DIR" --no-npu --share-min "${SHARE_MIN:-4096}" &
  PROXY_PID=$!
  wait $PROXY_PID
  exit
fi

# Hybrid mode: llama-server with 2 slots on an inner port, the NPU prefill engine (q4m_run --serve, in the FastFlowLM
# container) and tools/hybrid_proxy.py on $PORT, which sends a long new prompt to the NPU while the other slot decodes.
die() { echo "error: $*" >&2; exit 1; }
FLM_VERSION="${FLM_VERSION:-1.0.17}"   # install.sh has the same version
FLM_DIR="${FLM_DIR:-$HERE/fastflowlm-$FLM_VERSION}"
Q4M_BIN="${Q4M_BIN:-$FLM_DIR/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin}"
FLM_MODEL="${FLM_MODEL:-$MODEL_DIR/flm/models/Qwen4-35B-A3B-NPU2}"
XCL=/opt/fastflowlm/share/flm/xclbins/Qwen4-35B-A3B-NPU2
# FLM_XCL_DIR: the xclbins of another FastFlowLM version (its src/xclbins/Qwen4-35B-A3B-NPU2) instead of the image's.
XCL_OPT=(); [ -n "${FLM_XCL_DIR:-}" ] && { XCL=/x; XCL_OPT=(-v "$FLM_XCL_DIR:/x:ro"); }
[ -x "$Q4M_BIN/q4m_run" ] || die "no $Q4M_BIN/q4m_run: run HYBRID=1 ./install.sh first"
[ -f "$FLM_MODEL/model.q4nx" ] || die "no FastFlowLM weights in $FLM_MODEL (HYBRID=1 ./install.sh, or set FLM_MODEL)"
[ -e /dev/accel/accel0 ] || die "no NPU at /dev/accel/accel0 (amdxdna driver; the IOMMU must be on)"
# Memory: the two engines pin about 51 GB (llama.cpp GTT 30 GB, FastFlowLM's locked buffers 21 GB) that cannot go to
# swap; zram swap also lives in RAM. Measured on 2026-12-24: 49 GiB available at start left 2-4 GiB during a handoff.
AVAIL=$(awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo)
if [ "$AVAIL" -lt "${HYBRID_MIN_GIB:-50}" ]; then
  echo "warning: $AVAIL GiB available, the hybrid mode needs about 50 GiB; close large programs first:" >&2
  ps -eo rss,comm --sort=-rss | awk 'NR > 1 && NR <= 6 {printf "  %5.1f GiB %s\n", $1 / 1048576, $2}' >&2
fi
INNER_PORT="${INNER_PORT:-$((PORT + 1))}"
STATE_DIR="${STATE_DIR:-$HERE/.hybrid-state}"   # slot files, 0.2-2 GB each while a handoff runs; on disk, not tmpfs
mkdir -p "$STATE_DIR"
rm -f "${STATE_DIR:?}"/req.json "${STATE_DIR:?}"/*.snap "${STATE_DIR:?}"/*.bin "${STATE_DIR:?}"/*manifest.json
SLOTS="${HYBRID_SLOTS:-2}"
# longest prompt for the NPU: its buffers are sized for it (HYBRID_NPU_MAX, 32768 by default, never above a slot)
NPU_MAX=$((CTX / SLOTS)); [ "$NPU_MAX" -gt "${HYBRID_NPU_MAX:-32768}" ] && NPU_MAX="${HYBRID_NPU_MAX:-32768}"
PREFILL_XCL="$XCL/prefill_overlay.xclbin"
FLM_PRE=(); FLM_OPT=()
if [ "${HYBRID_SHARED:-0}" = 1 ]; then
  # Shared experts: llama-server keeps them in a memfd and publishes a manifest; the launcher hands the memfd to the
  # NPU engine, which reads them with the GGUF overlay. The NPU engine also reads the token embedding and the n-gram
  # table of the same GGUF, so its prefill starts from the same input rows as llama.cpp (optim/PLAN.md, 25-dic).
  [ -f "$Q4M_BIN/prefill_overlay_gguf.xclbin" ] || die "no GGUF overlay in $Q4M_BIN (HYBRID=1 ./install.sh with the aie-build image)"
  [ "$(cat /proc/sys/vm/compact_unevictable_allowed)" = 0 ] \
    || die "vm.compact_unevictable_allowed must be 0 (memory compaction corrupts the NPU's reads of the shared experts)"
  mapfile -t OFFS < <("$HERE/.venv/bin/python" -I "$HERE/tools/gguf_offsets.py" "$MODEL" token_embd.weight:IQ4_NL per_layer_token_embd.weight:IQ4_NL)
  [ "${#OFFS[@]}" = 2 ] || die "$MODEL: token_embd / per_layer_token_embd are not IQ4_NL tensors of one file (use the fused GGUF)"
  export GGML_VK_SHARED_EXPERTS="$STATE_DIR/llama-manifest.json"
  PREFILL_XCL=/b/prefill_overlay_gguf.xclbin
  FLM_PRE=("$HERE/.venv/bin/python" -I "$HERE/tools/flm_shared_launch.py" --from "$GGML_VK_SHARED_EXPERTS"
           --manifest "$STATE_DIR/manifest.json" --)
  FLM_OPT=(-v "$MODEL:/ud.gguf:ro" -e Q4M_SHARED_MANIFEST=/h/manifest.json
           -e "Q4M_EMBD_IQ4NL=/ud.gguf,${OFFS[0]}" -e "Q4M_PLE_IQ4NL=/ud.gguf,${OFFS[1]}")
fi
# CPU split measured on the Ryzen AI 9 365: llama.cpp on the Zen5 cores, the NPU engine on all 20 threads (its attention
# and delta rule run on the CPU). FLM_CPUS=4-9,14-19 (Zen5c only) keeps more decode speed and delays the handoff.
LLAMA_CPUS="${LLAMA_CPUS:-0-3,10-13}"
FLM_CPUS="${FLM_CPUS:-0-19}"
NAME="qwen4-npu-$PORT"
taskset -c "$LLAMA_CPUS" "${LLAMA[@]}" --host 127.0.0.1 --port "$INNER_PORT" -np "$SLOTS" --slot-save-path "$STATE_DIR" \
  -t 4 -tb 8 "$@" &
LLAMA_PID=$!
PROXY_PID=
# The proxy runs in the background and the shell waits for it: a TERM sent to serve.sh alone (not to its process group)
# then runs the trap at once instead of after the proxy exits.
trap 'podman stop -t 5 "$NAME" >/dev/null 2>&1; kill $PROXY_PID $LLAMA_PID 2>/dev/null; wait $PROXY_PID $LLAMA_PID 2>/dev/null' EXIT
trap 'exit 130' INT TERM
"$HERE/.venv/bin/python" -I "$HERE/tools/hybrid_proxy.py" --listen "$HOST:$PORT" \
  --upstream "http://127.0.0.1:$INNER_PORT" --slots "$SLOTS" --state-dir "$STATE_DIR" \
  --npu-min "${NPU_MIN:-4096}" --npu-max "$NPU_MAX" --npu-bias "${NPU_BIAS:-0.67}" --gather "${NPU_GATHER:-0.1}" --npu-job "${NPU_JOB:-5}" \
  --npu-rate "${NPU_RATE:-340}" --igpu-rate "${IGPU_RATE:-400}" -- \
  "${FLM_PRE[@]}" podman run --rm --init --name "$NAME" --network none --device /dev/accel/accel0 --ulimit memlock=-1:-1 \
    --group-add keep-groups --security-opt label=disable \
    -v "$FLM_MODEL:/model:ro" -v "$STATE_DIR:/h" -v "$Q4M_BIN:/b:ro" "${XCL_OPT[@]}" "${FLM_OPT[@]}" "localhost/flm-dev:$FLM_VERSION" \
    taskset -c "$FLM_CPUS" /b/q4m_run --serve /h --chunk 2048 --max-len "$NPU_MAX" \
      --npu "$XCL/decode.xclbin" --prefill "$PREFILL_XCL" /model &
PROXY_PID=$!
wait $PROXY_PID
