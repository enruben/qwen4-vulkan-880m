#!/usr/bin/env bash
# Start llama-server with the best measured configuration: patched Vulkan build, Qwen4-35B-A3B UD-Q4_K_XL, MTP draft
# with the CodeMTP head (adaptive depth: 1 token always, a 2nd and 3rd when p >= 0.35) and the 64K draft vocabulary,
# sparse attention in prefill and 2048-token batches.
# OpenAI-compatible API at http://$HOST:$PORT/v1, model alias "qwen4-35b-a3b".
# Override with environment variables, e.g.  CTX=32768 PORT=8091 ./serve.sh
# Extra arguments are passed to llama-server.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HERE/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HERE/models}"
MODEL="${MODEL:-$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"
CTX="${CTX:-65536}"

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
MEM=(-ot per_layer_token_embd=CPU --lazy-mode on)
[ "${LOW_MEMORY:-1}" = 0 ] && MEM=(-ot per_layer_token_embd=CPU)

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
exec "$LLAMA_DIR/build/bin/llama-server" \
  -m "$MODEL" --alias qwen4-35b-a3b \
  --host "$HOST" --port "$PORT" --jinja \
  -c "$CTX" -ngl 999 -np 1 -fa on -b "$UB" -ub "$UB" \
  "${MEM[@]}" "${SPEC[@]}" \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  "$@"
