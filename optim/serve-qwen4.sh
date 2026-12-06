#!/usr/bin/env bash
# Qwen4-35B-A3B (Unsloth UD-Q4_K_XL, rev 85a5118) con llama-server upstream (Vulkan).
# Base: comando recomendado por Unsloth. Variables por entorno; args extra al final.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL}"
MODEL="${MODEL:-$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
LLAMA_SERVER="${LLAMA_SERVER:-$(dirname "$(readlink -f "$0")")/../llama.cpp/build/bin/llama-server}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"
CTX="${CTX:-65536}"
NGL="${NGL:-999}"
PARALLEL="${PARALLEL:-1}"

# Muestreo recomendado por Qwen (modo thinking).
exec "$LLAMA_SERVER" \
  -m "$MODEL" \
  --alias qwen4-35b-a3b \
  --host "$HOST" --port "$PORT" \
  --jinja \
  -c "$CTX" -ngl "$NGL" -np "$PARALLEL" \
  -fa on \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  "$@"
