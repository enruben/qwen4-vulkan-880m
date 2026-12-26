#!/usr/bin/env bash
# Build the patched llama.cpp (Vulkan) and prepare Qwen4-35B-A3B with the fast MTP draft (CodeMTP head + d2t table).
#
#   ./install.sh                 # everything: build + download + draft files
#   SKIP_MODEL=1 ./install.sh    # build only
#   MODEL_DIR=/data/models ./install.sh
#   HYBRID=1 ./install.sh        # also the NPU prefill engine for MODE=hybrid ./serve.sh (experimental, +42 GB)
#
# Needs: git, cmake, a C++17 compiler, Vulkan headers + loader, glslc (shaderc), python3 with venv, curl.
# The tool dependencies (gguf-py, numpy) go into a private virtualenv (.venv), not into the system.
# Disk: ~6 GB for the build, ~40 GB for the downloads, ~1 GB for the draft files.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HERE/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HERE/models}"
BASE_COMMIT=a274a39   # llama.cpp master, 2026-12-04 (adds "model: qwen4 (#33626)")
BRANCH=qwen4-vulkan-880m

# Weights, pinned by revision and sha256 (both repos Apache-2.0)
HF_MAIN=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL
MAIN1=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
MAIN1_SHA=c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8
MAIN2=Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
MAIN2_SHA=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
HF_CODEMTP=https://huggingface.co/beanscrack/Qwen4-35B-A3B-NVFP4-GGUF/resolve/ee79bfa87ba481fb09a5ddf50de5a3cccd13192e
CODEMTP=Qwen4-35B-A3B-MTP-coding-BF16.gguf
CODEMTP_SHA=aedab74cd9c4bfc5607eedfba530678a018daff1c955d4a904d9a862f9ac833b
# Draft files built here; the tools write them byte for byte the same (checked against these hashes)
D2T=qwen4-d2t-64k-q4_K.gguf
D2T_SHA=f0fcb3860f465205605d914e5ee50766856560b54bc6aa47cf242de9dc922f32
SHARD=qwen4-codemtp-blk40-q8_0.gguf
SHARD_SHA=80da99f74bbfb14aedcd87e540323c017f1a9d06332a26b936c0bf8974e77f46
# Hybrid mode: FastFlowLM (NPU engine), its q4m_run harness with the serve patch, and its Qwen4 weights
FLM_VERSION=1.0.17   # serve.sh has the same version
FLM_DIR="${FLM_DIR:-$HERE/fastflowlm-$FLM_VERSION}"
FLM_MODEL_DIR="${FLM_MODEL_DIR:-$MODEL_DIR/flm}"
HYBRID="${HYBRID:-0}"

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

say "Checking tools"
missing=()
for t in git cmake c++ glslc python3 curl sha256sum; do command -v "$t" >/dev/null || missing+=("$t"); done
python3 -m venv --help >/dev/null 2>&1 || missing+=("python3-venv")
if [ ${#missing[@]} -gt 0 ]; then
  echo "Missing: ${missing[*]}"
  echo "  Fedora: sudo dnf install git cmake gcc-c++ vulkan-headers vulkan-loader-devel glslc python3 curl"
  echo "  Ubuntu: sudo apt install git cmake g++ libvulkan-dev glslc python3-venv curl"
  exit 1
fi
command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName" | head -4 || true

say "Fetching llama.cpp at $BASE_COMMIT"
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
# the branch records which patch set it was built from; a new patch set rebuilds it from the base commit
PATCH_ID=$(cat "$HERE"/patches/*.patch | sha256sum | cut -c1-16)
if git rev-parse -q --verify "refs/heads/$BRANCH" >/dev/null && [ "$(git config --get qwen4.patch-id || true)" = "$PATCH_ID" ]; then
  echo "Branch $BRANCH already has these patches: skipping the patch step."
else
  [ -z "$(git status --porcelain --untracked-files=no)" ] || die "$LLAMA_DIR has local changes: commit or discard them first"
  git fetch -q origin "$BASE_COMMIT" 2>/dev/null || true
  git -c advice.detachedHead=false checkout -q -B "$BRANCH" "$BASE_COMMIT"
  say "Applying $(ls "$HERE"/patches/*.patch | wc -l) patches"
  git -c user.name=installer -c user.email=installer@localhost am -q --committer-date-is-author-date "$HERE"/patches/*.patch \
    || { git am --abort; die "a patch did not apply"; }
  git config qwen4.patch-id "$PATCH_ID"
fi

say "Building (Vulkan, Release)"
cmake -S . -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null
cmake --build build --target llama-server llama-cli llama-bench -j "$(nproc)"

if [ "$HYBRID" = 1 ]; then
  say "Hybrid mode: the NPU prefill engine (FastFlowLM $FLM_VERSION)"
  command -v podman >/dev/null || die "the hybrid mode needs podman"
  [ -e /dev/accel/accel0 ] || echo "warning: no /dev/accel/accel0; MODE=hybrid needs the amdxdna NPU driver with the IOMMU on"
  podman image exists "localhost/flm:$FLM_VERSION" \
    || podman build --build-arg "FLM_VERSION=$FLM_VERSION" -t "flm:$FLM_VERSION" -f "$HERE/hybrid/Containerfile.runtime" "$HERE/hybrid"
  podman image exists "localhost/flm-dev:$FLM_VERSION" \
    || podman build --build-arg "FLM_VERSION=$FLM_VERSION" -t "flm-dev:$FLM_VERSION" -f "$HERE/hybrid/Containerfile.dev" "$HERE/hybrid"
  [ -e "$FLM_DIR/.git" ] || git -c advice.detachedHead=false clone -q --depth 1 --branch "v$FLM_VERSION" \
    https://github.com/ROCm/FastFlowLM "$FLM_DIR"
  # In order: q4m_run --dump / --serve; the shared experts (Q4M_SHARED_MANIFEST: the NPU reads llama.cpp's GGUF experts
  # in place with the GGUF kernel of the prefill overlay) and that overlay's generated configs; llama.cpp's token
  # embedding and n-gram table (IQ4_NL) read from the GGUF; the llama.cpp slot file written by q4m_run itself.
  FP="$HERE/patches/flm-$FLM_VERSION"
  FLM_PATCHES=("$FP"/{q4m_run-dump-serve,qwen4-shared-experts,qwen4-gguf-overlay-configs,qwen4-ud-tables,q4m_run-llama-state}.patch)
  FLM_PATCH_ID=$(cat "${FLM_PATCHES[@]}" | sha256sum | cut -c1-16)
  if [ "$(cat "$FLM_DIR/.qwen4-patch-id" 2>/dev/null || true)" = "$FLM_PATCH_ID" ]; then
    echo "$FLM_DIR already has these patches: skipping the patch step."
  else
    [ -z "$(git -C "$FLM_DIR" status --porcelain --untracked-files=no)" ] \
      || die "$FLM_DIR has other patches or local changes: move it away and run this again"
    for p in "${FLM_PATCHES[@]}"; do git -C "$FLM_DIR" apply "$p" || die "$(basename "$p") did not apply"; done
    echo "$FLM_PATCH_ID" > "$FLM_DIR/.qwen4-patch-id"
  fi
  podman run --rm --security-opt label=disable -v "$FLM_DIR:/src" -w /src/flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu "localhost/flm-dev:$FLM_VERSION" \
    make harness CXX=g++ FLM_MARCH=-march=native -j "$(nproc)" >/dev/null
  # the GGUF prefill overlay (shared experts) next to q4m_run, from its build (make bitstream needs the AIE toolchain
  # image localhost/aie-build:flm; without it the hybrid mode keeps FastFlowLM's own experts)
  OVL="$FLM_DIR/flm-dev-kit/FLM_Xclbin/Qwen4/prefill_overlay"
  if podman image exists localhost/aie-build:flm; then   # make: a no-op when the build is current
    podman run --rm --user 0 --security-opt label=disable -e HOME=/tmp -v "$FLM_DIR/flm-dev-kit/FLM_Xclbin:/src" \
      -w /src/Qwen4/prefill_overlay localhost/aie-build:flm bash -lc 'make bitstream' >/dev/null || die "the overlay build failed"
  fi
  if [ -f "$OVL/build/xclbins/overlay.xclbin" ]; then
    install -m 644 "$OVL/build/xclbins/overlay.xclbin" "$FLM_DIR/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin/prefill_overlay_gguf.xclbin"
    # FastFlowLM loads the attention kernel from the folder of the prefill overlay
    install -m 644 "$FLM_DIR/src/xclbins/Qwen4-35B-A3B-NPU2/attn_bfp16c.xclbin" "$FLM_DIR/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin/"
  else
    echo "warning: no $OVL/build/xclbins/overlay.xclbin (no AIE toolchain image): shared experts unavailable"
  fi
  [ -x "$HERE/.venv/bin/python" ] || { python3 -m venv "$HERE/.venv"; "$HERE/.venv/bin/pip" install -q "$LLAMA_DIR/gguf-py"; }
  echo "q4m_run: $FLM_DIR/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu/bin/q4m_run"
fi

[ "${SKIP_MODEL:-0}" = 1 ] && { say "Done (SKIP_MODEL=1). Binaries in $LLAMA_DIR/build/bin"; exit 0; }

mkdir -p "$MODEL_DIR"
verified() {  # verified FILE SHA256: true if FILE exists and matches (cached in FILE.ok)
  local f="$MODEL_DIR/$1"
  [ -f "$f.ok" ] && return 0
  if [ -f "$f" ] && echo "$2  $f" | sha256sum -c --quiet - 2>/dev/null; then touch "$f.ok"; return 0; fi
  return 1
}
fetch() {  # fetch BASE_URL FILE SHA256
  if verified "$2" "$3"; then echo "$2: present and verified"; return; fi
  say "Downloading $2"
  curl -fL -C - --retry 5 -o "$MODEL_DIR/$2" "$1/$2"
  echo "Verifying sha256 of $2"
  echo "$3  $MODEL_DIR/$2" | sha256sum -c - && touch "$MODEL_DIR/$2.ok"
}
fetch "$HF_MAIN" "$MAIN1" "$MAIN1_SHA"
fetch "$HF_MAIN" "$MAIN2" "$MAIN2_SHA"
fetch "$HF_CODEMTP" "$CODEMTP" "$CODEMTP_SHA"

if ! verified "$D2T" "$D2T_SHA" || ! verified "$SHARD" "$SHARD_SHA"; then
  if [ ! -x "$HERE/.venv/bin/python" ]; then
    say "Creating a virtualenv for the tools (gguf-py, numpy)"
    python3 -m venv "$HERE/.venv"
    "$HERE/.venv/bin/pip" install -q "$LLAMA_DIR/gguf-py"   # gguf + numpy, tqdm, pyyaml, requests
  fi
  export GGUF_PY="$LLAMA_DIR/gguf-py" LIBGGML="$LLAMA_DIR/build/bin/libggml-base.so"
  if ! verified "$D2T" "$D2T_SHA"; then
    say "Building the draft vocabulary table (d2t, 64K tokens, Q4_K head)"
    "$HERE/.venv/bin/python" -I "$HERE/tools/make_d2t.py" "$MODEL_DIR/$MAIN1" "$HERE/tools/d2t-64k-ids.txt" "$MODEL_DIR/$D2T.tmp" q4_K
    mv "$MODEL_DIR/$D2T.tmp" "$MODEL_DIR/$D2T"
    verified "$D2T" "$D2T_SHA" || die "$D2T: sha256 differs from the reference build"
  fi
  if ! verified "$SHARD" "$SHARD_SHA"; then
    say "Grafting the CodeMTP draft head (blk.40, Q8_0)"
    "$HERE/.venv/bin/python" -I "$HERE/tools/codemtp_shard.py" "$MODEL_DIR/$MAIN1" "$MODEL_DIR/$CODEMTP" "$MODEL_DIR/$SHARD.tmp" >/dev/null
    mv "$MODEL_DIR/$SHARD.tmp" "$MODEL_DIR/$SHARD"
    verified "$SHARD" "$SHARD_SHA" || die "$SHARD: sha256 differs from the reference build"
  fi
fi
if [ "$HYBRID" = 1 ]; then
  say "Downloading the FastFlowLM Qwen4 weights (flm pull qwen4:35b-a3b, 42 GB) into $FLM_MODEL_DIR"
  mkdir -p "$FLM_MODEL_DIR"
  podman run --rm --security-opt label=disable -v "$FLM_MODEL_DIR:/models" "localhost/flm:$FLM_VERSION" flm pull qwen4:35b-a3b
fi

[ "${KEEP_CODEMTP:-1}" = 0 ] && rm -f "$MODEL_DIR/$CODEMTP" "$MODEL_DIR/$CODEMTP.ok"

say "Done. Start the server with: $HERE/serve.sh"
