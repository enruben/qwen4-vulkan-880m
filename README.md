# Qwen4-35B-A3B on a Radeon 880M (llama.cpp, Vulkan)

Faster local inference of [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
(UD-Q4_K_XL) on an AMD Ryzen AI laptop iGPU. It uses 16 llama.cpp patches and a better MTP draft head. The output does
not change: lossless speculative decoding, same weights, same quantization.

- **Decode: +41 % on short answers, +84 % after a 16K-token prompt** (vs. upstream llama.cpp with the recommended command).
- **Memory: 29 GiB instead of 38 GiB.** The per-layer token table stays in the mmapped file.
- **Prefill: 3–4 % slower.** This is the cost of the MTP head.

## Results

Measured on 2026-12-06. The build was made with `install.sh` from a clean checkout. Each number is the mean of 2 A/B
rounds (upstream, this build, upstream, this build), with the server restarted for every round.

| | upstream a274a39 | this repo | change |
|---|---:|---:|---:|
| Decode, short prompts (tok/s, mean of 6) | 21.2 | 29.9 | **+41 %** |
| Decode after a 16K prompt (tok/s) | 20.1 | 37.0 | **+84 %** |
| Decode after a 41K prompt (tok/s) | 19.0 | 29.4–36.2 | +55–91 % |
| Prefill 16K (tok/s) | 414.7 | 403.8 | −3 % |
| Prefill 41K (tok/s) | 345.4 | 332.7 | −4 % |
| Memory in use (GiB) | 37.9 | 29.0 | −8.9 |
| Needle retrieval at 16K and 41K | 3/3 | 3/3 | |

- Upstream runs the command Unsloth recommends, without MTP: `-ot per_layer_token_embd=CPU`.
- The long-prompt decode measures 30 tokens only, so it depends on the draft acceptance of that one answer
  (0.71–1.0 at 41K). The short-prompt row is the stable one.
- A greedy run gives the same tokens as the reference build on 4 test prompts.
- Speculative decoding helps most on code and long contexts. On free prose the gain is smaller.

Machine: Ryzen AI 9 365 with Radeon 880M (RDNA 3.5, 12 CUs), 64 GB DDR5-5600, Fedora 44, kernel 7.3, Mesa 26.2 RADV.
The laptop ran in its performance profile, plugged in, with other GPU users closed.

## What changed

1. **MTP speculative decoding** with the model's own next-token head (`--spec-type draft-mtp`).
2. **CodeMTP draft head.** The MTP layer (`blk.40`) is replaced with
   [beanscrack's self-distilled CodeMTP head](https://huggingface.co/beanscrack/Qwen4-35B-A3B-NVFP4-GGUF), converted
   to Q8_0. The draft is always 1 token, plus a 2nd when its probability is ≥ 0.35.
3. **64K draft vocabulary (d2t).** The draft head scores 64K frequent tokens instead of the full vocabulary.
4. **Vulkan kernel fusions** for the small ops of Gated DeltaNet, hyper-connections and the MoE gate.
5. **Expert dedup in the verify pass.** Each routed expert is read once for the 2–4 tokens of a verify batch.
6. **Lazy per-layer token table.** The 10.7 GiB table is read from the mmapped file on demand (`--lazy-mode on`).

The patches are in [`patches/`](patches/), one change per patch, on top of llama.cpp `a274a39`.

## Install

Needs git, cmake, a C++17 compiler, Vulkan headers and loader, `glslc`, python3 with venv, and curl.
Disk: about 6 GB for the build and 41 GB for the models.

```bash
git clone https://github.com/enruben/qwen4-vulkan-880m.git
cd qwen4-vulkan-880m
./install.sh                         # build + download + draft files
MODEL_DIR=/data/models ./install.sh  # put the models somewhere else
SKIP_MODEL=1 ./install.sh            # build only
```

`install.sh` pins every download by revision and sha256. It builds the d2t table and the CodeMTP shard locally and
checks that they match the reference files byte for byte. The Python tools run in a private `.venv`.

## Run

```bash
./serve.sh                       # OpenAI-compatible API at http://127.0.0.1:8090/v1, model "qwen4-35b-a3b"
CTX=32768 PORT=8091 ./serve.sh   # other context size or port
MTP=0 ./serve.sh                 # without speculative decoding
LOW_MEMORY=0 ./serve.sh          # load the per-layer token table into RAM (+10.7 GiB, +0.5 % decode)
```

Extra arguments go to `llama-server`. The default context is 64K tokens.

## Repository

- `install.sh`, `serve.sh`: build, download and start.
- `patches/`: the llama.cpp patches.
- `tools/`: `make_d2t.py` (draft vocabulary table) and `codemtp_shard.py` (CodeMTP graft).
- `optim/`: the working log of the optimisation, in Spanish: every experiment, the ledger of runs, the theoretical
  ceilings and the benchmark harness.

## License

MIT, see [`LICENSE`](LICENSE). llama.cpp is MIT. The Qwen4 GGUF and the CodeMTP head are Apache-2.0.
