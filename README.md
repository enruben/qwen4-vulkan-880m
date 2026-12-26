# Qwen4-35B-A3B on a Radeon 880M (llama.cpp, Vulkan)

Faster local inference of [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
(UD-Q4_K_XL) on an AMD Ryzen AI laptop iGPU. It uses 30 llama.cpp patches and a better MTP draft head. Same weights, same
quantization, lossless speculative decoding. One patch (0027) computes a small convolution in f32 instead of f16: the
greedy text changes, but the KL divergence to an f32 run stays the same.

- **Code decode: 2.2–2.5× faster** in an agentic coding session at 32K–48K tokens of context.
- **Time to first token after a 3.4K-token tool result on a 47K context: 7.9 s instead of 14.6 s.**
  Prefill of the first prompt is 62 % faster at 48K, incremental prefill 86 % faster.
- **Memory: 33.0 GiB instead of 41.9 GiB.** The per-layer token table stays in the mmapped file.

## Results

Upstream was measured on 2026-12-07, this repo (patches 0001–0030) on 2026-12-09. Both builds were made from a clean
checkout with the `install.sh` options, with the server restarted for each run. The RAM was cooled below 60 °C before
every long phase (see the note on heat).

| | upstream a274a39 | this repo | change |
|---|---:|---:|---:|
| Agentic session, 32K: prefill of the first prompt (tok/s) | 324 | 495 | **+53 %** |
| Agentic session, 32K: incremental prefill of a tool result (tok/s) | 261 | 450 | **+72 %** |
| Agentic session, 32K: time to first token after the tool result | 13.2 s | 8.8 s | **−33 %** |
| Agentic session, 32K: code decode, first turn (tok/s) | 19.4 | 42.0 | **+117 %** |
| Agentic session, 48K: prefill of the first prompt (tok/s) | 301 | 489 | **+62 %** |
| Agentic session, 48K: incremental prefill of a 3.4K tool result (tok/s) | 235 | 438 | **+86 %** |
| Agentic session, 48K: time to first token after the tool result | 14.6 s | 7.9 s | **−46 %** |
| Agentic session, 48K: code decode, first turn (tok/s) | 18.8 | 46.7 | **+148 %** |
| Decode after a 16K prompt (tok/s) | 20.1 | 55.4 | **+176 %** |
| Decode, short prompts, free prose (tok/s, median) | 21.2 | 31.6 | **+49 %** |
| Prefill 16K (tok/s) | 414 | 530 | **+28 %** |
| Prefill 41K (tok/s), patches 0001–0018 only | 344 | 392 | +14 % |
| Peak memory in use (GiB) | 41.9 | 33.0 | −8.9 |
| Needle retrieval at 16K and in the agentic sessions | 3/3 | 3/3 | |

- This repo has one bench round with patches 0001–0030 (2026-12-09 04:01, `optim/ledger.jsonl`, entry `q4-clean30`).
  Upstream has three agentic runs; the 07-dec one is in the table. The short-prose decode is the median of 6 samples
  for upstream and of 3 for this repo.
- That run used the Q6_K LM head in the d2t draft. The default is now the Q4_K head (item 3 below): in ABBA runs it
  gives copy decode +2.8 % at 32K and +3.5 % at 48K, prose decode −1.0 %, and the same prefill.
- The 41K prefill was not measured with the latest build. Its row is the 07-dec run with patches 0001–0018. In A/B runs,
  each of patches 0019–0029 added between +0.3 % and +7 % cold prefill at 16–48K (see `optim/PLAN.md`).
- The incremental turn depends on the code that the first turn wrote. At 32K the tool result had 3.4K tokens on
  upstream and 3.9K on this repo; at 48K both had 3.4K.
- Upstream runs the command Unsloth recommends, without MTP: `-ot per_layer_token_embd=CPU`.
- The agentic session sends real llama.cpp source files as `read_file` tool results, asks for C++ code (512 tokens), then
  adds a 3.4K-token tool result to the cached context and asks for more code.
- Speculative decoding helps most on code and long contexts. On free prose the gain is smaller.
- A greedy run gives the same tokens as the reference build on 4 test prompts, up to patch 0026. With patch 0027 the
  text differs after 40–190 characters. Its KL divergence to an f32 run (wiki.test, 20 × 2048 tokens) is 0.01851, the
  f16 path gives 0.01855; the rest of the f16 kernels cause that divergence, not the patch.
- Upstream once declined the needle question at 32K ("I cannot fulfill this request") and quoted only one of the three
  codes; at 48K it found all three.
- **Heat.** On this laptop the DDR5 throttles at about 80 °C and loses about 40 % of its bandwidth, so every number above
  drops by up to 40 %. A long agentic session reaches it in 2–3 minutes of continuous work, decode included. Fan at
  maximum or a cooling pad keeps the speed.

Machine: Ryzen AI 9 365 with Radeon 880M (RDNA 3.5, 12 CUs), 64 GB DDR5-5600, Fedora 44, kernel 7.3, Mesa 26.2 RADV.
The laptop ran in its performance profile, plugged in, with other GPU users closed.

## What changed

1. **MTP speculative decoding** with the model's own next-token head (`--spec-type draft-mtp`).
2. **CodeMTP draft head.** The MTP layer (`blk.40`) is replaced with
   [beanscrack's self-distilled CodeMTP head](https://huggingface.co/beanscrack/Qwen4-35B-A3B-NVFP4-GGUF), converted
   to Q8_0. The draft is always 1 token, plus up to 2 more while their probability is ≥ 0.35.
3. **64K draft vocabulary (d2t).** The draft head scores 64K frequent tokens instead of the full vocabulary. Its LM
   head is requantized from Q6_K to Q4_K (75 MB instead of 110 MB): copy and long-context decode +2–3 %, prose −1 %.
   Only the draft changes, so the output is still the target model's.
4. **Vulkan kernel fusions** for the small ops of Gated DeltaNet, hyper-connections and the MoE gate.
5. **Expert lists in the verify pass.** A small kernel groups the 2–4 tokens of a verify batch by routed expert. Each
   expert is read once, and no GPU work goes to unused columns (patch 0020).
6. **Lazy per-layer token table.** The 10.7 GiB table is read from the mmapped file on demand (`--lazy-mode on`).
7. **Sparse attention in prefill.** Past 8K tokens of context, prefill attention reads only the positions the indexer
   selected, with four tokens sharing one read, instead of the whole context (patch 0021: four tokens instead of two).
8. **Indexer in place.** The indexer scores the pooled keys where the cache keeps them, without a copy, and uses a
   per-key kernel for decode and MTP verify. In prefill, each thread keeps one key in registers (patch 0019).
9. **2048-token batches** in prefill: fewer passes over the experts.
10. **Smaller int8 matmul tile.** The dense prefill matmuls use the 64×64 tile with 128 threads instead of
    128×128 with 512. Three workgroups fit on a CU instead of one, so the 12 CUs stall less at barriers: +12–41 %
    per matmul, +7 % prefill (patch 0022).
11. **Router weights in the expert matmul.** The prefill expert down projection multiplies each result by its router
    weight before it stores it, so the 128 MB weighted copy per layer is not written and read again: +3–4 % prefill
    (patch 0023).
12. **Faster MTP verify past 8K.** The 2–4 verify tokens share one sparse attention gather (patch 0024). The pooled
    indexer keys sit in rotated cache rows instead of every fourth row, so their reads spread over the DRAM channels:
    the indexer takes 55 µs per layer instead of 120 (patch 0025). Together: −1.2 ms per verify step, +1.5 % decode.
13. **MTP layer writes only its caches in prefill.** A prefill batch with no output rows needs only the K/V and indexer
    keys of the MTP layer, not its attention: +2.4–4.3 % prefill, time to first token at 48K −3.4 % (patch 0026).
14. **PLE convolution as one dilated SSM_CONV.** The per-layer-embedding conv runs as one f32 op instead of an im2col
    copy and an f16 matmul: +2.2 % prefill (patch 0027).
15. **Conv state without the copy.** In prefill the GDN conv reads its 3-token state window and the new tokens in place,
    instead of copying 64 MB per layer into one buffer first: +0.3–0.4 % prefill, same output (patch 0028).
16. **Sparse attention without the mask.** In prefill the sparse attention builds each tile's token list from the
    indexer picks, and the list tells which tokens keep each position. The 168 MB mask at 41K is not written, scanned
    or read: +0.7 % prefill at 16K, +1.2–2.4 % at 32–48K, same output (patch 0029).
17. **Deeper drafts where they pay.** The MTP draft goes up to 5 tokens. The 4th and 5th come only after a verify that
    accepted 2 tokens or more, and only with high confidence, so prose keeps 3-token drafts. Copy turns +8 % decode,
    agentic code +2 %, prose unchanged (patch 0030). The verify of 5–6 tokens changes the batch, so the greedy text can
    differ from the 3-token draft at a near-tie.

The patches are in [`patches/`](patches/), one change per patch, on top of llama.cpp `a274a39`.

## Two modes

| | `normal` (default) | `hybrid` (experimental) |
|---|---|---|
| Engines | llama.cpp on the iGPU | llama.cpp on the iGPU + FastFlowLM prefill on the NPU |
| Best for | one agent or chat, up to 64K context | two agents at once, 16K context each |
| Output | the same weights for every token | a prompt prefilled on the NPU uses FastFlowLM's own 4-bit weights |
| Extra needs | none | XDNA 2 NPU (`/dev/accel/accel0`), podman, +42 GB disk, nothing else large in RAM |
| Install / run | `./install.sh`, `./serve.sh` | `HYBRID=1 ./install.sh`, `MODE=hybrid ./serve.sh` |

Pick `normal` unless two agents often work at the same time. See [Hybrid mode](#hybrid-mode) for what it gains and costs.

## Install

Needs git, cmake, a C++17 compiler, Vulkan headers and loader, `glslc`, python3 with venv, and curl.
Disk: about 6 GB for the build and 41 GB for the models.

```bash
git clone https://github.com/enruben/qwen4-vulkan-880m.git
cd qwen4-vulkan-880m
./install.sh                         # build + download + draft files
MODEL_DIR=/data/models ./install.sh  # put the models somewhere else
SKIP_MODEL=1 ./install.sh            # build only
HYBRID=1 ./install.sh                # also the NPU engine for the hybrid mode
```

`install.sh` pins every download by revision and sha256. It builds the d2t table and the CodeMTP shard locally and
checks that they match the reference files byte for byte. The Python tools run in a private `.venv`.

## Run

```bash
./serve.sh                       # OpenAI-compatible API at http://127.0.0.1:8090/v1, model "qwen4-35b-a3b"
CTX=32768 PORT=8091 ./serve.sh   # other context size or port
MTP=0 ./serve.sh                 # without speculative decoding
DRAFT_MAX=2 ./serve.sh           # at most 2 draft tokens: about 4 % faster on free prose, slower on code
UBATCH=512 ./serve.sh            # smaller prefill batches: 1.45 GiB less memory, about 17 % slower prefill at 32-48K
LOW_MEMORY=0 ./serve.sh          # load the per-layer token table into RAM (+10.7 GiB, +0.5 % decode)
```

Extra arguments go to `llama-server`. The default context is 64K tokens.

Several agents at once on the iGPU alone:

```bash
MODE=agents ./serve.sh                 # 4 slots of 56K behind tools/hybrid_proxy.py (no NPU), same API and port
MODE=agents AGENT_SLOTS=2 CTX=131072 ./serve.sh
MODE=agents SHARE_MIN=0 ./serve.sh     # without the shared prefix
```

Prompts that arrive together and start with the same tokens (the tools and system prompt of one client) get that
prefix prefilled once: one slot prefills it, the others restore it from a slot file. Four agents with the 19K-token
prefix of OpenCode: 374 s instead of 488 s for the task, and the last agent gets its first token after 144 s instead
of 266 s. The KL divergence to a native prefill (0.0136) is inside the noise of the engine (0.0174 for a prefill in
other batch sizes). It needs the agents in the same working directory: OpenCode puts the path in its tool descriptions.

## Hybrid mode

```bash
HYBRID=1 ./install.sh            # FastFlowLM containers, the patched q4m_run engine and its weights (42 GB)
MODE=hybrid ./serve.sh           # same API at http://127.0.0.1:8090/v1, 2 slots of 16K
MODE=hybrid NPU_MIN=8192 ./serve.sh   # send only prompts with at least 8K new tokens to the NPU
```

On this machine the NPU prefills about as fast as the iGPU (490–520 tok/s at 16K), so it does not help one request.
It helps when two agents share the server. In `normal` mode, a long prompt from agent B stops the decode of agent A
until the prefill ends. In `hybrid` mode, [FastFlowLM](https://github.com/ROCm/FastFlowLM) prefills B on the NPU while A
keeps decoding on the iGPU. `tools/hybrid_proxy.py` converts the NPU state into a llama.cpp slot file and loads it, and
B then decodes on the iGPU. Two agents, B with an 8.5K-token code prompt (2026-12-15, one run, `optim/PLAN.md`):

| | `normal` | `hybrid` |
|---|---:|---:|
| A decode while B prefills (tok/s) | 0.99 | 19.7 |
| A tokens written in that time | 18 | 495 |
| B time to first token | 17.5 s | 25.3 s |
| B decode (tok/s) | 15.4 | 12.3 |

- The proxy sends a prompt to the NPU only when the other slot is busy, at least `NPU_MIN` (4096) tokens are new and
  the slot has cached less than a quarter of them. Every other request goes to the iGPU, as in `normal` mode. If the NPU
  is busy or fails, the iGPU does the prefill.
- **Not lossless for the NPU prompts.** FastFlowLM uses its own quantization (Q4_K experts). On 3 test prompts (2K, 8K,
  16K) the first token after a handoff was the same as after an iGPU prefill with a similar quantization in llama.cpp.
  The greedy text diverged after 5–19 tokens; switching that quantization for the UD weights changed the first token
  in 2 of the 3. Prompts prefilled on the iGPU are unchanged.
- The MTP draft state does not travel with the handoff: draft acceptance on that request drops from 0.45 to 0.41.
- Memory: both engines keep their own copy of the weights, and about 51 GB of it cannot go to swap (llama.cpp's GPU
  buffers and FastFlowLM's locked buffers). Start with about 50 GiB available: `serve.sh` warns below that. With
  49 GiB at start, 2–4 GiB stayed free; a parallel test suite or an editor's language servers next to it was enough
  for the OOM killer. zram swap also uses RAM. Close browsers and other large programs first. `serve.sh` loads
  llama-server first and then the NPU engine; the other order ran out of memory.
- CPU: FastFlowLM runs attention and the delta rule on the CPU. `FLM_CPUS` (default all 20 threads) and `LLAMA_CPUS`
  (default the Zen 5 cores `0-3,10-13`, with `-t 4 -tb 8`) split the cores. `FLM_CPUS=4-9,14-19` gives A 26 tok/s
  instead of 22 and B a slower first token (33 s instead of 26, measured with FastFlowLM-like weights in llama.cpp).
- Hardware resets: this laptop reset twice on 2026-12-25/26 (`0x08000800`, data fabric sync flood), once with v1.0.17
  loaded and once while it started, both with the NPU idle or changing state. The cause is not known; 2 h 39 min of soak
  on v1.0.17 did not reproduce it. Other Strix Point machines report the same code (ROCm/FastFlowLM#1548).
- Heat: with continuous NPU prefills the RAM stays at about 73 °C, close to the 80 °C throttle.
- The NPU needs the `amdxdna` driver with the IOMMU on: remove `amd_iommu=off` from the kernel command line if it is set.
- FastFlowLM v1.0.17 runs in a podman container (Ubuntu 26.04 and XRT, `hybrid/Containerfile.*`). It replaced v1.0.16
  on 2026-12-26: the 4-agent task with shared experts takes 353 s instead of 379 s, and 431 s without the NPU. To go
  back, use the tree and image an older `install.sh` made:
  `MODE=hybrid FLM_VERSION=1.0.16 FLM_DIR=$PWD/fastflowlm ./serve.sh`.
  `patches/flm-1.0.17/q4m_run-dump-serve.patch` adds the state dump and the resident `--serve` loop to its `q4m_run` harness.
  FastFlowLM's runtime is MIT; its NPU kernels are AMD binaries under their own license (`LICENSE_BINARY.txt` in its
  repository).

## Repository

- `install.sh`, `serve.sh`: build, download and start.
- `patches/`: the llama.cpp patches; `patches/flm-1.0.17/`: the FastFlowLM patches for the hybrid mode
  (`patches/flm/`: the same for v1.0.16, no longer used by `install.sh`).
- `tools/`: `make_d2t.py` (draft vocabulary table) and `codemtp_shard.py` (CodeMTP graft); `hybrid_proxy.py` and
  `flm_state.py` (hybrid mode router and NPU state conversion).
- `hybrid/`: the FastFlowLM container files.
- `optim/`: the working log of the optimisation, in Spanish: every experiment, the ledger of runs, the theoretical
  ceilings and the benchmark harness.

## License

MIT, see [`LICENSE`](LICENSE). llama.cpp is MIT. The Qwen4 GGUF and the CodeMTP head are Apache-2.0.
