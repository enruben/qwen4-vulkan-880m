# Qwen4-35B-A3B on a Radeon 880M (llama.cpp, Vulkan)

Faster local inference of [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
(UD-Q4_K_XL) on an AMD Ryzen AI laptop iGPU. It uses 30 llama.cpp patches and a better MTP draft head. Same weights, same
quantization, lossless speculative decoding. One patch (0027) computes a small convolution in f32 instead of f16: the
greedy text changes, but the KL divergence to an f32 run stays the same.

- **Code decode: about 2× faster** in an agentic coding session at 32K–48K tokens of context.
- **Time to first token after a 3.4K-token tool result on a 47K context: 10.5 s instead of 14.6 s.**
  Prefill is 14 % faster at 41K and 39 % faster for incremental prefill at 48K.
- **Memory: 34.9 GiB instead of 41.9 GiB.** The per-layer token table stays in the mmapped file.

## Results

Measured on 2026-12-07. The build was made with `install.sh` from a clean checkout. Upstream and this build ran one after
the other, with the server restarted for each. The RAM was cooled below 60 °C before every long phase (see the note on heat).

| | upstream a274a39 | this repo | change |
|---|---:|---:|---:|
| Agentic session, 32K: prefill of the first prompt (tok/s) | 324 | 394 | **+22 %** |
| Agentic session, 32K: incremental prefill of a 3.4K tool result (tok/s) | 261 | 344 | **+32 %** |
| Agentic session, 32K: time to first token after the tool result | 13.2 s | 10.0 s | **−24 %** |
| Agentic session, 32K: code decode (tok/s) | 19.4 | 37.3 | **+92 %** |
| Agentic session, 48K: prefill of the first prompt (tok/s) | 301 | 381 | **+27 %** |
| Agentic session, 48K: incremental prefill of a 3.4K tool result (tok/s) | 235 | 328 | **+39 %** |
| Agentic session, 48K: time to first token after the tool result | 14.6 s | 10.5 s | **−28 %** |
| Agentic session, 48K: code decode (tok/s) | 18.8 | 39.5 | **+110 %** |
| Decode after a 16K prompt (tok/s) | 20.1 | 44.0 | **+119 %** |
| Decode, short prompts, free prose (tok/s, mean of 6) | 21.2 | 28.6 | +35 % |
| Prefill 16K (tok/s) | 414 | 429 | +3 % |
| Prefill 41K (tok/s) | 344 | 392 | +14 % |
| Peak memory in use (GiB) | 41.9 | 34.9 | −7.0 |
| Needle retrieval at 16K, 41K and in the agentic sessions | 3/3 | 3/3 | |

- The table was measured with patches 0001–0018. Patches 0019–0025 came later. In A/B runs they add +8 %, +2–3 %,
  +5–6 % and +2–3 % incremental prefill at 32–48K (time to first token at 32K 10.0 → 8.6 s), +2 %, +7 % and +3 % cold
  prefill, +4.6 % short decode, +3–7 % agentic code decode and +1.5 % decode at 32–48K (patches 0024–0025), with the same
  greedy output. Patches 0026–0029 add +2.4–4.3 %, +2.2 %, +0.3–0.4 % and +0.7–2.4 % prefill at 16–48K. Patch 0030 adds +8 % decode on copy turns and +2 % on agentic code. See `optim/PLAN.md`.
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
DRAFT_MAX=2 ./serve.sh           # at most 2 draft tokens: about 4 % faster on free prose, slower on code
UBATCH=512 ./serve.sh            # smaller prefill batches: 1.45 GiB less memory, about 17 % slower prefill at 32-48K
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
