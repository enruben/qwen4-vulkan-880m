#!/usr/bin/env python3
"""FastFlowLM prefill state -> llama.cpp slot state, for the hybrid mode (prefill on the NPU, decode on the iGPU).

load():      reads the Q4MSNAP1 dump that `q4m_run --serve` writes after a prefill on the NPU.
serialize(): writes it as a llama.cpp slot file (patched qwen4 build: attention + recurrent + indexer caches), ready
             for POST /slots/<id>?action=restore.

Q4MSNAP1: "Q4MSNAP1", i32 length, kv_from, next_pos, NL, N_ATTN, KVD, then arrays with a u64 element count:
tokens(i32), pos(i32 [L][3]), kc[N_ATTN](bf16 [L][KVD]), vc[N_ATTN](bf16), idx_raw[N_ATTN](f32 [L][128]),
idx_pool[N_ATTN](f32 [L/4][128]), conv[NL](f32 [3][8192], ring p % 3), ssm[NL](f32 [32][128][128]), ple_hist(f32).

Layout mapping (measured on 2026-12-15, optim/PLAN.md, "fase 1"):
  attention K/V : FLM bf16 [L][512] -> f16, same order.
  conv          : [9][8192]; columns 0..2 hold positions P-3..P-1 (FLM ring p % 3); the v channels (4096..8191) have
                  their heads interleaved: llama head h <- FLM head VPERM[h].
  ssm           : [32][128][128]; llama head h <- FLM VPERM[h], transposed.
  PLE history   : [15][8192] with the conv of layer 1; columns 0..8 = positions P-9..P-1 (FLM ring p % 9).
  indexer keys  : f16 [L][256]; [:, :128] = idx_raw, [:, 128:] = idx_pool of its group of 4.
  rollback      : empty (FLM has applied every token).
"""
import struct

import numpy as np

VPERM = [2 * h for h in range(16)] + [2 * h + 1 for h in range(16)]
GDN = [il for il in range(40) if il % 4 != 3]   # Gated DeltaNet layers; every 4th layer is attention


def load(path):
    """Map the dump without reading it into memory; K/V stay raw bf16 (uint16) until serialize() converts them."""
    b = np.memmap(path, dtype=np.uint8, mode="r")
    if bytes(b[:8]) != b"Q4MSNAP1":
        raise ValueError(f"{path}: not a Q4MSNAP1 dump")
    length, kv_from, next_pos, NL, NA, KVD = struct.unpack_from("<6i", b, 8)
    o = 8 + 24

    def arr(dt):
        nonlocal o
        n = struct.unpack_from("<Q", b, o)[0]
        o += 8
        a = np.frombuffer(b, dtype=dt, count=n, offset=o)
        o += n * np.dtype(dt).itemsize
        return a

    s = dict(length=length, kv_from=kv_from, next_pos=next_pos, NL=NL, N_ATTN=NA, KVD=KVD)
    s["tokens"] = arr(np.int32)
    s["pos"] = arr(np.int32).reshape(-1, 3)
    s["kc"] = [arr(np.uint16).reshape(-1, KVD) for _ in range(NA)]
    s["vc"] = [arr(np.uint16).reshape(-1, KVD) for _ in range(NA)]
    s["idx_raw"] = [arr(np.float32).reshape(-1, 128) for _ in range(NA)]
    s["idx_pool"] = [arr(np.float32).reshape(-1, 128) for _ in range(NA)]
    s["conv"] = [arr(np.float32) for _ in range(NL)]
    s["ssm"] = [arr(np.float32) for _ in range(NL)]
    s["ple_hist"] = arr(np.float32)
    if o != len(b):
        raise ValueError(f"{path}: {len(b) - o} trailing bytes")
    return s


def bf16_to_f16(a):
    return (a.astype(np.uint32) << 16).view(np.float32).astype(np.float16)


def serialize(snap_path, ids, out_path, n_stream=1):
    """Write the state of the first `length` tokens of `ids` as a llama.cpp slot file.
    n_stream: KV streams of the server (-np N without --kv-unified: N). The data goes in the first stream and the
    others stay empty; on restore llama.cpp moves it to the stream of the target slot. Returns the size in bytes.
    The file is written as it is built, one layer at a time: the peak memory stays near one layer's state."""
    s = load(snap_path)
    P = s["length"]
    if not np.array_equal(s["tokens"], np.asarray(ids[:P], dtype=np.int32)):
        raise ValueError("the dumped tokens are not the prompt")
    with open(out_path, "wb", buffering=1 << 20) as f:
        _write(f, s, P, ids, n_stream)
        return f.tell()


def _write(f, s, P, ids, n_stream):
    u32 = lambda v: f.write(struct.pack("<I", v))
    i32 = lambda v: f.write(struct.pack("<i", v))
    u64 = lambda v: f.write(struct.pack("<Q", v))
    arr = lambda a, dt: f.write(np.ascontiguousarray(a, dtype=dt).data)
    u32(0x67677371)
    u32(4)                                                    # LLAMA_STATE_SEQ_MAGIC, VERSION
    toks = [-1, 1, P] + [int(t) for t in ids[:P]] + [0]       # server_tokens::serialize
    u32(len(toks))
    f.write(struct.pack(f"<{len(toks)}i", *toks))
    meta = np.zeros((P, 6), np.int32)                         # pos, n_seq_id, ext {x, y, tok}, seq 0
    meta[:, 0] = meta[:, 2] = meta[:, 3] = np.arange(P)
    meta[:, 1] = 1
    meta[:, 4] = np.asarray(ids[:P], dtype=np.int32)

    def cells_meta():
        f.write(meta.data)

    # attention cache
    u32(n_stream); u32(P); cells_meta()
    u32(0); u32(s["N_ATTN"]); u32(0); u32(0)
    for kind in ("kc", "vc"):
        for a in range(s["N_ATTN"]):
            i32(1); u64(1024); arr(bf16_to_f16(s[kind][a]), np.float16)
    for _ in range(n_stream - 1):
        u32(0)
    # recurrent cache
    u32(1); i32(P - 1); u32(0); u32(0)                        # 1 cell, its pos, n_seq_id 0 (as native), rs_pend 0
    u32(0); u32(40)
    ph = s["ple_hist"].reshape(9, 8192)
    for il in GDN:
        c = s["conv"][il].reshape(3, 8192)
        rows = np.zeros((9, 8192), np.float32)
        for t in range(3):
            col = c[(P - 3 + t) % 3].copy()
            col[4096:] = col[4096:].reshape(32, 128)[VPERM].ravel()
            rows[t] = col
        i32(0); u64(rows.nbytes); arr(rows, np.float32)
        if il == 1:                                           # the PLE history travels with layer 1
            pr = np.zeros((15, 8192), np.float32)
            for t in range(9):
                pr[t] = ph[(P - 9 + t) % 9]
            u64(pr.nbytes); arr(pr, np.float32)
    for il in GDN:
        ss = s["ssm"][il].reshape(32, 128, 128)[VPERM].transpose(0, 2, 1)
        i32(0); u64(ss.nbytes); arr(ss, np.float32)
    for il in GDN:                                            # pending rollback entries: empty
        for nb in (49152, 98304, 1536):
            u64(nb); f.write(bytes(nb))
    # indexer cache
    u32(n_stream); u32(P); cells_meta()
    u32(0); u32(s["N_ATTN"]); u32(0); u32(0)
    g = np.arange(P) // 4
    for a in range(s["N_ATTN"]):
        k = np.zeros((P, 256), np.float32)
        k[:, :128] = s["idx_raw"][a]
        pool = s["idx_pool"][a]
        ok = g < pool.shape[0]
        k[ok, 128:] = pool[g[ok]]
        i32(1); u64(512); arr(k, np.float16)
    for _ in range(n_stream - 1):
        u32(0)
