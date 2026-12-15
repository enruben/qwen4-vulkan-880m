#!/usr/bin/env python3
"""Lee el volcado Q4MSNAP1 de q4m_run --dump (estado de FLM tras el prefill en la NPU).

Formato (tools/q4m_run.cpp, dump_state): "Q4MSNAP1", i32 length, kv_from, next_pos, NL, N_ATTN, KVD, y arrays con
prefijo u64 (número de elementos): tokens(i32), pos(i32 [L][3]), kc[N_ATTN](bf16 [L][KVD]), vc[N_ATTN](bf16),
idx_raw[N_ATTN](f32 [L][128]), idx_pool[N_ATTN](f32 [L/4][128]), conv[NL](f32 [3][8192], anillo p % 3),
ssm[NL](f32, [32][128][128]), ple_hist(f32).
"""
import struct
import numpy as np


def bf16_to_f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def load(path):
    b = open(path, "rb").read()
    assert b[:8] == b"Q4MSNAP1", "no es un Q4MSNAP1"
    length, kv_from, next_pos, NL, NA, KVD = struct.unpack_from("<6i", b, 8)
    o = 8 + 24

    def arr(dt):
        nonlocal o
        n = struct.unpack_from("<Q", b, o)[0]; o += 8
        a = np.frombuffer(b, dtype=dt, count=n, offset=o); o += n * np.dtype(dt).itemsize
        return a

    s = dict(length=length, kv_from=kv_from, next_pos=next_pos, NL=NL, N_ATTN=NA, KVD=KVD)
    s["tokens"] = arr(np.int32)
    s["pos"] = arr(np.int32).reshape(-1, 3)
    s["kc"] = [bf16_to_f32(arr(np.uint16)).reshape(-1, KVD) for _ in range(NA)]
    s["vc"] = [bf16_to_f32(arr(np.uint16)).reshape(-1, KVD) for _ in range(NA)]
    s["idx_raw"] = [arr(np.float32).reshape(-1, 128) for _ in range(NA)]
    s["idx_pool"] = [arr(np.float32).reshape(-1, 128) for _ in range(NA)]
    s["conv"] = [arr(np.float32) for _ in range(NL)]
    s["ssm"] = [arr(np.float32) for _ in range(NL)]
    s["ple_hist"] = arr(np.float32)
    assert o == len(b), f"sobran {len(b) - o} bytes"
    return s


if __name__ == "__main__":
    import sys
    s = load(sys.argv[1])
    print({k: v for k, v in s.items() if isinstance(v, int)})
    print("tokens", s["tokens"][:8], "... pos", s["pos"][:2].tolist())
    print("kc0", s["kc"][0].shape, "idx_raw0", s["idx_raw"][0].shape, "idx_pool0", s["idx_pool"][0].shape)
    print("conv sizes", sorted({c.size for c in s["conv"]}), "ssm sizes", sorted({c.size for c in s["ssm"]}), "ple_hist", s["ple_hist"].size)
