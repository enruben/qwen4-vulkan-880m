#!/usr/bin/env python3
"""Shard GGUF that replaces the MTP draft head (blk.40.*) of the main model with the retrained CodeMTP head.

  python -I codemtp_shard.py MAIN-00001-of-00002.gguf Qwen4-35B-A3B-MTP-coding-BF16.gguf OUT.gguf [--qtype Q8_0]

CodeMTP (beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP, Apache-2.0) is the Qwen4 MTP head retrained by self-distillation; it
accepts more draft tokens. Only the draft changes: the target model verifies every token, so the output is unchanged.
- Takes the blk.40.* BF16/F32 tensors of CodeMTP and writes them with the names and shapes of the main GGUF:
  hc_{attn,ffn}_down + hc_{attn,ffn}_inject are merged into hc_*_down_inject (down rows, then inject rows).
- F32 and BF16 tensors keep the main model's type; the others become --qtype (default Q8_0).
- No output or token_embd: CodeMTP's match the main model's, so the draft keeps the main LM head and the d2t table.
- The shard carries shard.override_tensors = true; the loader replaces tensors only with that key (patch 0012).
"""
import argparse, ctypes, os, sys
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
import numpy as np
import gguf
from gguf import quants

T = gguf.GGMLQuantizationType
LIBGGML = os.environ.get("LIBGGML", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "build", "bin", "libggml-base.so"))


def quantize(x, qt):
    """gguf-py for the types it can quantize (Q8_0); ggml_quantize_chunk from libggml (no imatrix) for the others (K-quants)."""
    try:
        return quants.quantize(x, qt)
    except NotImplementedError:
        pass
    lib = ctypes.CDLL(LIBGGML)
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    n_per_row = x.shape[-1]
    rows = np.ascontiguousarray(x.reshape(-1, n_per_row), dtype=np.float32)
    bs, ts = gguf.GGML_QUANT_SIZES[qt]
    out = np.zeros((rows.shape[0], n_per_row // bs * ts), dtype=np.uint8)
    n = lib.ggml_quantize_chunk(int(qt), rows.ctypes.data, out.ctypes.data, 0, rows.shape[0], n_per_row, None)
    assert n == out.nbytes, (n, out.nbytes)
    return out.reshape(*x.shape[:-1], n_per_row // bs * ts)


def as_f32(t):
    if t.tensor_type == T.F32:
        return np.asarray(t.data, dtype=np.float32).copy()
    assert t.tensor_type == T.BF16, t.name
    return (np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("code")
    ap.add_argument("out")
    ap.add_argument("--qtype", default="Q8_0")
    a = ap.parse_args()

    m = {t.name: t for t in gguf.GGUFReader(a.main).tensors if t.name.startswith("blk.40.")}
    c = {t.name: t for t in gguf.GGUFReader(a.code).tensors}
    w = gguf.GGUFWriter(a.out, "qwen4exp")
    w.add_bool("shard.override_tensors", True)

    for name, tm in sorted(m.items()):
        shape = [int(x) for x in tm.shape]          # ne0, ne1, ...
        if name.endswith("_down_inject.weight"):
            down = as_f32(c[name.replace("_down_inject", "_down")]).reshape(-1, shape[0])
            inj = as_f32(c[name.replace("_down_inject", "_inject")]).reshape(-1, shape[0])
            x = np.concatenate([down, inj], axis=0)
        else:
            x = as_f32(c[name])
        x = x.reshape(list(reversed(shape)))
        if tm.tensor_type in (T.F32, T.BF16):
            qt = tm.tensor_type
        else:
            qt = tm.tensor_type if a.qtype == "keep" else T[a.qtype]
        if qt == T.F32:
            w.add_tensor(name, x.astype(np.float32))
        elif qt == T.BF16:
            b = (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)   # exact: values come from BF16
            w.add_tensor(name, b, raw_shape=b.shape, raw_dtype=T.BF16)
        else:
            q = quantize(x, qt)
            w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=qt)
        print(f"{name:45s} {str(shape):22s} {tm.tensor_type.name:5s} -> {qt.name}", flush=True)

    missing = sorted(set(k for k in c if k.startswith("blk.40.")) -
                     set(m) - {k.replace("_down_inject", s) for k in m if "_down_inject" in k for s in ("_down", "_inject")})
    if missing:
        sys.exit(f"CodeMTP tensors with no target: {missing}")
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


if __name__ == "__main__":
    main()
