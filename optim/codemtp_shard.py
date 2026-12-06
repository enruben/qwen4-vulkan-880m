#!/usr/bin/env python3
"""Shard GGUF que sustituye la cabeza MTP (blk.40.*) del modelo principal por la de CodeMTP (beanscrack).

  python -I codemtp_shard.py OUT.gguf [--qtype Q8_0|Q5_K|keep]

- Toma los tensores blk.40.* BF16/F32 de CodeMTP y los escribe con los nombres y formas del GGUF principal:
  hc_{attn,ffn}_down + hc_{attn,ffn}_inject se fusionan en hc_*_down_inject (filas de down y después las de inject).
- Tipos: F32 y BF16 se conservan como en el principal; el resto pasa a --qtype (por defecto Q8_0).
- No incluye output ni token_embd: los de CodeMTP coinciden con los del principal (coseno 0,9998 frente al Q6_K),
  así que el borrador sigue usando la LM head del principal y el d2t de 64K.
- El shard lleva shard.override_tensors = true; el cargador (rama qwen4-opt) solo permite sustituir con esa clave.
"""
import argparse, ctypes, glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py"))
import numpy as np
import gguf
from gguf import quants

MAIN = sorted(glob.glob(os.path.expanduser("~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*00001-of-*.gguf")))[0]
CODE = os.path.expanduser("~/.lmstudio/models/qwen4-drafts/Qwen4-35B-A3B-MTP-coding-BF16.gguf")
T = gguf.GGMLQuantizationType
LIBGGML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "build", "bin", "libggml-base.so")


def quantize(x, qt):
    """gguf-py para los tipos que sabe cuantizar; ggml_quantize_chunk de libggml (sin imatrix) para el resto (K-quants)."""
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
    ap.add_argument("out")
    ap.add_argument("--qtype", default="Q8_0")
    a = ap.parse_args()

    m = {t.name: t for t in gguf.GGUFReader(MAIN).tensors if t.name.startswith("blk.40.")}
    c = {t.name: t for t in gguf.GGUFReader(CODE).tensors}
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
        sys.exit(f"tensores de CodeMTP sin destino: {missing}")
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


if __name__ == "__main__":
    main()
