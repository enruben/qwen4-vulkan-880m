#!/usr/bin/env python3
"""Build the draft-vocabulary GGUF (d2t) for the Qwen4 MTP draft head.

  python -I make_d2t.py MODEL-00001-of-00002.gguf d2t-64k-ids.txt OUT.gguf [HEAD_TYPE]

The draft head scores only the token ids listed in the ids file (65,536 of 248,320) instead of the full vocabulary, so
each draft step reads 0.11 GB of LM head instead of 0.42 GB. The GGUF holds two tensors:
  - d2t: the target-vocabulary ids (I64, sorted);
  - blk.40.nextn.shared_head_head.weight: those rows of output.weight, copied byte for byte (Q6_K), or requantized to
    HEAD_TYPE (e.g. q4_K) with libggml (dequantize_row_q6_K + ggml_quantize_chunk, no imatrix).
The target model still verifies every token with its full LM head, so the output is unchanged (lossless); a smaller
head only changes how often the draft is accepted. Load it with --shard (patch 0002). Needs gguf-py (from the
llama.cpp checkout) and numpy; HEAD_TYPE also needs libggml-base.so (LIBGGML).
"""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
import gguf  # noqa: E402

LIBGGML = os.environ.get("LIBGGML", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "build", "bin", "libggml-base.so"))

if len(sys.argv) not in (4, 5):
    sys.exit(__doc__)
shard, ids_path, out = sys.argv[1:4]
head_type = gguf.GGMLQuantizationType[sys.argv[4].upper()] if len(sys.argv) == 5 else gguf.GGMLQuantizationType.Q6_K


def requantize(q6, qt):
    """Q6_K rows -> float32 -> qt, both steps with libggml so the bytes match the engine's own quantizer."""
    lib = ctypes.CDLL(LIBGGML)
    lib.dequantize_row_q6_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    bs6, ts6 = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q6_K]
    n_rows, n_per_row = q6.shape[0], q6.shape[1] // ts6 * bs6
    f = np.empty((n_rows, n_per_row), dtype=np.float32)
    lib.dequantize_row_q6_K(q6.ctypes.data, f.ctypes.data, f.size)
    bs, ts = gguf.GGML_QUANT_SIZES[qt]
    q = np.zeros((n_rows, n_per_row // bs * ts), dtype=np.uint8)
    n = lib.ggml_quantize_chunk(int(qt), f.ctypes.data, q.ctypes.data, 0, n_rows, n_per_row, None)
    assert n == q.nbytes, (n, q.nbytes)
    return q


r = gguf.GGUFReader(shard)
t = next(x for x in r.tensors if x.name == "output.weight")
assert t.tensor_type == gguf.GGMLQuantizationType.Q6_K, t.tensor_type
V = int(t.shape[1])
rows = np.asarray(t.data).reshape(V, -1)  # bytes per row

d2t = np.array([int(x) for x in open(ids_path).read().split()], dtype=np.int64)
assert len(d2t) > 0 and np.all(np.diff(d2t) > 0) and d2t[-1] < V, "ids must be sorted, unique and < vocab size"

w = gguf.GGUFWriter(out, arch="qwen4exp")
w.add_tensor("d2t", d2t)
head = np.ascontiguousarray(rows[d2t])
if head_type != gguf.GGMLQuantizationType.Q6_K:
    head = requantize(head, head_type)
w.add_tensor("blk.40.nextn.shared_head_head.weight", head, raw_dtype=head_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{out}: {len(d2t)} of {V} tokens, {head.nbytes / 1e6:.0f} MB of LM head ({head_type.name})")
