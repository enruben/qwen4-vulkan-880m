#!/usr/bin/env python3
"""Build the draft-vocabulary GGUF (d2t) for the Qwen4 MTP draft head.

  python -I make_d2t.py MODEL-00001-of-00002.gguf d2t-64k-ids.txt OUT.gguf

The draft head scores only the token ids listed in the ids file (65,536 of 248,320) instead of the full vocabulary, so
each draft step reads 0.11 GB of LM head instead of 0.42 GB. The GGUF holds two tensors:
  - d2t: the target-vocabulary ids (I64, sorted);
  - blk.40.nextn.shared_head_head.weight: those rows of output.weight, copied byte for byte (Q6_K, no requantization).
The target model still verifies every token with its full LM head, so the output is unchanged (lossless).
Load it with --shard (patch 0002). Needs gguf-py (from the llama.cpp checkout) and numpy.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
import gguf  # noqa: E402

if len(sys.argv) != 4:
    sys.exit(__doc__)
shard, ids_path, out = sys.argv[1:]

r = gguf.GGUFReader(shard)
t = next(x for x in r.tensors if x.name == "output.weight")
assert t.tensor_type == gguf.GGMLQuantizationType.Q6_K, t.tensor_type
V = int(t.shape[1])
rows = np.asarray(t.data).reshape(V, -1)  # bytes per row

d2t = np.array([int(x) for x in open(ids_path).read().split()], dtype=np.int64)
assert len(d2t) > 0 and np.all(np.diff(d2t) > 0) and d2t[-1] < V, "ids must be sorted, unique and < vocab size"

w = gguf.GGUFWriter(out, arch="qwen4exp")
w.add_tensor("d2t", d2t)
w.add_tensor("blk.40.nextn.shared_head_head.weight", np.ascontiguousarray(rows[d2t]), raw_dtype=gguf.GGMLQuantizationType.Q6_K)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{out}: {len(d2t)} of {V} tokens, {rows.shape[1] * len(d2t) / 1e6:.0f} MB of LM head")
