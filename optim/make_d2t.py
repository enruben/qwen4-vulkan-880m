#!/usr/bin/env python3
"""GGUF extra con recorte de vocabulario del borrador MTP: d2t (I64, ids del objetivo) y blk.40.nextn.shared_head_head
(filas Q6_K de output.weight copiadas tal cual, sin recuantizar). Selección: tokens más frecuentes del corpus + ids bajos
+ todos los ids >= 247900 (especiales). Uso: make_d2t.py shard1.gguf K out.gguf ids1.txt [ids2.txt ...]"""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py"))
import gguf
shard, K, out, idfiles = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
r = gguf.GGUFReader(shard)
t = next(x for x in r.tensors if x.name == "output.weight")
V = int(t.shape[1]); assert t.tensor_type == gguf.GGMLQuantizationType.Q6_K, t.tensor_type
rows = np.asarray(t.data).reshape(V, -1)  # bytes por fila
cnt = collections.Counter(i for f in idfiles for i in json.load(open(f)))
S = set(range(247900, V))
for tok, _ in cnt.most_common():
    if len(S) >= K: break
    S.add(tok)
i = 0
while len(S) < K:
    S.add(i); i += 1
d2t = np.array(sorted(S), dtype=np.int64)
w = gguf.GGUFWriter(out, arch="qwen4exp")
w.add_tensor("d2t", d2t)
w.add_tensor("blk.40.nextn.shared_head_head.weight", np.ascontiguousarray(rows[d2t]), raw_dtype=gguf.GGMLQuantizationType.Q6_K)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(out, "K", K, "V", V, "bytes/fila", rows.shape[1], "del corpus", len(S & set(cnt)), "MB", rows.shape[1] * K / 1e6)
