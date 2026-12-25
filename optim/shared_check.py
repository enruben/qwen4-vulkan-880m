#!/home/rub/Documentos/qwen4/.venv/bin/python3
"""Comprueba el manifiesto de GGML_VK_SHARED_EXPERTS: los bytes de varios tensores leídos por /proc/<pid>/fd/<fd> + offset
son los del GGUF. Uso: shared_check.py manifest.json model.gguf [nombre ...]"""
import json, os, sys
sys.path.insert(0, os.path.expanduser("~/Documentos/qwen4/llama.cpp/gguf-py"))
import gguf

man = json.load(open(sys.argv[1])); r = gguf.GGUFReader(sys.argv[2])
names = sys.argv[3:] or ["blk.0.ffn_gate_up_exps.weight", "blk.39.ffn_down_exps.weight"]
by = {t.name: t for t in r.tensors}
print(f"manifest: pid {man['pid']} fds {man['fds']} size {[s / 2**30 for s in man['size']]} GiB, {len(man['tensors'])} tensores")
bad = 0
for n in names:
    m = man["tensors"][n]; t = by[n]
    want = bytes(r.data[t.data_offset:t.data_offset + t.n_bytes])
    with open(f"/proc/{man['pid']}/fd/{man['fds'][m['fd_index']]}", "rb") as f:
        f.seek(m["offset"]); got = f.read(len(want))
    ok = got == want and m["offset"] % 4096 == 0
    bad += not ok
    print(f"{n}: offset {m['offset']} type {m['type']} ne {m['ne']} {t.n_bytes} B -> {'IGUALES' if ok else 'DISTINTOS'}")
print("OK" if not bad else "FALLO")
sys.exit(1 if bad else 0)
