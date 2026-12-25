#!/usr/bin/env python3
"""Compara dos estados de slot de llama.cpp tensor a tensor (error relativo L2 y coseno).

  statediff.py A.bin B [B2 ...]     # B: slot .bin de llama.cpp o volcado Q4MSNAP1 de FLM (.snap, se convierte)
Por tensor: rel = |a-b| / |a|. Para K/V e idx también por tramo de posiciones (cuartiles) para ver la deriva con la
posición. Si rs_pend != 0 en alguno, conv/PLE no son comparables columna a columna (se avisa).
"""
import os, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import llstate as L, flm_state as C

DT = {"f16": np.float16, "f32": np.float32}


def load(path, ids=None):
    tmp = None
    if open(path, "rb").read(8) == b"Q4MSNAP1":
        s = C.load(path)
        tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=os.environ.get("TMPDIR")).name
        C.serialize(path, list(s["tokens"]), tmp)
        path = tmp
    st = L.parse(path)
    if tmp:
        os.remove(tmp)
    T = {}
    meta = {}
    for t in st["tensors"]:
        if "off" not in t:
            meta[t["name"]] = t
            continue
        a = np.frombuffer(st["bytes"], dtype=DT[t["type"]], count=t["rows"] * t["row_bytes"] // np.dtype(DT[t["type"]]).itemsize,
                          offset=t["off"]).astype(np.float32).reshape(t["rows"], -1)
        T[t["name"]] = a
    return T, meta


def rel(a, b):
    na = np.linalg.norm(a)
    return float(np.linalg.norm(a - b) / na) if na else float("nan")


def cos(a, b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a.ravel() @ b.ravel()) / d) if d else float("nan")


def diff(A, mA, B, mB, tag, quart=True):
    rows = {}
    pend = (mA.get("recr.meta", {}).get("rs_pend"), mB.get("recr.meta", {}).get("rs_pend"))
    for n, a in A.items():
        if n not in B or n.startswith("recr.replay"):
            continue
        b = B[n]
        if a.shape != b.shape:
            print(f"  {n}: formas distintas {a.shape} {b.shape}"); continue
        pa, pb = pend[0] or 0, pend[1] or 0
        if n.startswith("recr.r"):   # [ventana de 3 | pendientes]: las 3 últimas posiciones están en pend..pend+2
            a, b = a.reshape(9, 8192)[pa:pa + 3], b.reshape(9, 8192)[pb:pb + 3]
            rows.setdefault("conv.qk", []).append((rel(a[:, :4096], b[:, :4096]), cos(a[:, :4096], b[:, :4096])))
            rows.setdefault("conv.v", []).append((rel(a[:, 4096:], b[:, 4096:]), cos(a[:, 4096:], b[:, 4096:])))
            continue
        if n.startswith("recr.p"):
            a, b = a.reshape(15, 8192)[pa:pa + 9], b.reshape(15, 8192)[pb:pb + 9]
        if n.startswith("recr.s") and pa != pb:
            continue                 # estados ssm en posiciones distintas: no comparables
        if n.startswith("idx.k"):
            rows.setdefault("idx.raw", []).append((rel(a[:, :128], b[:, :128]), cos(a[:, :128], b[:, :128])))
            # el pool solo vale en la celda rep de cada grupo (REP_ROTATE): se compara donde los dos tienen dato
            ok = (np.abs(a[:, 128:]).sum(1) > 0) & (np.abs(b[:, 128:]).sum(1) > 0)
            rows.setdefault("idx.pool", []).append((rel(a[ok, 128:], b[ok, 128:]), cos(a[ok, 128:], b[ok, 128:])))
            continue
        kind = n.rstrip("0123456789")
        r = [rel(a, b), cos(a, b)]
        if quart and kind in ("attn.k", "attn.v") and len(a) >= 8:
            q = len(a) // 4
            r += [rel(a[i * q:(i + 1) * q], b[i * q:(i + 1) * q]) for i in range(4)] + [rel(a[-16:], b[-16:])]
        rows.setdefault(kind, []).append(tuple(r))
    print(f"== {tag}  (rs_pend A/B = {pend})")
    for kind, rs in rows.items():
        m = np.array(rs)
        line = f"  {kind:9s} n={len(rs):2d} rel media {m[:, 0].mean():.4f} máx {m[:, 0].max():.4f} | 1-cos media {1 - m[:, 1].mean():.2e}"
        print(line)
        print("     por capa rel: " + " ".join(f"{x:.3f}" for x in m[:, 0]))
        if m.shape[1] > 2:
            print("     rel por cuartil de posición (media de capas): " + " ".join(f"{x:.4f}" for x in m[:, 2:6].mean(0)) + f" | últimas 16: {m[:, 6].mean():.4f}")
    return rows


if __name__ == "__main__":
    A, mA = load(sys.argv[1])
    for p in sys.argv[2:]:
        B, mB = load(p)
        diff(A, mA, B, mB, f"{os.path.basename(sys.argv[1])} vs {p}")
