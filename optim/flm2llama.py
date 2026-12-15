#!/usr/bin/env python3
"""Convierte el volcado de FLM (q4m_run --dump, Q4MSNAP1) en un estado de slot de llama.cpp (qwen4exp, hybrid-idx).

Usa como plantilla un estado nativo de llama.cpp del MISMO prompt (misma longitud): de él toma la cabecera y los metadatos
(celdas, posiciones); los datos de K/V, conv, ssm, historia PLE e indexador salen de FLM. Mapeo (medido el 15-dic):
  attn K/V    : FLM bf16 [L][512] -> f16, mismo orden (K ya normalizada y rotada en los dos).
  conv (r)    : fila [9][8192]; con rs_pend = 0 las columnas 0..2 son las posiciones P-3..P-1 (FLM: anillo p % 3);
                canales v (4096..8191) con las cabezas reordenadas: cabeza llama h <- FLM VPERM[h].
  ssm (s)     : [32][128][128]; cabeza llama h <- FLM VPERM[h], traspuesta.
  PLE (p1)    : fila [15][8192]; columnas 0..8 = posiciones P-9..P-1 (FLM: anillo p % 9).
  idx.k       : f16 [L][256]; [:, :128] = idx_raw; [:, 128:] = idx_pool de su grupo de 4 (la media del grupo es el pool).
  replay      : a cero y rs_pend = 0 (FLM aplica todos los tokens al estado).

  flm2llama.py TEMPLATE.bin FLM.snap OUT.bin [--keep-template-idx2]
"""
import struct, sys
import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import llstate as L
import flmsnap as F

VPERM = [2 * h for h in range(16)] + [2 * h + 1 for h in range(16)]
GDN = [il for il in range(40) if il % 4 != 3]


def convert(tpl_path, snap_path, out_path, keep_idx2=False):
    st = L.parse(tpl_path)
    s = F.load(snap_path)
    P = s["length"]
    buf = bytearray(st["bytes"][: st["payload_end"]])
    T = {t["name"]: t for t in st["tensors"]}
    assert T["attn.meta"]["cells"] == P, f"plantilla de {T['attn.meta']['cells']} celdas, FLM de {P}"

    def put(name, arr):
        t = T[name]
        dt = {"f16": np.float16, "f32": np.float32}[t["type"]]
        a = np.ascontiguousarray(arr, dtype=dt).ravel()
        assert a.nbytes == t["rows"] * t["row_bytes"], (name, a.nbytes, t["rows"] * t["row_bytes"])
        buf[t["off"]: t["off"] + a.nbytes] = a.tobytes()

    def getf(name, dt):
        t = T[name]
        return np.frombuffer(buf, dtype=dt, count=t["rows"] * t["row_bytes"] // np.dtype(dt).itemsize, offset=t["off"]).astype(np.float32)

    for a in range(s["N_ATTN"]):
        put(f"attn.k{a}", s["kc"][a])
        put(f"attn.v{a}", s["vc"][a])
        k = getf(f"idx.k{a}", np.float16).reshape(P, 256)
        k[:, :128] = s["idx_raw"][a]
        if not keep_idx2:
            pool = s["idx_pool"][a]
            g = np.arange(P) // 4
            ok = g < pool.shape[0]
            k[ok, 128:] = pool[g[ok]]
        put(f"idx.k{a}", k)
    for j, il in enumerate(GDN):
        c = s["conv"][il].reshape(3, 8192)
        rows = np.zeros((9, 8192), np.float32)
        for t in range(3):
            col = c[(P - 3 + t) % 3].copy()
            v = col[4096:].reshape(32, 128)
            col[4096:] = v[VPERM].ravel()
            rows[t] = col
        put(f"recr.r{j}", rows)
        ss = s["ssm"][il].reshape(32, 128, 128)
        put(f"recr.s{j}", ss[VPERM].transpose(0, 2, 1))
    # la historia PLE viaja con la única capa que tiene p (recr.p1)
    pn = [n for n in T if n.startswith("recr.p")]
    assert len(pn) == 1, pn
    ph = s["ple_hist"].reshape(9, 8192)
    rows = np.zeros((T[pn[0]]["row_bytes"] // 4 // 8192, 8192), np.float32)
    for t in range(9):
        rows[t] = ph[(P - 9 + t) % 9]
    put(pn[0], rows)
    for n in T:
        if n.startswith("recr.replay"):
            put(n, np.zeros(T[n]["rows"] * T[n]["row_bytes"] // 4, np.float32))
    struct.pack_into("<I", buf, T["recr.meta"]["rs_pend_off"], 0)
    open(out_path, "wb").write(buf)
    print(f"{out_path}: {len(buf)} bytes, {P} posiciones de FLM")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], sys.argv[3], "--keep-template-idx2" in sys.argv)


# ---- sin plantilla: serializa el estado entero (formato medido el 15-dic sobre la rama qwen4-opt) ----
def serialize(snap_path, ids, out_path, n_stream=1):
    """ids: los tokens del prompt (al menos length); escribe el estado de los primeros length tokens.
    n_stream: streams de la caché del servidor (-np N sin --kv-unified: N); los datos van en el primero y el resto vacío
    (al restaurar, llama.cpp los lleva al stream de la secuencia destino)."""
    s = F.load(snap_path)
    P = s["length"]
    assert list(s["tokens"]) == list(ids[:P]), "los tokens del volcado no son el prompt"
    o = bytearray()
    u32 = lambda v: o.extend(struct.pack("<I", v))
    i32 = lambda v: o.extend(struct.pack("<i", v))
    u64 = lambda v: o.extend(struct.pack("<Q", v))
    arr = lambda a, dt: o.extend(np.ascontiguousarray(a, dtype=dt).tobytes())
    u32(0x67677371); u32(4)                                  # LLAMA_STATE_SEQ_MAGIC, VERSION
    toks = [-1, 1, P] + [int(t) for t in ids[:P]] + [0]       # server_tokens::serialize
    u32(len(toks)); o.extend(struct.pack(f"<{len(toks)}i", *toks))

    def cells_meta():
        for p in range(P):
            i32(p); u32(1); i32(p); i32(p); i32(int(ids[p])); i32(0)   # pos, n_seq_id, ext {x, y, tok}, seq 0

    # atención
    u32(n_stream); u32(P); cells_meta()
    u32(0); u32(s["N_ATTN"]); u32(0); u32(0)
    for kind in ("kc", "vc"):
        for a in range(s["N_ATTN"]):
            i32(1); u64(1024); arr(s[kind][a], np.float16)
    for _ in range(n_stream - 1):
        u32(0)
    # recurrente
    u32(1); i32(P - 1); u32(0); u32(0)                        # 1 celda, pos, n_seq_id 0 (como el nativo), rs_pend 0
    u32(0); u32(40)
    ph = s["ple_hist"].reshape(9, 8192)
    for j, il in enumerate(GDN):
        c = s["conv"][il].reshape(3, 8192)
        rows = np.zeros((9, 8192), np.float32)
        for t in range(3):
            col = c[(P - 3 + t) % 3].copy()
            col[4096:] = col[4096:].reshape(32, 128)[VPERM].ravel()
            rows[t] = col
        i32(0); u64(rows.nbytes); arr(rows, np.float32)
        if il == 1:                                           # la historia PLE va con la capa 1
            pr = np.zeros((15, 8192), np.float32)
            for t in range(9):
                pr[t] = ph[(P - 9 + t) % 9]
            u64(pr.nbytes); arr(pr, np.float32)
    for il in GDN:
        ss = s["ssm"][il].reshape(32, 128, 128)[VPERM].transpose(0, 2, 1)
        i32(0); u64(ss.nbytes); arr(ss, np.float32)
    for il in GDN:                                            # entradas pendientes del rollback: vacías
        for nb in (49152, 98304, 1536):
            u64(nb); o.extend(bytes(nb))
    # indexador
    u32(n_stream); u32(P); cells_meta()
    u32(0); u32(s["N_ATTN"]); u32(0); u32(0)
    g = np.arange(P) // 4
    for a in range(s["N_ATTN"]):
        k = np.zeros((P, 256), np.float32)
        k[:, :128] = s["idx_raw"][a]
        pool = s["idx_pool"][a]; ok = g < pool.shape[0]
        k[ok, 128:] = pool[g[ok]]
        i32(1); u64(512); arr(k, np.float16)
    for _ in range(n_stream - 1):
        u32(0)
    open(out_path, "wb").write(o)
    return len(o)
