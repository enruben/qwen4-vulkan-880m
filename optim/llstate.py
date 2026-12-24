#!/usr/bin/env python3
"""Parser del fichero de estado de secuencia de llama.cpp (slot save) para qwen4exp (memoria hybrid-idx).

Orden (llama-context.cpp state_seq_save_file + llama_memory_hybrid_idx::state_write):
  u32 magic, u32 version, u32 n_tok, i32 tokens[n_tok]
  attn  (llama_kv_cache::state_write)
  recr  (llama_memory_recurrent::state_write)
  idx   (llama_kv_cache::state_write, si existe)
Cada tensor queda como {name, off, rows, row_bytes, type}: se puede leer o sobrescribir en sitio.
Las incógnitas de formato (cell ext, rs_replay, idx presente) se resuelven probando hasta consumir el fichero exacto.

  python3 llstate.py FILE      # imprime el mapa
"""
import itertools, struct, sys

GGML_TYPES = {0: "f32", 1: "f16", 8: "q8_0", 30: "bf16"}


class R:
    def __init__(self, b, off=0):
        self.b, self.o = b, off

    def u32(self):
        v = struct.unpack_from("<I", self.b, self.o)[0]; self.o += 4; return v

    def i32(self):
        v = struct.unpack_from("<i", self.b, self.o)[0]; self.o += 4; return v

    def u64(self):
        v = struct.unpack_from("<Q", self.b, self.o)[0]; self.o += 8; return v

    def skip(self, n):
        if self.o + n > len(self.b):
            raise ValueError("eof")
        self.o += n


def parse_kv(r, tag, cell_ext, out):
    n_stream = r.u32()
    if n_stream > 8:
        raise ValueError(f"{tag}: n_stream {n_stream}")
    cells = []
    for s in range(n_stream):
        cc = r.u32()
        if cc == 0:
            continue
        if cc > 10_000_000:
            raise ValueError(f"{tag}: cell_count {cc}")
        for _ in range(cc):
            pos = r.i32(); nsq = r.u32()
            if nsq > 64:
                raise ValueError(f"{tag}: n_seq_id {nsq}")
            if cell_ext:
                r.skip(12)
            r.skip(4 * nsq)
            cells.append(pos)
        v_trans = r.u32(); n_layer = r.u32(); n_rot_k = r.u32(); n_rot_v = r.u32()
        if v_trans > 1 or n_layer > 128:
            raise ValueError(f"{tag}: v_trans {v_trans} n_layer {n_layer}")
        for kind in ("k", "v"):
            if kind == "v" and v_trans:
                raise ValueError(f"{tag}: v transpuesta no soportada")
            for il in range(n_layer):
                if kind == "v" and (r.o + 12 > len(r.b) or struct.unpack_from("<i", r.b, r.o)[0] not in GGML_TYPES):
                    break  # caché sin V (indexador): las capas con v nulo no escriben nada
                t = r.i32(); rb = r.u64()
                if t not in GGML_TYPES or rb == 0 or rb > 1 << 24:
                    raise ValueError(f"{tag}: {kind}{il} type {t} row {rb}")
                out.append(dict(name=f"{tag}.{kind}{il}", off=r.o, rows=cc, row_bytes=rb, type=GGML_TYPES[t]))
                r.skip(cc * rb)
        out.append(dict(name=f"{tag}.meta", n_rot_k=n_rot_k, n_rot_v=n_rot_v, cells=len(cells),
                        pos0=cells[0] if cells else None, pos1=cells[-1] if cells else None))
    return cells


def parse_recr(r, rs_replay, n_layer_hint, out):
    cc = r.u32()
    if cc == 0 or cc > 64:
        raise ValueError(f"recr: cell_count {cc}")
    for _ in range(cc):
        pos = r.i32(); nsq = r.u32()
        if nsq > 64:
            raise ValueError("recr n_seq_id")
        r.skip(4 * nsq)
        if rs_replay:
            out.append(dict(name="recr.meta", pos=pos, rs_pend_off=r.o, rs_pend=struct.unpack_from("<I", r.b, r.o)[0]))
            r.skip(4)
    s_trans = r.u32(); n_layer = r.u32()
    if s_trans != 0 or n_layer > 128:
        raise ValueError(f"recr: s_trans {s_trans} n_layer {n_layer}")
    # capas con r: no se sabe cuáles; se lee mientras el siguiente u32 sea un tipo válido seguido de un tamaño razonable
    rl = []
    while True:
        save = r.o
        t = r.i32(); rb = r.u64()
        if t not in GGML_TYPES or rb == 0 or rb > 1 << 24:
            r.o = save; break
        # heurística: r de GDN y s de GDN tienen tamaños muy distintos; la primera s rompe la serie de r
        if rl and rb != rl[0]["row_bytes"]:
            r.o = save; break
        ent = dict(name=f"recr.r{len(rl)}", off=r.o, rows=cc, row_bytes=rb, type=GGML_TYPES[t]); r.skip(cc * rb)
        rl.append(ent); out.append(ent)
        # PLE conv history (p_l): u64 size + datos, solo en algunas capas; se detecta si el siguiente valor no es un tipo
        save2 = r.o
        maybe = struct.unpack_from("<i", r.b, r.o)[0]
        if maybe not in GGML_TYPES:
            pb = r.u64()
            if 0 < pb < 1 << 24:
                out.append(dict(name=f"recr.p{len(rl) - 1}", off=r.o, rows=cc, row_bytes=pb, type="f32")); r.skip(cc * pb)
            else:
                r.o = save2
    sl = []
    while len(sl) < len(rl):
        t = r.i32(); rb = r.u64()
        if t not in GGML_TYPES:
            raise ValueError(f"recr: s type {t}")
        ent = dict(name=f"recr.s{len(sl)}", off=r.o, rows=cc, row_bytes=rb, type=GGML_TYPES[t]); r.skip(cc * rb)
        sl.append(ent); out.append(ent)
    if rs_replay:
        # entradas pendientes del rollback (spk, spv, spgb por capa): u64 row size + datos, hasta que deje de parecer un tamaño
        k = 0
        while r.o + 8 <= len(r.b):
            rb = struct.unpack_from("<Q", r.b, r.o)[0]
            if not (0 < rb < 1 << 24):
                break
            r.o += 8
            out.append(dict(name=f"recr.replay{k}", off=r.o, rows=cc, row_bytes=rb, type="f32")); r.skip(cc * rb); k += 1
    return n_layer


def parse(path):
    b = open(path, "rb").read()
    r0 = R(b)
    magic, version, n_tok = r0.u32(), r0.u32(), r0.u32()
    tokens = list(struct.unpack_from(f"<{n_tok}i", b, r0.o)); r0.o += 4 * n_tok
    errs = []
    for ext_a, ext_i, replay, has_idx in itertools.product((False, True), (False, True), (False, True), (True, False)):
        r = R(b, r0.o); out = []
        try:
            parse_kv(r, "attn", ext_a, out)
            parse_recr(r, replay, None, out)
            if has_idx:
                parse_kv(r, "idx", ext_i, out)
            tail_ok = r.o == len(b) or (r.o + 4 <= len(b) and struct.unpack_from("<I", b, r.o)[0] in (0x504b4353, 0x54464453))
            if tail_ok:
                return dict(payload_end=r.o, magic=magic, version=version, tokens=tokens, size=len(b), variant=dict(attn_ext=ext_a, idx_ext=ext_i, rs_replay=replay, idx=has_idx), tensors=out, bytes=b)
            errs.append(f"{(ext_a, ext_i, replay, has_idx)}: sobran {len(b) - r.o} bytes")
        except (ValueError, struct.error) as e:
            errs.append(f"{(ext_a, ext_i, replay, has_idx)}: {e}")
    raise ValueError("ninguna variante consume el fichero:\n  " + "\n  ".join(errs))


if __name__ == "__main__":
    st = parse(sys.argv[1])
    print(f"payload_end {st['payload_end']} (apéndice del servidor: {st['size'] - st['payload_end']} bytes)")
    print(f"magic {st['magic']:#x} version {st['version']} tokens {len(st['tokens'])} size {st['size']} variant {st['variant']}")
    for t in st["tensors"]:
        if "off" in t:
            print(f"  {t['name']:12s} {t['type']:5s} rows {t['rows']:6d} row_bytes {t['row_bytes']:8d} off {t['off']}")
        else:
            print(f"  {t}")
