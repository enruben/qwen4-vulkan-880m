#!/usr/bin/env python3
"""Fuse each layer's ffn_gate_exps + ffn_up_exps into one ffn_gate_up_exps (pure byte re-layout, lossless).

Layout llama.cpp expects (src/llama-graph.cpp, build_moe_ffn, merged gate_up path): ne = {n_embd, 2*n_ff, n_expert};
per expert the n_ff gate rows first, then the n_ff up rows (gate = view at offset 0, up = view at n_ff).

- Reads a (split) GGUF, writes one file. All metadata KVs are copied byte-identical (raw parts), except split.* and
  general.alignment, which is set to --align (default 4096: every tensor page-aligned, for the NPU later).
- Tensor data is streamed with pread/write; page cache is dropped behind the copy.
- The MTP layers (block_count - nextn_predict_layers ..) are left unfused by default: the code-MTP shard overrides
  blk.40.ffn_{gate,up}_exps by name, a fused blk.40 would bypass it.

Usage:
  PYTHONPATH=llama.cpp/gguf-py uv run -q --no-project --with numpy --with pyyaml python optim/fuse_gate_up.py \
      IN-00001-of-00002.gguf OUT.gguf [--align 4096] [--fuse-mtp] [--verify-only] [--verify-all]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
import sys
import time

import numpy as np
from gguf import GGUFReader, GGUFValueType

CHUNK = 64 << 20


def split_paths(first: str) -> list[str]:
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", first)
    if not m:
        return [first]
    n = int(m.group(3))
    return [f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def gguf_str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def pad(n: int, a: int) -> int:
    return (n + a - 1) // a * a


class Src:
    """A tensor in one of the input files: (fd, absolute offset, nbytes)."""

    def __init__(self, fd: int, t):
        self.fd, self.off, self.n, self.t = fd, t.data_offset, int(t.n_bytes), t


def field_val(r: GGUFReader, key: str):
    f = r.fields.get(key)
    return None if f is None else f.contents()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--align", type=int, default=4096)
    ap.add_argument("--fuse-mtp", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--verify-all", action="store_true", help="also compare every copied tensor byte by byte")
    a = ap.parse_args()

    paths = split_paths(a.inp)
    readers = [GGUFReader(p) for p in paths]
    fds = [os.open(p, os.O_RDONLY) for p in paths]
    r0 = readers[0]
    arch = field_val(r0, "general.architecture")
    n_block = int(field_val(r0, f"{arch}.block_count"))
    n_mtp = int(field_val(r0, f"{arch}.nextn_predict_layers") or 0)
    n_fuse = n_block if a.fuse_mtp else n_block - n_mtp

    srcs: dict[str, Src] = {}
    order: list[str] = []
    for r, fd in zip(readers, fds):
        for t in r.tensors:
            srcs[t.name] = Src(fd, t)
            order.append(t.name)

    # output tensor list: (name, ne, type, nbytes, parts) with parts = list of Src (one) or ("fuse", gate, up)
    out_tensors = []
    fused_layers = []
    for name in order:
        m = re.match(r"blk\.(\d+)\.ffn_(gate|up)_exps\.weight$", name)
        if m and int(m.group(1)) < n_fuse:
            il = int(m.group(1))
            if m.group(2) == "up" and f"blk.{il}.ffn_gate_exps.weight" in srcs:
                continue  # emitted with gate
            g, u = srcs[f"blk.{il}.ffn_gate_exps.weight"], srcs[f"blk.{il}.ffn_up_exps.weight"]
            assert g.t.tensor_type == u.t.tensor_type, (il, g.t.tensor_type, u.t.tensor_type)
            gne, une = [int(x) for x in g.t.shape], [int(x) for x in u.t.shape]
            assert gne == une and len(gne) == 3 and g.n == u.n, (il, gne, une)
            ne = [gne[0], 2 * gne[1], gne[2]]
            out_tensors.append((f"blk.{il}.ffn_gate_up_exps.weight", ne, int(g.t.tensor_type), 2 * g.n, ("fuse", g, u)))
            fused_layers.append(il)
        else:
            s = srcs[name]
            out_tensors.append((name, [int(x) for x in s.t.shape], int(s.t.tensor_type), s.n, s))

    if a.verify_only:
        return verify(a, srcs, fused_layers)

    # KV section: raw bytes of every field, minus header pseudo-fields, split.* and general.alignment
    kv_blobs = []
    for r_name, f in r0.fields.items():
        if r_name.startswith("GGUF.") or r_name.startswith("split.") or r_name == "general.alignment":
            continue
        kv_blobs.append(b"".join(p.tobytes() for p in f.parts))
    kv_blobs.append(gguf_str("general.alignment") + struct.pack("<I", GGUFValueType.UINT32) + struct.pack("<I", a.align))

    ti = bytearray()
    offs = []
    off = 0
    for name, ne, typ, nb, _ in out_tensors:
        offs.append(off)
        ti += gguf_str(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne)
        ti += struct.pack("<I", typ) + struct.pack("<Q", off)
        off = pad(off + nb, a.align)
    total_data = off

    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(out_tensors)) + struct.pack("<Q", len(kv_blobs))
    meta = header + b"".join(kv_blobs) + bytes(ti)
    data_start = pad(len(meta), a.align)
    print(f"{arch}: {len(out_tensors)} tensors ({len(fused_layers)} fused layers: {fused_layers[0]}..{fused_layers[-1]}),"
          f" {len(kv_blobs)} KVs, data {total_data / 2**30:.2f} GiB at {data_start}", flush=True)

    tmp = a.out + ".part"
    fo = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fo, meta + bytes(data_start - len(meta)))
    pos = data_start
    t0 = time.time()
    written = 0
    since_sync = 0

    def copy(fd: int, src_off: int, n: int) -> None:
        nonlocal pos, written, since_sync
        done = 0
        while done < n:
            k = min(CHUNK, n - done)
            buf = os.pread(fd, k, src_off + done)
            assert len(buf) == k
            os.pwrite(fo, buf, pos)
            os.posix_fadvise(fd, src_off + done, k, os.POSIX_FADV_DONTNEED)
            pos += k
            done += k
            written += k
            since_sync += k
            if since_sync >= (1 << 30):
                os.fdatasync(fo)
                os.posix_fadvise(fo, 0, 0, os.POSIX_FADV_DONTNEED)
                since_sync = 0

    for i, (name, ne, typ, nb, part) in enumerate(out_tensors):
        assert pos == data_start + offs[i], (name, pos, data_start + offs[i])
        if isinstance(part, tuple):
            _, g, u = part
            n_exp = ne[2]
            pe = g.n // n_exp
            for e in range(n_exp):
                copy(g.fd, g.off + e * pe, pe)
                copy(u.fd, u.off + e * pe, pe)
        else:
            copy(part.fd, part.off, nb)
        padded = pad(nb, a.align) - nb
        if padded and i + 1 < len(out_tensors):
            os.pwrite(fo, bytes(padded), pos)
            pos += padded
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(out_tensors)}  {written / 2**30:.1f} GiB  {written / 2**20 / el:.0f} MiB/s", flush=True)
    os.fdatasync(fo)
    os.posix_fadvise(fo, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fo)
    os.replace(tmp, a.out)
    print(f"written {a.out}: {pos / 2**30:.2f} GiB in {time.time() - t0:.0f} s", flush=True)
    return verify(a, srcs, fused_layers)


def verify(a, srcs: dict[str, Src], fused_layers: list[int]) -> int:
    r = GGUFReader(a.out)
    ok = True
    al = r.fields.get("general.alignment")
    assert al is not None and int(al.contents()) == a.align, "general.alignment missing"
    bad_al = [t.name for t in r.tensors if t.data_offset % a.align]
    print(f"alignment {a.align}: {len(r.tensors) - len(bad_al)}/{len(r.tensors)} tensors aligned", flush=True)
    ok &= not bad_al
    outt = {t.name: t for t in r.tensors}

    def rd(s: Src, off: int, n: int) -> bytes:
        return os.pread(s.fd, n, s.off + off)

    def outb(t, off: int, n: int) -> bytes:
        return r.data[t.data_offset + off: t.data_offset + off + n].tobytes()

    layers = sorted({fused_layers[0], 23 if 23 in fused_layers else fused_layers[len(fused_layers) // 2], fused_layers[-1]})
    for il in layers:
        t = outt[f"blk.{il}.ffn_gate_up_exps.weight"]
        g, u = srcs[f"blk.{il}.ffn_gate_exps.weight"], srcs[f"blk.{il}.ffn_up_exps.weight"]
        n_exp = int(t.shape[2])
        pe = g.n // n_exp
        for e in (0, n_exp // 2 - 1, n_exp - 1):
            eq_g = outb(t, 2 * e * pe, pe) == rd(g, e * pe, pe)
            eq_u = outb(t, 2 * e * pe + pe, pe) == rd(u, e * pe, pe)
            print(f"  blk.{il} ({t.tensor_type.name}) expert {e}: gate {'==' if eq_g else '!='} up {'==' if eq_u else '!='}")
            ok &= eq_g and eq_u
        # whole-tensor check through hashes of the re-laid source
        h1, h2 = hashlib.sha256(), hashlib.sha256()
        for e in range(n_exp):
            h1.update(rd(g, e * pe, pe)); h1.update(rd(u, e * pe, pe))
        h2.update(outb(t, 0, 2 * g.n))
        same = h1.digest() == h2.digest()
        print(f"  blk.{il} whole tensor sha256 {'==' if same else '!='}")
        ok &= same

    copied = [n for n in outt if n in srcs]
    missing = [n for n in srcs if n not in outt and not re.match(r"blk\.(\d+)\.ffn_(gate|up)_exps\.weight$", n)]
    ok &= not missing
    print(f"copied tensors: {len(copied)}, missing: {missing}")
    if a.verify_all:
        nbad = 0
        for n in copied:
            s, t = srcs[n], outt[n]
            for o in range(0, s.n, CHUNK):
                k = min(CHUNK, s.n - o)
                if rd(s, o, k) != outb(t, o, k):
                    nbad += 1
                    print("  MISMATCH", n)
                    break
        print(f"verify-all: {len(copied) - nbad}/{len(copied)} copied tensors byte-identical")
        ok &= nbad == 0
    print("VERIFY", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
