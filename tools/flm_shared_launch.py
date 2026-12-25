#!/usr/bin/env python3
"""Shared experts test launcher: llama.cpp's routed experts in memfds, as the llama.cpp side will hand them to FastFlowLM.

  flm_shared_launch.py --gguf FUSED.gguf --manifest DIR/manifest.json [--fds N] -- podman run ... q4m_run ...
  flm_shared_launch.py --from LLAMA_MANIFEST.json --manifest DIR/manifest.json -- podman run ... q4m_run ...

Copies every `blk.N.ffn_gate_up_exps.weight` / `blk.N.ffn_down_exps.weight` of the fused GGUF (fuse_gate_up.py) into
N memfds (layers split in N contiguous groups), each tensor at a 4 KiB-aligned offset with >= 4 KiB of slack after it
(the NPU overlay's DMA reads up to ~300 B past a tensor's last row). Writes the manifest that q4m_run reads
(Q4M_SHARED_MANIFEST, qwen4_moe_shared.hpp):
  {"pid": P, "fds": [...], "size": [bytes per fd], "tensors": {name: {"fd_index", "offset", "type", "ne", "nb"}}}
then puts the memfds at fds 3 .. 3 + N - 1 and execs the command (`--preserve-fds N` is added after `podman run`).
The memfds live as long as the command: FLM's copy of the experts is gone, these pages are the only one.
--from: no copy; the memfds of a running llama-server (GGML_VK_SHARED_EXPERTS=<its manifest>) are opened through
/proc/<pid>/fd/<fd> and its manifest is copied to --manifest (same format, fd_index into the same order).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES

PAGE = 4096
SLACK = 4096
NAME = re.compile(r"blk\.(\d+)\.ffn_(gate_up|down)_exps\.weight$")


def up(n: int, a: int = PAGE) -> int:
    return (n + a - 1) // a * a


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", help="the fused GGUF to copy the experts from")
    ap.add_argument("--from", dest="src", help="a running llama-server's manifest: share its memfds")
    ap.add_argument("--manifest", required=True, help="where to write the manifest (mount it into the container)")
    ap.add_argument("--fds", type=int, default=1, help="memfds to split the layers into (default 1)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command")
    if a.src:
        man = json.load(open(a.src))
        fds = [os.open(f"/proc/{man['pid']}/fd/{fd}", os.O_RDWR) for fd in man["fds"]]
        for fd, size in zip(fds, man["size"]):
            if os.fstat(fd).st_size < size:
                sys.exit(f"{a.src}: fd smaller than the manifest says")
        print(f"flm_shared_launch: {len(fds)} memfd(s) of llama-server {man['pid']}, {sum(man['size']) / 2**30:.2f} GiB",
              file=sys.stderr, flush=True)
        exec_with(fds, man, a.manifest, cmd)
    if not a.gguf:
        ap.error("--gguf or --from")

    r = GGUFReader(a.gguf)
    layers: dict[int, dict[str, object]] = {}
    for t in r.tensors:
        m = NAME.match(t.name)
        if m:
            layers.setdefault(int(m.group(1)), {})[m.group(2)] = t
    # only the layers with fused gate_up (the MTP layer keeps gate / up apart)
    ls = sorted(il for il, d in layers.items() if "gate_up" in d and "down" in d)
    if not ls or ls != list(range(len(ls))):
        sys.exit(f"{a.gguf}: no fused experts for layers 0..N (found {ls})")
    n_fd = max(1, min(a.fds, len(ls)))
    groups = [ls[i * len(ls) // n_fd:(i + 1) * len(ls) // n_fd] for i in range(n_fd)]

    # layout
    tensors, sizes, plan = {}, [], []
    for fi, g in enumerate(groups):
        off = 0
        for il in g:
            for kind in ("gate_up", "down"):
                t = layers[il][kind]
                ne = [int(x) for x in t.shape] + [1] * (4 - len(t.shape))
                tsize = int(t.n_bytes)
                tn = t.tensor_type.name   # Q4_K -> q4_K, as ggml_type_name
                blk, tsz = GGML_QUANT_SIZES[t.tensor_type]
                nb = [tsz, ne[0] // blk * tsz]
                nb += [nb[1] * ne[1], nb[1] * ne[1] * ne[2]]
                if nb[3] != tsize:
                    sys.exit(f"{t.name}: {tsize} B, expected {nb[3]}")
                name = f"blk.{il}.ffn_{kind}_exps.weight"
                tensors[name] = {"fd_index": fi, "offset": off, "type": tn[:-1].lower() + tn[-1] if tn.endswith("_K") else tn.lower(),
                                 "ne": ne, "nb": nb}
                plan.append((fi, off, int(t.data_offset), tsize))
                off = up(off + tsize + SLACK)
        sizes.append(off)

    t0 = time.monotonic()
    src = os.open(a.gguf, os.O_RDONLY)
    mfds = []
    for fi, size in enumerate(sizes):
        fd = os.memfd_create(f"qwen4-experts-{fi}", os.MFD_CLOEXEC)
        os.ftruncate(fd, size)
        mfds.append(fd)
    for fi, off, soff, n in plan:
        os.lseek(mfds[fi], off, os.SEEK_SET)
        done = 0
        while done < n:
            k = os.sendfile(mfds[fi], src, soff + done, min(n - done, 1 << 30))
            if k <= 0:
                sys.exit("sendfile: short copy")
            done += k
        os.posix_fadvise(src, soff, n, os.POSIX_FADV_DONTNEED)   # no second copy in the page cache
    os.close(src)
    total = sum(sizes)
    print(f"flm_shared_launch: {len(tensors)} tensors of {len(ls)} layers in {n_fd} memfd(s), {total / 2**30:.2f} GiB, "
          f"{time.monotonic() - t0:.1f} s", file=sys.stderr, flush=True)

    man = {"pid": os.getpid(), "size": sizes, "tensors": tensors, "source": os.path.abspath(a.gguf)}
    exec_with(mfds, man, a.manifest, cmd)


def exec_with(mfds: list[int], man: dict, manifest: str, cmd: list[str]) -> None:
    """put mfds at fds 3 .. 3 + n - 1 (manifest order), write the manifest with those fds, exec cmd"""
    n_fd = len(mfds)
    hi = [os.dup(fd) for fd in mfds]   # out of the way of 3.. first
    for fd in mfds:
        os.close(fd)
    moved = []
    for i, fd in enumerate(hi):
        target = 3 + i
        if fd == target:
            os.set_inheritable(fd, True)
        else:
            os.dup2(fd, target, inheritable=True)
        moved.append(target)
    for fd in hi:
        if fd not in moved:
            os.close(fd)
    man = dict(man, pid=os.getpid(), fds=moved)
    with open(manifest + ".tmp", "w") as f:
        json.dump(man, f, indent=0)
    os.replace(manifest + ".tmp", manifest)
    if cmd[:2] == ["podman", "run"] and "--preserve-fds" not in cmd:
        cmd = cmd[:2] + ["--preserve-fds", str(n_fd)] + cmd[2:]
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    sys.exit(main())
