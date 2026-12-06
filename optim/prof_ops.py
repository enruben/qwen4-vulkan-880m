#!/usr/bin/env python3
"""Ops no-matmul por grafo del objetivo (n=1 decode; n=2 verificación MTP) desde el server.log de prof_decode.py.
Uso: prof_ops.py logs/X-decprof.server.log [N] [n_tokens]"""
import re, sys, collections
txt = open(sys.argv[1], errors="replace").read(); N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
blocks = [b.split("Total time")[0] for b in txt.split("Vulkan Timings:")[1:] if "GATED_DELTA_NET" in b and "m=248320 n=" + (sys.argv[3] if len(sys.argv) > 3 else "1") + " " in b][-200:]
ops, cnt = collections.Counter(), collections.Counter(); mm = 0.0
for body in blocks:
    for l in body.strip().splitlines():
        m = re.match(r"(.+?): (\d+) x ([\d.]+) (us|ms)", l.strip())
        if not m: continue
        v = int(m.group(2)) * float(m.group(3)) * (1000 if m.group(4) == "ms" else 1)
        if "MUL_MAT" in m.group(1): mm += v; continue
        k = m.group(1).strip()[:120]; ops[k] += v; cnt[k] += int(m.group(2))
n = len(blocks)
print(f"{n} grafos | matmul {mm/n/1000:.2f} ms | no-matmul {sum(ops.values())/n/1000:.2f} ms, {sum(cnt.values())/n:.0f} despachos")
for k, v in ops.most_common(N): print(f"{v/n:8.1f} us {cnt[k]/n:6.1f}x {v/cnt[k]:6.1f} us/u  {k}")
