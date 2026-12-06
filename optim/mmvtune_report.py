#!/usr/bin/env python3
"""Resumen del barrido mat-vec (queue-mmvtune.sh): µs por caso y variante, y ms por paso de verificación ponderados por
el número de matrices de cada forma en el modelo. Uso: python3 mmvtune_report.py [logs/mmvtune]"""
import glob, os, re, statistics, sys
from collections import defaultdict

d = sys.argv[1] if len(sys.argv) > 1 else "logs/mmvtune"
# veces que cada forma aparece por token en el modelo (40 capas): (op, tipo, m, k) -> cuenta
COUNT = {
    ("MUL_MAT", "q8_0", 12288, 2048): 30, ("MUL_MAT", "q8_0", 2048, 4096): 40, ("MUL_MAT", "q8_0", 8192, 2048): 10,
    ("MUL_MAT", "q8_0", 8192, 256): 80, ("MUL_MAT", "q8_0", 260, 8192): 80, ("MUL_MAT", "q8_0", 512, 2048): 100,
    ("MUL_MAT", "q8_0", 2048, 512): 40, ("MUL_MAT", "q6_K", 248320, 2048): 1, ("MUL_MAT", "q6_K", 65536, 2048): 0,
    ("MUL_MAT_ID", "q4_K", 512, 2048): 48, ("MUL_MAT_ID", "q5_K", 512, 2048): 34,
    ("MUL_MAT_ID", "q5_K", 2048, 512): 17, ("MUL_MAT_ID", "q6_K", 2048, 512): 24,
}

def load(path):
    out = {}
    for line in open(path):
        m = re.match(r"\s*(MUL_MAT(?:_ID)?)\((.*?)\):.*?([0-9.]+) us/run", line)
        if not m:
            continue
        p = m.group(2)
        g = lambda k: re.search(rf"\b{k}=([^,)]+)", p).group(1)
        out[(m.group(1), g("type_a"), int(g("m")), int(g("k")), int(g("n")))] = float(m.group(3))
    return out

runs = defaultdict(list)
for path in sorted(glob.glob(os.path.join(d, "*.txt"))):
    tag = os.path.basename(path)[:-4]
    name = re.sub(r"-r\d+(-\d+)?$", "", tag)
    data = load(path)
    if data:
        runs[name].append(data)
if "base" not in runs:
    sys.exit("sin control base")

def med(name, key):
    v = [r[key] for r in runs[name] if key in r]
    return statistics.median(v) if v else None

keys = sorted({k for rs in runs.values() for r in rs for k in r})
names = ["base"] + sorted(n for n in runs if n != "base")
print(f"{'caso':44s} " + " ".join(f"{n:>9s}" for n in names))
for k in keys:
    b = med("base", k)
    cells = []
    for n in names:
        v = med(n, k)
        cells.append(f"{'—':>9s}" if v is None else (f"{v:9.1f}" if n == "base" else f"{100*(v/b-1):+8.1f}%"))
    print(f"{k[0]:10s} {k[1]:5s} m={k[2]:<6d} k={k[3]:<5d} n={k[4]} " + " ".join(cells))

print("\nms por token de matmul ponderado por forma (n=1 decode/borrador; n=2,3 verificación):")
for n_ in (1, 2, 3):
    row = []
    for n in names:
        tot = 0.0
        ok = True
        for (op, t, m, kk), c in COUNT.items():
            v = med(n, (op, t, m, kk, n_))
            if v is None:
                ok = False
                break
            tot += c * v / 1000
        row.append(f"{tot:9.2f}" if ok else f"{'—':>9s}")
    print(f"n={n_:<41d} " + " ".join(row))
print("\nmuestras por variante: " + ", ".join(f"{n}={len(runs[n])}" for n in names))
