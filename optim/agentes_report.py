#!/usr/bin/env python3
"""Resumen de logs/agentes/*.json (agentes.py): tiempo de tarea por variante y paso, ganancia de la concurrencia frente
a los mismos agentes en secuencia, y ritmo agregado de prefill y decode (tokens / unión de los intervalos).

  agentes_report.py [DIR]
"""
import glob, json, os, statistics as st, sys
from collections import defaultdict


def union(iv):
    t, end = 0.0, None
    for a, b in sorted(iv):
        if end is None or a > end:
            t += b - a; end = b
        elif b > end:
            t += b - end; end = b
    return t


def main(d):
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        v, step = os.path.basename(f)[3:-5].split("-", 1)
        runs[(v, step)].append(json.load(open(f)))
    seq = {}
    for v in "MN":
        rs = runs.get((v, "seq4"), [])
        if rs:
            seq[v] = {int(i): st.mean(r["agents"][i]["end"] - r["agents"][i]["start"] for r in rs) for i in rs[0]["agents"]}
    print("| var | paso | total (s) | n | secuencia de los mismos agentes (s) | ganancia | pp agregado (tok/s) | dec agregado (tok/s) | prefill / decode (% del total) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for (v, step), rs in sorted(runs.items(), key=lambda x: (x[0][0], x[0][1] != "seq4", x[0][1])):
        tot = [r["total_s"] for r in rs]
        n = rs[0]["n"]
        sq = sum(seq[v][i] for i in range(n)) if v in seq else None
        pp_tok = st.mean(sum(x["prompt_n"] for x in r["recs"]) for r in rs)
        pp_t = st.mean(union([(x["send"], x["first"]) for x in r["recs"]]) for r in rs)
        dc_tok = st.mean(sum(x["predicted_n"] for x in r["recs"]) for r in rs)
        dc_t = st.mean(union([(x["first"], x["end"]) for x in r["recs"]]) for r in rs)
        T = st.mean(tot)
        gain = f"{(1 - T / sq) * 100:+.1f} %" if sq and step != "seq4" else "—"
        print(f"| {v} | {step} | {' / '.join(f'{t:.0f}' for t in tot)} | {n} | {sq:.0f} | {gain} | {pp_tok / pp_t:.0f} | "
              f"{dc_tok / dc_t:.1f} | {pp_t / T * 100:.0f} / {dc_t / T * 100:.0f} |" if sq else "")
    acc = defaultdict(list)
    for (v, step), rs in runs.items():
        if v == "M":
            for r in rs:
                for x in r["recs"]:
                    if x.get("draft_n"):
                        acc[step].append(x["draft_acc"] / x["draft_n"])
    print("\nAceptación media del borrador (M):", {k: round(st.mean(a), 3) for k, a in sorted(acc.items())})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "agentes"))
