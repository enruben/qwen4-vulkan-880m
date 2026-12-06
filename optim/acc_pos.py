#!/usr/bin/env python3
"""Aceptación del borrador MTP por posición (no mide velocidad; la aceptación es determinista con semilla fija).

  python3 acc_pos.py configs/NAME.json [--tag T] [--env K=V ...] [--n-max N] [--tokens 512] [--greedy] [--set short|full]

Arranca el servidor con la config (más --env y --spec-draft-n-max N), manda cada prompt y lee del log del servidor
las líneas «draft acceptance» y «acc per pos ... steps = S» de cada petición. Suma cuentas, no medias.
Escribe una línea en logs/acc_pos.jsonl. Necesita el motor con la traza por posición en INFO (rama qwen4-opt).
"""
import argparse, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_llama import PROMPTS, Srv, launch, stop, log, HERE

EXTRA = [
    "Escribe en castellano una explicación clara de cómo funciona una hipoteca a tipo variable, con un ejemplo numérico.",
    "Implement a thread-safe bounded queue in C++17 with condition variables, and explain the memory-ordering choices.",
    "Solve: a train leaves at 9:40 at 72 km/h, another at 10:05 at 90 km/h on the same track. When does the second catch up? Show the reasoning.",
    "Refactor this into idiomatic Rust and explain each change: fn f(v: Vec<i32>) -> i32 { let mut s = 0; for i in 0..v.len() { if v[i] % 2 == 0 { s = s + v[i]; } } return s; }",
    "Redacta un correo formal en castellano para pedir a un proveedor que adelante una entrega dos semanas, justificando el motivo.",
    "Write a SQL query that returns, for each customer, their three most recent orders with totals, using window functions. Explain it.",
]
RE_ACC = re.compile(r"draft acceptance = [0-9.]+ \(\s*(\d+) accepted /\s*(\d+) generated\)")
RE_POS = re.compile(r"acc per pos = \(([^)]*)\) steps = (\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--tag", default="")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--n-max", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--set", choices=["short", "full"], default="full")
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    cfg = dict(cfg, env=dict(cfg.get("env", {}), **dict(kv.split("=", 1) for kv in a.env)))
    args = list(cfg.get("args", []))
    if "--spec-draft-n-max" in args:
        args[args.index("--spec-draft-n-max") + 1] = str(a.n_max)
    else:
        args += ["--spec-draft-n-max", str(a.n_max)]
    name = f"acc-{cfg['name']}-n{a.n_max}{'-g' if a.greedy else ''}{('-' + a.tag) if a.tag else ''}"
    cfg = dict(cfg, args=args, name=name)
    prompts = PROMPTS + (EXTRA if a.set == "full" else [])

    p = launch(cfg)
    srv = Srv(cfg.get("port", 8090))
    logpath = os.path.join(HERE, "logs", name + ".server.log")
    try:
        for _ in range(600):
            if srv.healthy():
                break
            if p.poll() is not None:
                sys.exit(f"el servidor murió; ver {logpath}")
            time.sleep(1)
        acc = gen = steps = 0
        pos = [0.0] * a.n_max
        per = []
        for i, q in enumerate(prompts):
            off = os.path.getsize(logpath)
            kw = {"temperature": 0.0} if a.greedy else {}
            r = srv.chat([{"role": "user", "content": q}], a.tokens, seed=1234 + i, **kw)
            time.sleep(0.5)
            txt = open(logpath, errors="replace").read()[off:]
            ma, mp = RE_ACC.findall(txt), RE_POS.findall(txt)
            if not ma or not mp:
                log(f"prompt {i}: sin líneas de aceptación"); continue
            ac, gn = map(int, ma[-1]); rates, st = mp[-1]; st = int(st)
            rates = [float(x) for x in rates.split(",") if x.strip()]
            acc += ac; gen += gn; steps += st
            for k, x in enumerate(rates[:a.n_max]):
                pos[k] += x * st
            per.append({"i": i, "acc": ac, "gen": gn, "steps": st, "pos": rates, "n": r["t"].get("predicted_n")})
        res = {"name": name, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "env": cfg["env"], "args": args,
               "greedy": a.greedy, "tokens": a.tokens, "n_prompts": len(prompts),
               "accepted": acc, "drafted": gen, "steps": steps,
               "acc_rate": round(acc / gen, 4) if gen else None,
               "tok_per_step": round(1 + acc / steps, 4) if steps else None,
               "pos": [round(x / steps, 4) for x in pos] if steps else None, "per_prompt": per}
        with open(os.path.join(HERE, "logs", "acc_pos.jsonl"), "a") as f:
            f.write(json.dumps(res) + "\n")
        log(f"{name}: acc {res['acc_rate']} tok/paso {res['tok_per_step']} por pos {res['pos']} ({steps} pasos)")
    finally:
        stop(p)


if __name__ == "__main__":
    main()
