#!/usr/bin/env python3
"""Fase 0 de PALANCA-npu-incremental.md, medida 2: techo simulado del prefill incremental en la NPU.

  fase0_sim.py calib                 # ajusta el modelo a las pasadas medidas (iGPU sola y NPU solo inicial)
  fase0_sim.py techo [k=v ...]       # techo de hoy (NPU solo inicial) y techo incremental, 2 y 4 agentes

Modelo de eventos de agentes.py (4 trazas fijas, 1 s de herramienta entre turnos):
- iGPU: un bucle. Si algún slot tiene prefill pendiente, la iteración es un lote de hasta 2048 tokens de prefill (por
  orden de slot) y cada slot en decode avanza 1 paso. Si no, un paso de decode de todos los slots en decode.
- NPU: cola de uno en uno. Trabajo = tokens / ritmo + cargar y volcar el estado; luego convertir (CPU, en paralelo) y
  restaurar (bloquea el bucle de la iGPU entre dos iteraciones); después la iGPU procesa 1 token de ese slot.
- Plan: j[i] = nº de turnos del agente i que hace la NPU (los primeros j; la cadena se rompe si un turno va a la iGPU).
  Hoy j ∈ {0, 1}. Incremental j ∈ {0..4}. El techo es el mínimo sobre todos los planes y el orden de slots medido.
Trabajo por petición (tokens, pasos de decode, ms por paso): media de las dos pasadas seq4 con MTP (logs/agentes).
"""
import glob, itertools, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = dict(
    r_init=487.0,        # iGPU, prefill inicial en solitario (tok/s), de seq4
    inc_a=2.05e-3, inc_b=6.0e-9,   # iGPU, incremento: s por token = a + b·ctx (se reajusta en load())
    kappa=0.05,          # sobrecoste del lote de prefill cuando hay otros slots activos
    alpha=0.35,          # paso de decode con k slots: τ·(1 + alpha·(k−1))
    gamma=1.6,           # paso de decode ×gamma mientras la NPU trabaja (medido: 31,5 → 18–22 trozos/s)
    phi=1.08,            # lote de prefill de la iGPU ×phi mientras la NPU trabaja
    npu_x=1.06,          # NPU: factor sobre NPU_SPT cuando la iGPU también hace prefill (310–320 tok/s a 14–22K el 25-dic)
    npu_start=1.0,       # s fijos por trabajo de la NPU (req.json, arranque)
    flm_io=10e-6,        # s por token de contexto por cada carga o volcado de FLM (volcado medido: 0,34 s a 34K)
    conv=45e-6,          # convertir: s por token de contexto
    rest=7e-6,           # restaurar: s por token de contexto (bloquea el bucle)
    tok1=0.4,            # 1.er token tras restaurar, s
    pen=1.2,             # pasos de decode ×pen en el turno restaurado (borrador MTP vacío)
    tool=1.0, batch=2048,
)


NPU_SPT = [(0, 2.93e-3), (10000, 2.93e-3), (27000, 3.07e-3), (40500, 4.77e-3), (50000, 5.6e-3)]


def npu_spt(pos):
    """NPU, s por token en la posición pos: medida del 25-dic 14:05 (20K 58,6 s; 34K 101,5 s; 47K 161,1 / 165,9 s)."""
    for (x0, y0), (x1, y1) in zip(NPU_SPT, NPU_SPT[1:]):
        if pos <= x1:
            return y0 + (y1 - y0) * (pos - x0) / (x1 - x0)
    return NPU_SPT[-1][1]


def load():
    """Trabajo por (agente, turno) de las pasadas seq4 con MTP, y ajuste del ritmo incremental de la iGPU."""
    acc = {}
    for f in sorted(glob.glob(os.path.join(HERE, "logs", "agentes", "*-M-seq4.json"))):
        for r in json.load(open(f))["recs"]:
            acc.setdefault((r["agent"], r["turn"] - 1), []).append(r)
    W = {}
    for k, rs in acc.items():
        n = len(rs)
        steps = sum(r["predicted_n"] - (r["draft_acc"] or 0) for r in rs) / n
        W[k] = dict(new=rs[0]["prompt_n"], ctx=rs[0]["cache_n"], gen=rs[0]["predicted_n"], steps=steps,
                    tau=sum(r["predicted_ms"] for r in rs) / n / 1e3 / steps, pms=sum(r["prompt_ms"] for r in rs) / n / 1e3)
    # s = a·n + b·n·(ctx + n/2) sobre los 12 incrementos
    import numpy as np
    inc = [w for (a, t), w in W.items() if t > 0]
    X = np.array([[w["new"], w["new"] * (w["ctx"] + w["new"] / 2)] for w in inc])
    y = np.array([w["pms"] for w in inc])
    (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    P["inc_a"], P["inc_b"] = float(a), float(b)
    ini = [w for (a_, t), w in W.items() if t == 0]
    P["r_init"] = sum(w["new"] for w in ini) / sum(w["pms"] for w in ini)
    return W


def sim(W, agents, plan, order, p=P, detail=False):
    """agents: lista de agentes; plan[i]: turnos en la NPU del agente agents[i]; order: prioridad de slot por agente."""
    INF = 1e18
    t = 0.0
    st = {}
    for x, a in enumerate(agents):
        st[a] = dict(turn=0, arrive=0.0, pp=0.0, ctxpos=0, dec=0.0, tau=0, phase="wait", j=plan[x], prio=order[x], end=0, first_end=None)
    npu_q, npu_busy_until, npu_job = [], 0.0, None
    restores = []   # (hora en que el fichero está listo, agente, L)
    dec_sum = 0.0
    npu_tokens = 0

    def w(a):
        return W[(a, st[a]["turn"])]

    def arrive(a):
        s = st[a]
        wk = w(a)
        if s["turn"] < s["j"]:
            n = wk["new"] if s["turn"] == 0 else wk["new"] + W[(a, s["turn"] - 1)]["gen"]
            npu_q.append((a, n, wk["ctx"] + wk["new"], s["turn"] > 0))
            s["phase"] = "npu"
        else:
            s["phase"] = "pp"; s["pp"] = float(wk["new"]); s["ctxpos"] = wk["ctx"]

    while True:
        # llegadas
        for a, s in st.items():
            if s["phase"] == "wait" and s["arrive"] <= t + 1e-9:
                arrive(a)
        # NPU: empezar el siguiente trabajo
        if npu_job is None and npu_q:
            a, n, L, inc = npu_q.pop(0)
            start = max(t, npu_busy_until)
            pos0 = L - n
            dur = p["npu_start"] + p["npu_x"] * n * npu_spt(pos0 + n / 2) + p["flm_io"] * (L + (pos0 if inc else 0))
            npu_job = (start + dur, a, L)
            npu_tokens += n
        if npu_job and npu_job[0] <= t + 1e-9:
            restores.append((npu_job[0] + p["conv"] * npu_job[2], npu_job[1], npu_job[2]))
            npu_busy_until = npu_job[0]
            npu_job = None
            continue
        # restauraciones listas: bloquean el bucle
        ready = [r for r in restores if r[0] <= t + 1e-9]
        if ready:
            r = ready[0]; restores.remove(r)
            t += p["rest"] * r[2]
            s = st[r[1]]
            # la petición del token llega por HTTP tras restaurar: si el bucle ya tiene trabajo, pierde una iteración
            busy = any(x["phase"] in ("pp", "dec") for x in st.values())
            s["phase"] = "late" if busy else "pp"; s["pp"] = 1.0; s["ctxpos"] = r[2]; s["restored"] = True
            continue
        npu_on = npu_job is not None and npu_job[0] > t
        pps = sorted((a for a, s in st.items() if s["phase"] == "pp"), key=lambda a: st[a]["prio"])
        decs = [a for a, s in st.items() if s["phase"] == "dec"]
        if not pps and not decs:
            nxt = min([s["arrive"] for s in st.values() if s["phase"] == "wait"] + [r[0] for r in restores]
                      + ([npu_job[0]] if npu_job else []) + [INF])
            if nxt >= INF:
                break
            t = max(t, nxt)
            continue
        if pps:
            room, dt, done = p["batch"], 0.0, []
            for a in pps:
                s = st[a]
                n = min(room, s["pp"])
                if n <= 0:
                    break
                if s.get("restored"):
                    dt += p["tok1"]
                elif s["turn"] == 0:
                    dt += n / p["r_init"]
                else:
                    dt += n * (p["inc_a"] + p["inc_b"] * (s["ctxpos"] + n / 2))
                s["pp"] -= n; s["ctxpos"] += n; room -= n
                if s["pp"] <= 0:
                    done.append(a)
            if len(pps) + len(decs) > 1:
                dt *= 1 + p["kappa"]
            if npu_on:
                dt *= p["phi"]
            t += dt
            for a in decs:
                st[a]["dec"] -= 1
            dec_sum += dt * len(decs)
            for a in done:
                s = st[a]
                wk = w(a)
                s["phase"] = "dec"
                s["dec"] = wk["steps"] * (p["pen"] if s.pop("restored", False) else 1.0)
                s["tau"] = wk["tau"]
                if s["turn"] == 0:
                    s["first_end"] = t
        else:
            dt = max(st[a]["tau"] for a in decs) * (1 + p["alpha"] * (len(decs) - 1)) * (p["gamma"] if npu_on else 1.0)
            # saltar varios pasos iguales hasta el siguiente evento
            nxt = min([s["arrive"] for s in st.values() if s["phase"] == "wait"] + [r[0] for r in restores]
                      + ([npu_job[0]] if npu_job else []) + [INF])
            k = max(1, min(int(min(st[a]["dec"] for a in decs)), int((nxt - t) / dt) if nxt < INF else 10**9))
            t += dt * k
            dec_sum += dt * k * len(decs)
            for a in decs:
                st[a]["dec"] -= k
        for s in st.values():
            if s["phase"] == "late":
                s["phase"] = "pp"
        for a in decs:
            s = st[a]
            if s["dec"] <= 0 and s["phase"] == "dec":
                s["end"] = t
                s["turn"] += 1
                if s["turn"] >= 4:
                    s["phase"] = "done"
                else:
                    s["phase"] = "wait"; s["arrive"] = t + p["tool"]
    total = max(s["end"] for s in st.values())
    if detail:
        return dict(total=total, first_end=max(s["first_end"] or 0 for s in st.values()), dec_sum=dec_sum, npu_tokens=npu_tokens,
                    ends={a: round(s["end"], 1) for a, s in st.items()})
    return total


# Pasadas medidas el 25-dic. order = prioridad de slot por agente (del log del proxy), plan = turnos en la NPU.
MEAS = [
    # (nombre, agentes, plan, orden de slot, total medido)
    ("B/I c4", [0, 1, 2, 3], [0, 0, 0, 0], [2, 1, 3, 0], (431.7 + 430.6 + 428.2 + 438.8 + 429.7 + 419.7) / 6),
    ("B/I c2", [0, 1], [0, 0], [1, 0], (188.6 + 192.9 + 188.3 + 198.3 + 191.6 + 182.6) / 6),
    ("H c4 (a1, a0 en NPU)", [0, 1, 2, 3], [1, 1, 0, 0], [2, 1, 3, 0], 382.6),
    ("H c4 (a3, a2 en NPU)", [0, 1, 2, 3], [0, 0, 1, 1], [2, 0, 3, 1], 388.9),
    ("H c4 tanda 1 (a1 en NPU)", [0, 1, 2, 3], [0, 1, 0, 0], [2, 1, 3, 0], 404.25),
]


def calib(W):
    best = None
    for kappa, alpha, gamma, phi, pen in itertools.product((0.0, 0.04, 0.08), (0.5, 0.7, 0.9, 1.1, 1.3), (1.4, 1.6, 1.8),
                                                           (1.0, 1.1, 1.2, 1.3, 1.4), (1.0, 1.2, 1.4, 1.6)):
        p = dict(P, kappa=kappa, alpha=alpha, gamma=gamma, phi=phi, pen=pen)
        err = sum(((sim(W, ag, pl, od, p) - m) / m) ** 2 for _, ag, pl, od, m in MEAS)
        if best is None or err < best[0]:
            best = (err, p)
    return best


def techo(W, p, agents):
    n = len(agents)
    orders = list(itertools.permutations(range(n)))
    out = {}
    for name, jmax in (("iGPU sola", 0), ("NPU solo inicial (hoy)", 1), ("NPU incremental", 4)):
        res = []
        for plan in itertools.product(range(jmax + 1), repeat=n):
            ts = [sim(W, agents, plan, od, p) for od in orders]
            res.append((sum(ts) / len(ts), min(ts), max(ts), plan))
        res.sort()
        out[name] = res
    return out


def main():
    W = load()
    kv = dict(a.split("=") for a in sys.argv[2:])
    err, p = calib(W)
    p.update({k: float(v) for k, v in kv.items()})
    if sys.argv[1] == "calib":
        print(f"iGPU: inicial {P['r_init']:.0f} tok/s; incremento {1 / (P['inc_a'] + P['inc_b'] * 20000):.0f} tok/s a 20K, "
              f"{1 / (P['inc_a'] + P['inc_b'] * 45000):.0f} a 45K")
        print("ajuste:", {k: p[k] for k in ("kappa", "alpha", "gamma", "phi", "pen")}, f"error rms {100 * (err / len(MEAS)) ** .5:.1f} %")
        for name, ag, pl, od, m in MEAS:
            d = sim(W, ag, pl, od, p, detail=True)
            print(f"  {name:28s} medido {m:6.1f} s, modelo {d['total']:6.1f} s ({100 * (d['total'] / m - 1):+.1f} %), "
                  f"fin de los prefills iniciales {d['first_end']:.0f} s, suma de decode {d['dec_sum']:.0f} s")
        return
    print("parámetros:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in p.items()})
    for agents in ([0, 1], [0, 1, 2, 3]):
        out = techo(W, p, agents)
        base = out["iGPU sola"][0][0]
        print(f"== {len(agents)} agentes (media de los órdenes de slot; iGPU sola {base:.1f} s)")
        for name, res in out.items():
            m, lo, hi, plan = res[0]
            print(f"  {name:24s} mejor plan {plan}: {m:6.1f} s ({100 * (m / base - 1):+.1f} %), rango por orden {lo:.0f}–{hi:.0f} s")
        full = [r for r in out["NPU incremental"] if r[3] == tuple([4] * len(agents))]
        print(f"  todo en la NPU {full[0][3]}: {full[0][0]:.1f} s ({100 * (full[0][0] / base - 1):+.1f} %)")
        hoy = out["NPU solo inicial (hoy)"][0][0]
        inc = out["NPU incremental"][0][0]
        print(f"  ganancia del incremental sobre hoy: {100 * (inc / hoy - 1):+.1f} % ({hoy - inc:.1f} s)")


if __name__ == "__main__":
    main()
