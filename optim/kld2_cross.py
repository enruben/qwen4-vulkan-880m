import json, sys, random, statistics as st
sys.path.insert(0, '.'); sys.argv = ['x']
import kld2
V = {}
for f in sys.argv[1:] or ['handoff/kld2/walk-main.json', 'handoff/kld2/walk-noint8.json', 'handoff/kld2/walk-mix.json']:
    try:
        for d, x in json.load(open(f))['docs'].items():
            for v, dist in x['var'].items(): V.setdefault(v, {})[d] = dist
    except FileNotFoundError: pass
docs = ['q2k', 'q4k', 'q8k', 'q16k']
names = [v for v in V if all(d in V[v] for d in docs)]
print('KLD media(fila || columna), docs', docs, '(1028 posiciones)')
print('| ref \\ var | ' + ' | '.join(names) + ' |'); print('|---|' + '---:|' * len(names))
for r in names:
    row = []
    for v in names:
        if r == v: row.append('—'); continue
        ks = [kld2.kl(p, q) for d in docs for p, q in zip(V[r][d], V[v][d])]
        row.append(f'{st.mean(ks):.4f}')
    print(f'| {r} | ' + ' | '.join(row) + ' |')
