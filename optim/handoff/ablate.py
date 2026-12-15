import sys, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
import llstate as L, flmsnap as F
st = L.parse('handoff/native.bin'); s = F.load('handoff/p.snap')
buf = bytearray(st['bytes'][:st['payload_end']]); T = {t['name']: t for t in st['tensors']}
P = s['length']
def put(name, arr):
    t = T[name]; dt = {'f16': np.float16, 'f32': np.float32}[t['type']]
    a = np.ascontiguousarray(arr, dtype=dt).ravel(); buf[t['off']:t['off'] + a.nbytes] = a.tobytes()
for a in range(10):
    put(f'attn.k{a}', s['kc'][a]); put(f'attn.v{a}', s['vc'][a])
open('handoff/mix-kv.bin', 'wb').write(buf)
print('mix-kv: nativo + K/V de FLM')
