# PLAN — Qwen4-35B-A3B en Radeon 880M (desde 2026-12-05)

Mismo portátil y mismas reglas que `../optim` (Inkling 2 Mini). Arnés copiado de allí (`bench_llama.py`, `perf_bs.py`).

## Objetivos y restricciones
- Métricas: decode c1 corto, prefill y decode a 16K y 48K, TTFT, arranque, memoria.
- Contexto estable: 64K (igual que Inkling, para comparar).
- Calidad: solo sin pérdida, salvo trade etiquetado.
- Entorno de medida: `throughput-performance` + EC 3 (root con `env-medida.sh`), RAM a 55 °C al empezar, Brave cerrado.

## Pines
- Pesos: `unsloth/Qwen4-35B-A3B-GGUF` rev `85a51187d937d87d799be9a10fa30732ee31432c`, UD-Q4_K_XL (2 shards; el 2.º es la tabla engram IQ4_NL).
- Motor: llama.cpp `a274a39` (upstream HEAD 2026-12-04, trae `model: qwen4 (#33626)`), `../llama.cpp-head/build`, Vulkan Release, sin parches.

## Registro

### 05-dic 11:15 — descarga
- `hf download` con Xet se paró a los 0,9 GB (0 B/s, sin escrituras). Relanzado con `HF_HUB_DISABLE_XET=1`: 50 MB/s.

### 05-dic 11:30 — techo y prueba de humo
- Techo (THEORY.md): 3,09 GB/token de pesos → decode c1 ≈25 tok/s, casi plano con el contexto. Inkling: 19,4.
- Humo en `balanced` (no vale como medida): arranca en ~16 s con caché caliente; `reasoning_effort` none/low funcionan;
  decode corto 20,9 tok/s (256 tok); pp 3,4K 400 tok/s; agujas 3/3.
- Memoria: 36 GiB. GTT 24,4 GiB (modelo + KV + compute) + 11,4 GiB anónimos: `-ot per_layer_token_embd=CPU`
  COPIA la tabla engram a RAM, no la deja en mmap. Con lo demás abierto, MemAvailable baja a 5 GiB.
  Palanca anotada: tabla en mmap (página de disco, desalojable). Añadido `mem-guard.sh` (para el servidor con < 1,5 GiB).

### 05-dic 11:44–12:04 — BASE (queue-base.sh, logs/queue-base.out)
Entorno: throughput-performance + EC 3, RAM 55 °C al empezar (la 1.ª run empezó a 45 °C), Brave cerrado. ABA con Inkling.

| | dec corto | pp16K | dec16K | pp48K | dec48K | TTFT | arranque | memoria |
|---|---|---|---|---|---|---|---|---|
| q4-base run 1 | 20,91 | 415,2 | 20,08 | 345,6 | 18,86 | 436 ms | 11,5 s | 37,9 GiB |
| ink-best (control) | 17,97 | 327,9 | 15,22 | 284,8 | 12,58 | 680 ms | 8,0 s | 25,4 GiB |
| q4-base run 2 | 21,23 | 415,7 | 20,16 | 344,7 | 18,93 | 407 ms | 12,6 s | 37,9 GiB |

- Agujas 3/3 en todo. Sin flags. Reuso de prefijo correcto (19 tokens reprocesados en el 2.º turno).
- Ojo al comparar prefill: el mismo documento son 13.892 tokens en Qwen4 y 16.468 en Inkling (tokenizador más compacto).
  Por texto, el prefill de Qwen4 rinde ~1,5× el de Inkling.
- Decode a 48K: 89 % del corto (Inkling 70 %). La atención dispersa (top-k 2048) aplana el coste del contexto.
- % del techo (25,2 / 24,8 / 24,3): corto 84 %, 16K 81 %, 48K 78 %.

### Perfil de decode (q4-perf, GGML_VK_PERF_LOGGER, logs/q4-perf-summary.txt)
- 52 ms/token de GPU con el logger (47 ms reales a 21,2 tok/s). Matmuls ≈ 37,7 ms ≈ 3,0 GB → 80 GB/s: en el techo.
- Top: `attn_qkv_gate` DeltaNet Q8_0 9,45 ms (18 %, 85 GB/s); LM head Q6_K 5,0 ms (83 GB/s); `ssm_out` 4,2 ms;
  expertos 8,6 ms (75–76 GB/s); hyper-connections Q8_0 (m=260 k=8192 a 68 GB/s, m=8192 k=256 a 78 GB/s).
- Fuera de matmuls ≈ 9 ms/token reales (CPY 64/token, GATED_DELTA_NET 1,8 ms ≈ 69 GB/s de estado, SCALE 238/token,
  HC_PRE/POST, norms): el hueco al techo está aquí y en no tener especulativa.

### Palancas ordenadas (siguiente)
1. **MTP** (`--spec-type draft-mtp`, la capa nextn ya está en el GGUF y hoy se ignora). Verificar 2 tokens cuesta
   ≈ 2,4 GB densos + 2 × 0,67 de expertos ≈ 3,9 GB, más el borrador (LM head 0,42 GB). Con aceptación 0,7: techo ~30 tok/s.
2. Ops pequeñas (≈9 ms/token): contar dispatches, mirar CPY y SCALE. Aquí sí puede haber fusión útil.
3. Tabla engram en mmap: −11,4 GiB, no velocidad.
4. Densos Q8_0 → menos bits: con pérdida, etiquetado, solo con KLD medido.

### 05-dic 12:19–13:04 — MTP, barrido de --spec-draft-n-max (queue-mtp.sh, logs/queue-mtp.out)
Orden: base, mtp2, mtp1, base, mtp3, mtp2, base. Muestreo del servidor (temp 1,0, top-k 20), semilla fija.

| | dec corto | acept. | pp16K | dec16K (acept.) | pp48K | dec48K (acept.) | memoria |
|---|---|---|---|---|---|---|---|
| base (×3) | 21,23 / 21,25 / 21,26 | — | 414,7 / 414,7 / 412,0 | 20,0–20,1 | 344,7–345,5 | 18,9–19,0 | 37,9 |
| **mtp1** | **26,47** | 0,72 | 369,7 | 27,28 (1,00) | 307,7 | 26,05 (1,00) | 39,2 |
| mtp2 (×2) | 24,13 / 24,18 | 0,51 | 369,1 / 367,8 | 30,4–30,7 (0,84) | 309 | 27,6–27,7 (0,78) | 39,3 |
| mtp3 | 20,66 | 0,34 | 369,5 | 27,36 (0,62) | 309,0 | 22,70 (0,54) | 39,3 |

- **mtp1 ACEPTADO con trade etiquetado.** Decode corto +25 %, 16K +36 %, 48K +38 % frente a los 3 controles.
  Prefill −11 % (16K 415 → 370, 48K 345 → 308) y +1,3 GiB. Agujas 3/3 en todo.
- El mejor n-max depende del texto: prosa/código (dec corto) gana n-max 1; respuestas muy predecibles (listar los códigos,
  dec16K/48K) gana n-max 2. n-max 3 pierde frente a la base en prosa. Unsloth (greedy, sin thinking) recomienda 2.
- Balance en un turno de agente de 16K + 500 tokens: base 33,5 + 24,9 = 58 s; mtp1 37,6 + 18,3 = 56 s. Con caché de
  prefijo (turnos siguientes) domina el decode y gana mtp1.
- Sin verificar: equivalencia greedy (la especulativa con muestreo conserva la distribución, pero no lo he comprobado).
- Siguiente palanca: el −11 % de prefill. Sospecha: el contexto MTP pasa todo el prompt por la capa nextn (y quizá por
  su LM head de 248K). Si solo necesita el estado oculto, sobra cómputo. Mirar `common/speculative.cpp` (carryover
  h_p, l. 1947) y `src/models/qwen4exp.cpp` (graph_mtp, l. 590).

### 05-dic 13:46–14:00 — prefill con MTP: perfil por op (prof_prefill.py, 8K, logs/ppprof-*.txt)
- Base 434 tok/s (15,9 s GPU); mtp1 384 tok/s (17,9 s GPU, 30 grafos). Diferencia 2,05 s.
- **Causa principal: `eh_proj` de la capa MTP, 1.019 ms.** Su entrada es 3D `[2*n_embd, hc, n_tokens]`, con ne1 = hc = 4.
  Vulkan la ejecuta como `MUL_MAT_VEC` en lote: relee los 5,8 MB de pesos por cada token (64 ms por ubatch).
- Arreglo: aplanar a 2D `[2*n_embd, hc*n_tokens]` antes del matmul. Misma cuenta. `eh_proj` baja a 119 ms.
  Prefill 8K mtp1: 384 → 405 tok/s. El hueco con la base baja de 11,5 % a 6,7 %.
- Upstream ya lo tiene: PR #33702 (a105b19), idéntico. También #33778 (0a06981): la norma `hnorm` de la MTP iba por
  flujo hc y debe ir sobre todo el ancho hc*n_embd. Corrige el borrador; el autor mide mejor aceptación encadenada.
- Resto del hueco (~1.050 ms en 8K), estructural: grafo MTP ≈ 45 ms por ubatch de 512 (una capa de atención + MoE),
  última capa del objetivo sin recorte ≈ 40 ms por ubatch, CONT +288 ms. Palanca pequeña anotada: en el catch-up la
  FFN de la capa MTP solo hace falta para la última fila (≈1 %, cambio delicado).

### 05-dic 13:48–14:13 — A/B parche eh_proj 2D (queue-ehfix.sh, logs/queue-ehfix.out)
| | dec corto | pp16K | dec16K | pp48K | dec48K | memoria |
|---|---|---|---|---|---|---|
| q4-base | 21,21 / 21,27 | 410,7 / 411,3 | 20,15 / 20,16 | 344,1 / 344,1 | 18,83 / 18,96 | 37,9 |
| **q4-mtp1-eh** | **26,60 / 26,62** (acept. 0,725) | **388,1 / 385,6** | 27,45 / 27,63 | **320,7 / 321,1** | 26,29 / 26,02 | 39,2 |
| q4-mtp1 (sin parche, 12:19–13:04) | 26,47 | 369,7 | 27,28 | 307,7 | 26,05 | 39,2 |

- **ACEPTADO.** Pérdida de prefill frente a la base: 16K 10,9 % → 5,8 %; 48K 10,8 % → 6,7 %. Decode y aceptación iguales.
  Agujas 3/3. Ahora es `best-config.json`.
- Siguiente: subir el motor a `origin/master` (4066b9d). Trae #33702, #33778 (norma MTP) y c3e91d6 (FA de Vulkan para
  RDNA3 con ubatch grande). Worktree aparte `../llama.cpp-head2`, para comparar motores con la misma cola.

### 05-dic 14:15–15:16 — motor origin/master 4066b9d frente a a274a39 + parche (queue-engine.sh, logs/queue-engine.out)
Orden: q4-base, m-base, q4-mtp1-eh, m-mtp1, m-mtp2, m-mtp3, m-mtp2, m-mtp1, q4-mtp1-eh.

| | dec corto (acept.) | pp16K | dec16K (acept.) | pp48K | dec48K (acept.) |
|---|---|---|---|---|---|
| q4-base / m-base | 21,21 / 21,27 | 413,6 / 413,2 | 20,0 / 20,2 | 345,3 / 345,1 | 18,8 / 19,0 |
| q4-mtp1-eh (×2) | 26,55 / 26,58 (0,725) | 385,6 / 386,1 | 27,6 / 27,7 | 321,5 / 322,5 | 26,2 / 26,2 |
| m-mtp1 (×2) | 25,34 / 25,26 (0,683) | 385,5 / 385,2 | 27,6 / 27,6 | 320,3 / 321,4 | 26,0 / 26,2 |
| m-mtp2 (×2) | 24,38 / 24,63 (0,507) | 385,9 / 387,5 | 29,5 / 32,7 (0,85 / 0,97) | 322,0 / 321,7 | 29,7 / 31,5 |
| m-mtp3 | 21,12 (0,368) | 386,4 | 29,4 (0,69) | 322,6 | 29,1 (0,75) |

- **RECHAZADO el cambio de motor.** Sin MTP, los dos motores dan lo mismo: c3e91d6 (FA Vulkan RDNA3) no mueve el prefill aquí.
- Con mtp1, #33778 (norma `hnorm` global, como vLLM/SGLang) BAJA la aceptación en prosa: 0,725 → 0,683 (dec corto −4,7 %).
  Con mtp3 sube un poco (0,34 → 0,37); con mtp2, igual. La aceptación del dec corto es determinista (semilla fija) y se
  repite exacta en las dos runs. Muestra pequeña (6 prompts × 256 tokens): el signo es fiable, la magnitud general no.
- La especulativa verifica cada token con el objetivo: la variante de `hnorm` no cambia la salida, solo la velocidad.
  Me quedo con a274a39 + parche eh_proj (= #33702). Al subir el pin en el futuro, revisar este punto.
- mtp2 sigue ganando en texto muy predecible (dec16K/48K 29,5–32,7 frente a 27,6) y perdiendo en prosa (24,5 frente a 26,6).

### 05-dic 16:59–17:04 — perfil por grafo del decode con MTP (prof_decode.py, logs/decprof-*.txt)
Paso de mtp1 (300 tokens, 181 pasos, 1,66 tokens/paso), GPU con logger:
| parte | ms/paso | nota |
|---|---|---|
| verificar n=2 | 58,4 | base n=1: 48,0. Expertos ×2 (16 distintos): 17,0 frente a 8,85 ms, ancho de banda correcto |
| borrador MTP n=1 | 6,2 | **LM head 248K: 5,0 ms** |
| catch-up MTP n=2 | 1,5 | sin LM head |
| fuera de GPU | ~5 | |
- Palanca: recorte del vocabulario del borrador (d2t). Upstream lo trae solo para qwen35 (04b24aa) y lee los tensores del GGUF.
  Aquí: parche en qwen4exp.cpp (d2t y `blk.40.nextn.shared_head_head` opcionales, scatter a vocab completo con -inf)
  y GGUF extra cargado con `--shard` (make_d2t.py: filas Q6_K de output.weight copiadas tal cual). Los shards no se tocan.
- Selección: tokens frecuentes de un corpus local (código llama.cpp, docs en inglés, .md en castellano) + especiales (id ≥ 247900)
  + ids bajos. Cobertura fuera de muestra: 32K → código 96,3 %, inglés 96,6 %, castellano 90,6 %; 64K → 99,3 / 99,1 / 95,8 %.
- Humo d2t 32K: borrador 6,17 → 1,97 ms/paso; aceptación 118/181 (sin recorte 117/181).
- Parches del motor juntos: `patches-qwen4-mtp.diff` (eh_proj 2D + d2t).

### 05-dic 17:04–18:09 — A/B d2t (queue-d2t.sh, queue-es.sh)
| | dec corto (acept.) | dec16K | dec48K | pp16K / pp48K | castellano sin thinking (acept.) |
|---|---|---|---|---|---|
| q4-mtp1-eh (×3; es ×2) | 26,54 / 26,55 / 26,56 (0,725) | 27,7 / 27,1 / 27,3 | 26,0 / 25,6 / 26,4 | 384–387 / 321–322 | 26,08 (0,730) |
| q4-mtp1-d2t32 (×2) | 26,28 / 26,64 (0,635) | 29,1 / 27,4 | 27,8 / 27,8 | 383–385 / 320 | 27,23 (0,691) |
| **q4-mtp1-d2t64 (×2)** | **27,18 / 27,12** (0,696) | **29,1 / 29,0** | **27,6 / 27,7** | 384–386 / 320–321 | **27,18** (0,704) |

- **d2t 64K ACEPTADO.** Prosa con thinking +2,3 %, contexto largo +5–7 %, castellano +4,2 %. Prefill igual. +0,08 GiB.
  Agujas 3/3. Salida sin cambios (el objetivo verifica cada token). Ahora es `best-config.json`.
- 32K: en la prosa del bench la aceptación cae de 0,725 a 0,635 y se come la ganancia. En castellano empata con 64K.
- La aceptación cae más que la cobertura del corpus: los tokens que faltan son justo los difíciles de acertar.
- Error de medida evitado: la 1.ª prueba en castellano (sin enfriar, runs seguidas) dio 15–17 tok/s para d2t y bajó
  también el prefill. Repetida con RAM a 55 °C y ABAB: d2t gana. La RAM caliente recorta el ancho de banda (gotcha conocido).
- Techo con mtp1 y d2t 64K (A ≈ 0,70): verificar 3,7 GB + borrador ≈ 0,16 GB → ≈ 47 ms/paso → ≈ 36 tok/s. Medido 27,2 (75 %).
  Lo que falta: ~9 ms/paso de ops pequeñas en la verificación (igual que sin MTP) y ~5 ms/paso fuera de la GPU.

### 05-dic 18:30–23:08 — ops pequeñas: dos fusiones (queue-fuse-ab.sh, logs/queue-fuse-ab.out)
Perfil del decode sin MTP: 48,0 ms/token de GPU, 8,3 ms fuera de matmuls, 1.571 despachos no-matmul por token (~2,5 µs cada uno).
1. **GDN + CPY del estado.** Vulkan copiaba el estado de DeltaNet (2 MB/capa) a la caché tras el kernel: 30 CPY × 55 µs = 1,65 ms/token.
   CUDA y Metal ya lo fusionan; Vulkan no (PR #27973 en borrador; base de la rama de ravel7524). Portado a nuestro shader
   (replay/keep incluidos, solo K = 1 y kernel escalar): variante `GDN_CACHE` con binding 11, detección como en CUDA,
   protección en `graph_optimize` y permiso de solape exacto (el estado de entrada son las mismas filas de caché).
2. **HC_POST_GATE.** La fusión existía, pero no se activaba con el GGUF de Unsloth: `hc_*_down_inject` une down e inject,
   y el 1/hc se aplicaba al tensor combinado. Ahora `inject` se escala en `hc_combine`, junto a su sigmoid: −160 despachos/token.

| | dec corto | pp16K | dec16K | pp48K | dec48K |
|---|---|---|---|---|---|
| ref mtp1-d2t64 (×2) | 27,12 / 27,14 | 388,4 / 386,6 | 29,05 / 28,97 | 321,6 / 321,8 | 27,91 / 27,66 |
| **fusiones mtp1-d2t64 (×2)** | **27,89 / 27,88** | 386,9 / 388,0 | **29,93 / 29,83** | 322,6 / 322,5 | 28,11 / 28,08 |
| ref base sin MTP | 21,27 | 415,8 | 20,20 | 344,3 | 18,90 |
| fusiones base sin MTP | 22,15 | 413,3 | 20,68 | 345,7 | 19,25 |

- **ACEPTADO.** MTP: +2,8 % corto, +3 % 16K, +0,9 % 48K. Sin MTP: +4,1 % corto. Prefill igual. Memoria igual. Agujas 3/3.
- **Equivalencia greedy idéntica** a la referencia (a274a39 + eh_proj + d2t, `../llama.cpp-ref`), 4 prompts × 256 tokens,
  con y sin MTP. También idéntica a la build que solo tenía HC_POST_GATE: la fusión GDN es bit a bit.
- Sin MTP: 22,15 tok/s = 88 % del techo (25,2). Antes 84 %.
- Quedan ~6 ms/token en ops pequeñas, repartidas: SCALE 153, ADD 100, SILU 82, GLU 80, RMS_NORM_MUL 84, CONCAT 41 (6,8 µs),
  SIGMOID 71. Cada fusión más da ~0,5 %.
- Parche del motor: `patches-qwen4-fuse.diff` (incluye eh_proj y d2t). Referencia sin fusiones: worktree `../llama.cpp-ref`.

### 05-dic 23:20 — mudanza a proyecto propio (`~/Documentos/qwen4`)
- Problema: hasta ahora parcheaba y recompilaba `inkling/llama.cpp-head`, que es la base limpia de Inkling (`hd-bs`, `hd-q8`).
  Las colas también escribían en `inkling/optim/logs/telemetry.csv`.
- Ahora: `optim-qwen4` → `qwen4/optim`. Motor propio en el worktree `qwen4/llama.cpp` (rama `qwen4-opt`, a274a39 +
  `patches-qwen4-fuse.diff`). `llama.cpp-ref` y `llama.cpp-head2` (→ `llama.cpp-master`) movidos aquí. Rutas de configs y
  scripts reescritas. Telemetría propia en `optim/logs/telemetry.csv` (`telemetry.sh` copiado).
- `inkling/llama.cpp-head` vuelve a a274a39 limpio y se recompila.
- La telemetría de Qwen4 del 05-dic (11:44–23:08) quedó mezclada con la de Inkling, en `inkling/optim/logs/telemetry.csv`
  (sin fecha, solo hora). Las medias que importan ya están en `ledger.jsonl`.
- Las rutas antiguas (`optim-qwen4`, `llama.cpp-head`) en las entradas anteriores de este registro y en `ledger.jsonl` son historia.

### 05-dic 23:55 — traspaso
- Motor: rama `qwen4-opt` (4 commits sobre a274a39: eh_proj 2D, d2t, fusión GDN+CPY, escala de hc_inject). HEAD = `patches-qwen4-fuse.diff`.
- Mejor: `configs/q4-mtp1-fuse.json` (27,9 tok/s prosa, 29,9 a 16K, 28,1 a 48K; prefill 387/322).
- Entorno: sigue en modo medida (throughput-performance + EC 3). Restaurar con root:
  `~/.claude/skills/root-con-pkexec/root-run optim/env-restaura.sh`; volver a medida con `optim/env-medida.sh`.
- Siguiente: más fusiones de ops pequeñas en el decode (~6 ms/token, ~1.400 despachos). Candidatas por coste/token:
  SCALE 153 (80 son el 1/hc de `lo` antes de SILU), ADD 100, SILU 82, GLU 80, RMS_NORM_MUL 84, CONCAT 41 (6,8 µs cada una),
  SIGMOID 71. Perfil base: `python3 prof_decode.py configs/q4-base-fuse.json 300`. Validar cada fusión con
  `equiv_q4.py` frente a `llama.cpp-ref` (greedy idéntico) y A/B ref/nuevo como en `queue-fuse-ab.sh`.

### 06-dic 00:03–00:57 — lote fuse3: cuatro fusiones más (queue-fuse3.sh, logs/queue-fuse3.out)
Perfil fresco (prof_ops.py, nuevo: ops no-matmul por grafo de decode): 1.381 despachos, 6,31 ms. Grafo con nombres: GGML_SCHED_DEBUG=2 + -v.
1. **Experto compartido antes que los enrutados** (qwen4exp.cpp): su ADD final queda pegado a los 7 ADD de los expertos → MULTI_ADD de 8 (−40).
2. **SIGMOID(z)·MUL de la salida GDN**: graph_optimize adelantaba el SIGMOID (su entrada está lista pronto) y no fusionaba.
   Ahora un UNARY fusionable cuyo siguiente nodo real es el MUL que lo lee no se adelanta (−30).
3. **RMS_NORM + SCALE** (normas l2 de q/k en GDN): rms_norm.comp aplica param2 como factor (0 = sin escala) (−60).
4. **SCALE + SILU** (el 1/hc de `lo`): variante silu_scale_f32 de unary.comp con la misma expresión que scale.comp (−80).
- Resultado del perfil: 1.160 despachos, 5,77 ms no-matmul (−0,54 ms/token). Greedy IDÉNTICO a la referencia, con y sin MTP.
- Probado y quitado: CONCAT del estado conv por el shader por elemento en vez del de teselas 32×32 → 6,8 µs igual.

| | dec corto | pp16K | dec16K | pp48K | dec48K |
|---|---|---|---|---|---|
| ref fuse2 mtp1 (×2) | 27,90 / 27,90 | 387,4 / 386,9 | 29,87 / 29,85 | 322,6 / 322,2 | 28,37 / 27,77 |
| **fuse3 mtp1 (×2)** | **28,01 / 28,09** | 393,7 / 391,9 | 29,63 / 30,18 | 325,7 / 326,6 | 28,43 / 28,57 |
| ref fuse2 base (×2) | 22,15 / 22,13 | 413,7 / 415,8 | 20,77 / 20,75 | 344,3 / 345,3 | 19,12 / 19,43 |
| **fuse3 base (×2)** | **22,36 / 22,34** | 420,3 / 417,6 | 20,89 / 20,83 | 349,0 / 348,3 | 19,63 / 19,62 |

- **ACEPTADO.** MTP +0,5 % corto, base +1,0 %; prefill +1–1,5 %. Memoria igual. Agujas 3/3. dec16K con MTP dentro del ruido.
- Ganancia menor que la del perfil (0,54 ms ≈ 1,2 %): el logger serializa; en ejecución real parte de esos despachos ya se solapaban.
- Motor: rama qwen4-opt 7365f84, `patches-qwen4-fuse3.diff`. Referencia del A/B: worktree `../llama.cpp-fuse2` (659279e).
- Lección de Inkling sin probar aquí: `--backend-sampling` (+1 %) y su suma en dos niveles (g31, +1,6 %).

### 06-dic 01:02–01:27 — lote fuse5 (HC_POST_GATE + RMS_NORM + MUL) y --backend-sampling (queue-fuse5.sh, logs/queue-fuse5.out)
- **Fusión HC_POST_GATE_RMS_NORM_MUL**: rms_norm.comp con RMS_NORM_HC_POST_FUSION. Cada workgroup (una fila de stream hc) calcula
  x·post + residual con la misma expresión que dsv4_hc_post.comp, la guarda y la normaliza con la gamma con la reducción de rms_norm.comp.
  78 fusiones/token: 1.160 → 1.082 despachos. Pero no-matmul 5,77 → 5,74 ms: el kernel tarda 6,5 µs (4 workgroups) frente a 2,8 + 5,5.
  Greedy IDÉNTICO a la referencia, con y sin MTP.
- **--backend-sampling** (config): sample_check.py (copiado de Inkling) igual con y sin -bs (p elegido 0,991).

| (A/B corto, sin --long) | dec corto | pp16K | dec16K |
|---|---|---|---|
| ref fuse3 mtp1 | 28,04 / 28,05 | 391,9 / 392,8 | 29,53 / 29,02 |
| **fuse5 mtp1** | **28,06 / 28,11** | **396,5 / 396,9** | **29,95 / 30,26** |
| fuse3 + -bs | 27,95 / 28,05 | 392,1 / 392,0 | 29,71 / 29,92 |

- **fuse5 ACEPTADO** (gana a ambos vecinos en todo; dec corto +0,2 %, pp +1,2 %). Calificación 48K pendiente. `patches-qwen4-fuse5.diff`.
- **-bs RECHAZADO**: sin efecto. El "~5 ms/paso fuera de GPU" del perfil MTP era sobrecoste del perf logger (timestamp + barrera por
  nodo). Sin logger, 28 tok/s = 60,5 ms/paso ≈ GPU (verificar ~57 + borrador 2,6 + catch-up 1,5). El paso MTP está limitado por la GPU.
- Siguiente: expertos en la verificación n=2 = 17,1 ms frente a 8,8 ms con n=1 (1,95×). Si dos tokens comparten expertos y el camino
  MUL_MAT_ID (mm, batch=2) los lee dos veces, hay margen. Medir con test-backend-ops.

### 06-dic 01:30–02:01 — expertos compartidos en la verificación MTP (queue-dedup.sh, logs/queue-dedup.out)
- **Diagnóstico.** En el grafo de verificación (n=2) los expertos costaban 17,1 ms frente a 8,8 con n=1 (1,95×).
  test-backend-ops con un caso nuevo (2 tokens que comparten 0/4/8 expertos; `tools-moe-overlap.diff`): el camino vec de MUL_MAT_ID
  lanza un despacho por token y tarda 2× aunque compartan los 8 (q4_K: 59 µs n=1, 116 µs n=2 con ov=0/4/8).
  El camino mm (mul_mm_id) sí agrupa por experto, pero es 2,2× más lento (257 µs).
- **Solape real** (llama-eval-callback con MOE_OVERLAP=1, mismo diff; 2.069 tokens de prompts, README y código, 80.652 pares):
  dos tokens consecutivos comparten de media **3,49 de 8 expertos** (0: 6,9 %, 2: 14 %, 4: 19 %, 6: 10,9 %…).
- **Cambio.** Especialización ID_DEDUP de los shaders mul_mat_vec (NUM_COLS = 2, constant_id 3): un despacho para los 2 tokens;
  el workgroup del primer token que usa un experto calcula todos los tokens que lo usan; los del token siguiente para ese experto
  salen sin leer pesos. Cada columna se calcula igual que antes (bit a bit). Solo Q4_K/Q5_K (mmvq y f32): para q6_K (down) la
  variante de 2 columnas es más lenta que dos despachos con poco solape (204 frente a 172 µs con ov=0; mmvq q6_K tampoco gana).
  Saltar las columnas inactivas con una rama uniforme empeoró un poco: descartado.
- Microbench (µs, n=2, ov 0/4/8): q4_K 118/91/63 (antes 116/116/110); q5_K 145/111/77 (antes 141/170/136); q5_K down 153/122/89.
- 1302/1302 test-backend-ops MUL_MAT_ID. Greedy MTP IDÉNTICO. Grafo de verificación ~56 → 53,7 ms
  (q4_K 5,74 → 4,72; q5_K 4,64 → 3,84; q5_K down 2,47 → 2,21; q6_K igual).

| A/B mismo binario (GGML_VK_DISABLE_MMV_ID_DEDUP de control) | dec corto | pp16K | dec16K |
|---|---|---|---|
| control | 28,20 / 28,13 | 397,4 / 396,1 | 30,16 / 30,04 |
| **dedup** | **29,02 / 28,98** | 396,9 / 396,9 | **31,02 / 30,86** |

- **ACEPTADO: +3,0 % decode con MTP**, +2,8 % a 16K. Sin MTP no cambia (n=1). `patches-qwen4-fuse6.diff`, rama qwen4-opt 77dad9b.
- Siguiente: generalizar a 3–4 tokens y repetir el barrido de --spec-draft-n-max (con dedup, verificar 3 tokens cuesta menos).

### 06-dic 02:07–03:18 — dedup de 3-4 tokens, barrido de n_max y fusiones de la verificación (queue-nmax.sh, queue-fuse8.sh)
- **Dedup para 2..4 tokens** (eac40ba): pipelines ID_DEDUP con NUM_COLS 2..4. Tests nuevos de corrección (temporales, en
  `tools-moe-overlap.diff`): 108/108 con n=2,3,4, solape 0/3/8, B compartida o por slot. Ojo: los tests estándar de MUL_MAT_ID
  no cubren n=2..4 con q4_K/q5_K, así que el 1302/1302 anterior no probaba el camino nuevo.
- Barrido de n_max (dec corto = prosa con thinking; dec16K = lista predecible):

| | dec corto | acept. | dec16K |
|---|---|---|---|
| **mtp1** | **29,01 / 28,99** | 0,70 | 31,1 / 30,5 |
| mtp2 + dedup | 27,75 / 27,73 | 0,48 | **35,2 / 33,2** |
| mtp2 sin dedup | 26,77 | 0,48 | 34,4 |
| mtp3 + dedup | 24,36 | 0,33 | 34,0 |

  mtp1 sigue siendo el mejor en prosa; mtp2 gana ~10 % en texto predecible. Dedup de 3 tokens: +3,7 % a mtp2, greedy idéntico con y sin.
  mtp2 no da el greedy de la referencia mtp1: verificar 3 tokens cambia el orden numérico de GDN/atención (no es la dedup).
- **fuse8** (61f2d3b + f37ecda): MUL_MAT_ID + MUL (pesos de expertos) fusionado también con 2..8 tokens (índice slot + token·n_used),
  y UNARY_MUL admite una entrada estridada sin broadcast (z de GDN con n=2). Verificación: 1.423 → 1.353 despachos, 7,28 → 6,90 ms.
  A/B frente a eac40ba: 29,10 / 29,16 frente a 29,09 / 28,98 (+0,3 %, dentro del ruido pero gana a ambos vecinos). Greedy idéntico
  con y sin MTP. ACEPTADO.
- **fuse9** (d00febd): CONT (transpuesto) + SSM_CONV + SILU en la conv de replay; ssm_conv.comp lee src0 con stride nb00.
  Dos trampas: ggml_can_fuse exige formas iguales en la cadena (usar ggml_can_fuse_subgraph) y graph_optimize adelantaba el CONT
  (ahora no se adelanta si su siguiente nodo real es el SSM_CONV que lo lee). 28 fusiones por paso (12,5 → 6,7 µs), pero el grafo
  de verificación queda igual en el perfil (53,39 → 53,42 ms). Greedy idéntico. Sin A/B propio; va en la calificación final.

### 06-dic 03:18–04:15 — borrador adaptativo, calificación de fuse9, dedup híbrida q6_K
- **--spec-draft-p-min** (queue-pmin.sh): corta el borrador en la primera posición bajo el umbral (también la primera).
  dec corto: mtp1 29,13 / 29,13 (p_min 0); mtp1 p0,3 28,77; mtp2 p0,5 27,40 / 27,43; mtp2 p0,75 26,41 / 26,35; mtp3 p0,75 26,41.
  RECHAZADO: el borrador se calcula igual y verificar n=1 (45 ms) apenas cuesta menos que n=2 (53 ms).
- **Calificación fuse9** (queue-qual9.sh, d00febd, --long 49152): mtp1 dec 29,11 / 29,03, pp16K 407 / 405, dec16K 30,9 / 30,6,
  pp48K 333 / 334, dec48K 29,1 / 28,9, agujas 3/3 en todo, 39,29 GiB. Base: dec 22,36, pp16K 427, pp48K 354,5, dec48K 19,7.
  CALIFICADO, ahora es `best-config.json` (`patches-qwen4-fuse9.diff`).
- **Dedup híbrida q6_K** (2 columnas solo para expertos compartidos + despachos por token para el resto): correcta (108/108) pero
  más lenta: 232 / 205 / 193 µs (ov 0/4/8) frente a 172 por token. Los workgroups que salen sin trabajo y el despacho extra
  cuestan más que lo ahorrado. RECHAZADO, revertido.

## STATUS 06-dic 04:15 — meseta de las ops pequeñas
| métrica | inicio 06-dic (fuse) | ahora (fuse9) | techo práctico | % |
|---|---|---|---|---|
| decode MTP prosa | 27,89 | **29,1** | ~36,9 (verificar 3,6 GB + borrador 0,16 GB a 82 GB/s, 1,70 tok/paso) | 79 % |
| decode base | 22,15 | **22,36** | 25,2 | 89 % |
| pp16K MTP | 387 | 407 | — | |
| dec48K MTP | 28,1 | 29,1 | — | |

Dónde se va el tiempo (paso MTP ≈ 57,5 ms): verificación 53,4 ms = matmul 46,6 (ideal ~44 a 82 GB/s; q6_K down sin dedup ~0,9 ms)
+ ops pequeñas 6,8 ms (GDN 1,86 ms es trabajo real; el resto son ~1.300 despachos a 2,5–7 µs) + borrador 2,6 + catch-up 1,5.
Las tres últimas palancas de ops pequeñas dieron +0,3 %, ~0 y negativo: meseta.

Palancas que quedan, por coste estimado:
1. Replay de GDN sin copias (3 GET_ROWS + 4 CPY por capa, ~0,8 ms/paso): necesita doble búfer en llama-memory-recurrent
   para que el kernel guarde las entradas nuevas sin carrera entre workgroups. Grande.
2. Fusión de la cadena de conv de replay (GET_ROWS + CONCAT + CPY, ~0,4 ms/paso): kernel nuevo. Medio.
3. Borrador + catch-up en un solo grafo (~1 ms/paso): cambios en common/speculative.cpp. Grande.
4. Con pérdida (descartado por el usuario por ahora): cuantización más baja de expertos.

### 06-dic 10:39–11:06 — borrador probabilístico (queue-prob.sh, logs/queue-prob.out)
`--spec-draft-sampling probabilistic`: el borrador muestrea (top-k 10, temp del objetivo) y el servidor verifica por rechazo
min(1, p/q). Por defecto (greedy) toma el argmax del borrador y compara con el token muestreado. Motor d00febd, d2t 64K.

| | dec corto | acept. | pp16K | dec16K |
|---|---|---|---|---|
| mtp1 greedy (best, ×2) | 29,19 / 29,16 | 0,696 | 404 / 406 | 30,9 / 30,9 |
| mtp1 prob (×2) | 29,09 / 28,96 | 0,718 | 403 / 403 | 30,9 / 30,7 |
| mtp2 greedy | 27,80 | 0,483 | 405 | 33,3 |
| mtp2 prob (×2) | 28,00 / 27,98 | 0,504 | 403 / 403 | 31,0 / 31,0 |
| mtp3 prob | 24,24 | 0,34 | 403 | 27,9 |

- **RECHAZADO.** La aceptación sube ~2 puntos, pero la velocidad no: mtp1 −0,4 %. Con rechazo el texto generado cambia
  (otro camino del RNG), así que dec corto no compara exactamente el mismo trabajo; el signo no compensa el riesgo.

### 06-dic 10:40– — auditoría del MTP frente a vLLM (vllm/models/qwen4_exp/nvidia/mtp.py, hyperconnection.py)
- Coincide: normas Gemma (+1) del GGUF = checkpoint original (leído por rango HTTP), eh_proj = fc_embedding + fc_hidden con
  peso 1 en cada flujo (combine sin injection), matemática de las hyper-connections, h del tronco antes del mezclador final,
  h del paso anterior del borrador para los pasos 2+, limpieza de la KV del borrador tras verificar, rope e indexer.
- Diferencia: `pre_fc_norm_hidden` es una RMSNorm sobre todo hc·n_embd en vLLM/SGLang (= upstream #33778); a274a39 normaliza
  por flujo. El 05-dic, master (solo cambia eso en el MTP) bajó mtp1 de 0,725 a 0,683 con 6 prompts: hay que medirlo mejor.
- `index_share_for_mtp_iteration` (vLLM) es una optimización de velocidad, no de fidelidad: su camino AMD no la usa.
- Motor: conmutador `LLAMA_MTP_HNORM_GLOBAL=1` y traza por posición en INFO. Medidor `acc_pos.py` (12 prompts, suma cuentas).
  Cola `queue-accpos.sh`: por flujo frente a global, muestreo y greedy, con y sin d2t, n_max 3.

### 06-dic 11:06–11:41 — aceptación por posición, hnorm por flujo frente a global (queue-accpos.sh, logs/acc_pos.jsonl)
12 prompts × 512 tokens (los 6 del bench + castellano, C++, Rust, SQL, razonamiento), n_max 3. `cum` = fracción de pasos con
≥ k aceptados; `cond` = aceptación en la posición k si se aceptó la anterior.

| | tok/paso | cum (1, 2, 3) | cond (1, 2, 3) |
|---|---|---|---|
| muestreo, d2t 64K, por flujo | 2,038 | 0,683 / 0,282 / 0,074 | 0,683 / 0,413 / 0,262 |
| muestreo, d2t 64K, **global** | **2,153** | 0,707 / 0,342 / 0,105 | 0,707 / 0,484 / 0,306 |
| muestreo, sin d2t, por flujo | 2,063 | 0,706 / 0,284 / 0,072 | 0,706 / 0,403 / 0,255 |
| muestreo, sin d2t, **global** | **2,168** | 0,723 / 0,342 / 0,103 | 0,723 / 0,473 / 0,302 |
| greedy, d2t 64K, por flujo | 2,227 | 0,789 / 0,341 / 0,097 | 0,789 / 0,433 / 0,284 |
| greedy, d2t 64K, global | 2,224 | 0,738 / 0,366 / 0,121 | 0,738 / 0,496 / 0,329 |

- Con muestreo (temp 1,0, el modo recomendado y el del bench) la norma global gana en las tres posiciones: +5,6 % tok/paso con
  n_max 3 y +2,4 puntos en la 1.ª. Con greedy empata en total, pero pierde 5 puntos en la 1.ª posición.
- El texto cambia entre variantes (la verificación de k tokens cambia el orden numérico), así que por prompt hay ±0,05 de ruido.
- d2t 64K cuesta 1–2 puntos en la 1.ª posición; nada en las siguientes.
- vLLM publica 2,25 tok/paso con n_max 3 (otros prompts): con la norma global estamos cerca (2,15). La fidelidad del borrador
  ya no es la palanca grande; la aceptación encadenada (0,48 y 0,30) es la del propio módulo MTP.
- Siguiente: A/B de velocidad mtp1/mtp2 con norma global (queue-hnorm.sh).

### 06-dic 11:42–12:05 — velocidad con hnorm global (queue-hnorm.sh, logs/queue-hnorm.out)
| | dec corto (acept.) | pp16K | dec16K |
|---|---|---|---|
| mtp1 por flujo (best, ×2) | 29,03 / 29,09 (0,696) | 408 / 404 | 30,5 / 31,1 |
| mtp1 global (×2) | 28,91 / 28,88 (0,691) | 405 / 406 | 30,9 / 30,9 |
| mtp2 global (×2) | 28,48 / 28,39 (0,502) | 408 / 405 | **34,3 / 35,6** |
| (mtp2 por flujo, 02:07) | 27,75 (0,48) | | 35,2 / 33,2 |

- mtp1 global: −0,5 %, dentro del ruido (en los 6 prompts del bench la 1.ª posición empata: 0,691 frente a 0,696). Sin cambio.
- mtp2 global: +2,5 % en prosa frente a mtp2 por flujo, pero aún −2,2 % frente a mtp1. En texto predecible, +13 % frente a mtp1.
- Idea: profundidad adaptativa. Siempre 1 token de borrador; el 2.º solo si el MTP lo da con confianza ≥ τ. El p_min de
  las 03:18 perdía porque cortaba también el 1.º. Conmutador `LLAMA_SPEC_P_MIN_FROM=1` (common/speculative.cpp, impl MTP).

### 06-dic 12:05–12:35 — profundidad adaptativa (queue-adapt.sh, logs/queue-adapt.out)
n_max 2, hnorm global, `LLAMA_SPEC_P_MIN_FROM=1`: el 1.º token siempre; el 2.º solo con p ≥ τ.

| | dec corto (acept.) | dec16K |
|---|---|---|
| mtp1 best (×2) | 29,15 / 29,13 (0,696) | 31,1 / 31,0 |
| τ 0,85 (×2) | 28,62 / 28,61 (0,691) | 32,0 / 33,3 |
| τ 0,70 (×2) | 28,15 / 27,92 (0,647) | 33,5 / 33,8 |
| τ 0,50 (×2) | 28,30 / 28,46 (0,601) | 37,5 / 35,5 |

- **RECHAZADO.** En prosa pierde frente a mtp1 con todos los τ (−1,8 % con 0,85). La confianza del 2.º token solo se conoce
  después de calcular el 2.º paso del borrador: esos ~2,6 ms se pagan siempre, y solo se ahorra verificación.
- En texto predecible τ 0,5 iguala o supera a mtp2 (37,5 / 35,5).
- Conclusión del día: en prosa, el best sigue siendo mtp1 con hnorm por flujo (29,1). Para que mtp2 gane en prosa hace falta
  que el borrador acierte más en la 2.ª posición: el reentrenamiento (`PLAN-FASTMTP.md`).

### 06-dic 12:46–14:29 — borradores publicados: DFlash2 y CodeMTP (queue-drafters/codemtp/cmtp.sh)
Aceptación (`acc_pos.py`, 12 prompts × 512, muestreo, n_max 3); referencia MTP original con hnorm global: 2,15 tok/paso.

| borrador | tok/paso | acum. pos 1 / 2 / 3 |
|---|---|---|
| DFlash2 Q8_0 (`-md`, n3) | 2,04 | 0,566 / 0,308 / 0,171 |
| DFlash2 n7 | 2,19 | 0,550 / 0,284 / 0,157 / 0,091 / … |
| CodeMTP BF16 `-md`, hnorm global / por flujo | 2,40 / 2,41 | 0,694 / 0,446 / 0,262 |
| **CodeMTP injertado** (shard Q8_0 de `blk.40`, LM head Q6_K + d2t64) | **2,40** | 0,705 / 0,434 / 0,257 |

- DFlash2: **RECHAZADO** (acepta menos que el MTP original).
- CodeMTP como `-md` BF16: 21,3 (n1) / 20,1 (n2) / 16,2 (n3) tok/s. Cada paso de borrador lee su LM head BF16 de 970 MB.
  Su `output`/`token_embd` coinciden con los del principal (coseno 0,9998 frente al Q6_K); solo cambia `blk.40`.
- Injerto: `codemtp_shard.py` escribe `blk.40.*` con los nombres del principal (fusiona hc_*_down + hc_*_inject) en Q8_0.
  El cargador acepta sustituir tensores solo si el shard lleva `shard.override_tensors = true` (parche en llama-model-loader.cpp).
  `--shard d2t.gguf,codemtp.gguf` en una sola opción (dos `--shard` dan aviso de «solo el último»).

Velocidad, modo medida (×2 cada una):

| | dec corto (acept.) | pp16K | dec16K |
|---|---|---|---|
| mtp1 best | 29,20 / 29,18 (0,696) | 406 / 402 | 30,8 / 31,0 |
| cmtp1 | 29,10 / 29,16 (0,712) | 406 / 406 | 30,5 / 29,5 |
| cmtp2 | 28,56 / 28,62 (0,513) | 406 / 404 | **37,2 / 37,2** |
| cmtp3 | 26,73 / 26,73 (0,420) | 407 / 405 | **42,8 / 39,2** |

- En prosa corta, mtp1 sigue arriba: cmtp2 −2 %, cmtp3 −8 % (frente a mtp2/mtp3 originales: +2 % y +10 %).
- En texto predecible, cmtp2 +20 % y cmtp3 +27–39 %. Por prompt, cmtp2 gana en 2 de 6 (31,8 / 31,0 frente a 27,8 / 30,4)
  y pierde en otros 2 (26,1 / 26,0 frente a 28,9 / 28,9): depende del contenido.
- Siguiente: profundidad adaptativa sobre CodeMTP (con más aceptación en las posiciones 2–3 el corte por τ puede compensar).

### 06-dic 14:29–14:58 — CodeMTP injertado + profundidad adaptativa (queue-cmtp-adapt.sh)
`LLAMA_SPEC_P_MIN_FROM=1`: el 1.º token siempre; los siguientes solo con p ≥ τ.

| | dec corto (acept.) | dec16K |
|---|---|---|
| mtp1 best (×2) | 29,15 / 29,05 (0,696) | 31,0 / 30,8 |
| **cmtp2 τ 0,50 (×2)** | **29,58 / 29,57** (0,635) | **37,3 / 37,2** |
| cmtp3 τ 0,70 (×2) | 28,98 / 28,87 (0,620) | 40,3 / 40,1 |
| cmtp3 τ 0,50 (×2) | 28,54 / 28,45 (0,548) | 42,8 / 37,8 |

- **cmtp2 τ 0,5 gana en todo:** prosa +1,6 % (29,58 frente a 29,10; ruido ±0,1) y texto predecible +20 %.
  Con el MTP original la misma idea perdía (28,3): ahora el 2.º token acierta más y compensa su paso de borrador.
- cmtp3 adaptativo: el mejor en texto predecible, pero −0,7 % en prosa con τ 0,7.
- Siguiente: barrido de τ (0,35 / 0,65) y calificación 48K de cmtp2-pf50 (queue-cmtp-qual.sh).

### 06-dic 14:58–15:24 — barrido de τ y calificación 48K de cmtp2-pf50 (queue-cmtp-qual.sh)
| | dec corto (acept.) | dec16K | pp48K | dec48K | GiB |
|---|---|---|---|---|---|
| cmtp2 τ 0,35 (×1) | 29,72 (0,582) | 36,6 | | | |
| cmtp2 τ 0,65 (×1) | 29,23 (0,644) | 35,7 | | | |
| **cmtp2 τ 0,50** (×2, --long 49152) | 29,46 / 29,62 (0,635) | 37,3 / 37,2 | 335,0 / 334,7 | 29,6 / 29,2 | 39,68 |
| mtp1 fuse9 (control) | 29,11 (0,696) | 31,0 | 335,2 | 29,0 | 39,29 |

- **cmtp2-pf50 CALIFICADO**, ahora es `best-config.json` (`patches-qwen4-cmtp.diff`, shard sha 80da99f7…).
  Agujas 3/3 en todo; prefill igual; +0,4 GiB (Q8_0 frente a Q5_K en blk.40).
- τ 0,35 da 29,72 en una sola pasada (+0,2 sobre τ 0,5, dentro de lo que hay que repetir); dec16K algo menor. Pendiente ×2.

### 06-dic 15:37–15:49 — τ 0,35 frente a τ 0,5, intercalados (queue-tau35.sh)
| | dec corto (acept.) | dec16K |
|---|---|---|
| **cmtp2 τ 0,35** (×2 + 1 de las 14:58) | **29,74 / 29,80** / 29,72 (0,582) | 37,4 / 37,6 / 36,6 |
| cmtp2 τ 0,50 (×2) | 29,55 / 29,55 (0,635) | 37,2 / 37,4 |

- τ 0,35 gana +0,2 tok/s (+0,7 %) en las tres pasadas; dec16K igual. **ACEPTADO:** `best-config.json` = `q4-cmtp2-pf35`.
  La calificación 48K se hizo con τ 0,5 (τ solo decide cuándo proponer el 2.º token).

### 06-dic 15:45 — memoria: dónde están los 39,7 GiB
Proceso en marcha: drm-resident-gtt 25,9 GiB (pesos GPU ~23,3 + KV 64K, estados y buffers) + RssAnon 12,1 GiB.
La PLE (`per_layer_token_embd`, 10,7 GiB, `-ot ...=CPU`) está copiada en memoria anónima: Vulkan declara
`mmap_support = !is_integrated_gpu`, así que en la 880M el modo auto carga sin mmap. Cada token solo lee una fila de 46 KB.
- Prueba: `--load-mode mmap` (queue-mmap.sh). Importar los pesos GPU desde el mmap (`buffer_from_host_ptr`) no ahorra en
  marcha en una iGPU y en AMD está vetado (amdgpu revalida las páginas importadas en cada envío). Upstream: issue #31538.

### 06-dic 15:49–16:30 — memoria: PLE en mmap y cabeza CodeMTP en Q5_K (queue-mmap.sh, queue-mem2.sh)
| | dec corto | dec16K | GiB |
|---|---|---|---|
| pf50 (control del bloque 1) | 29,27 | 37,4 | 38,41 |
| pf50 `-lm mmap` (lectura perezosa auto: PLE > 4 GiB) ×2 | 28,79 / 28,88 | 36,1 / 36,7 | **27,4** |
| pf35 best (control del bloque 2) ×2 | 29,76 / 29,80 | 37,2 / 37,2 | 38,38 |
| pf35 `-lm mmap --lazy-mode off` ×2 | 28,19 / 28,16 | 36,2 / 34,8 | 27,3 |
| pf35 cabeza Q5_K ×2 | 27,35 / 28,05 (acept. 0,541) | 37,0 / 36,0 | — |

- mmap con lectura perezosa: **−11 GiB** a cambio de −1,5 % en prosa. Sin lectura perezosa (fallos de página) es peor: −5,4 %,
  también con la caché caliente (2.ª pasada igual). Causa sin aislar. Alternativa de poca memoria, no best.
- Cabeza Q5_K (ggml_quantize_chunk sin imatrix): aceptación n3 2,317 frente a 2,395 (Q8_0) y −6 % de velocidad.
  **RECHAZADO**: la Q8_0 solo cuesta +0,3 GiB.
- Receta sybil-solutions para la Arc B390 (28,6 tok/s, n_max 1): usa mmap + lazy para la PLE, KV del borrador q8_0,
  cabeza de borrador 96K Q3_K y `QWEN4_MTP_FUSE_SYNC` (MTP sync + draft en un lote). Portado FUSE_SYNC (queue-fsync.sh).

### 06-dic 16:30–16:50 — FUSE_SYNC portado (queue-fsync.sh)
Solo el trozo de `common/speculative.cpp` del parche b390 (aplica limpio). Aceptación n3 2,399 (sin fusionar: 2,395): correcto.

| | dec corto | dec16K |
|---|---|---|
| pf35 best ×2 | 29,80 / 29,77 | 37,2 / 37,0 |
| pf35 + `QWEN4_MTP_FUSE_SYNC=1` ×2 | 29,19 / 29,75 | 37,1 / 37,2 |

- **RECHAZADO** (neutro o −1 %). En la 880M el paso del MTP no está limitado por lanzamientos: juntar sync y draft no ahorra.
  Parche revertido; el motor vuelve a ser `patches-qwen4-cmtp.diff`.

### 06-dic 17:00–17:55 — mmap perfilado y A/B limpios (queue-profmmap.sh, queue-abmmap.sh, queue-lazy.sh)
- Perfil por grafo (logger, sincroniza cada grafo): sin diferencia. 400 tokens en 16,36 s (best) frente a 16,40 s (mmap);
  GPU por grafo 62,1 frente a 62,4 ms. La pérdida no está en la GPU: está en el solape CPU/GPU, que el logger oculta.
- `--lazy-mode on` funciona sin `-lm mmap`: solo la PLE (10,7 GiB, CPU) va en mmap con MADV_RANDOM y prefetch; el resto se
  carga como en el best.

| intercalados, modo medida | dec corto | dec16K | GiB |
|---|---|---|---|
| pf35 best ×2 (bloque A) | 29,76 / 29,54 | 37,2 / 37,4 | 38,4 |
| pf35 `-lm mmap` ×2 | 29,37 / 29,38 | 37,0 / 36,9 | 27,4 |
| pf35 best ×2 (bloque B) | 29,77 / 29,74 | 37,3 / 36,6 | 38,4 |
| pf35 `--lazy-mode on` ×2 | 29,64 / 29,59 | 36,9 / 36,5 | **27,7** |

- `-lm mmap`: −0,9 % en prosa (la medida anterior, −1,5 %, exageraba). Pierde ~0,4 tok/s en los 6 prompts, las 2 rondas.
- **`--lazy-mode on` solo: −0,5 % en prosa, −10,7 GiB.** Aceptación idéntica (0,582); prefill igual.
- Perfil de poca memoria: `configs/q4-cmtp2-pf35-lazy.json`. El best sigue siendo pf35 (objetivo: velocidad de decode).

### 06-dic 18:19–18:29 — calificación 48K del perfil de poca memoria (queue-lazyqual.sh)
| `--long 49152` | dec corto | pp16K | dec16K | pp48K | dec48K | agujas | GiB |
|---|---|---|---|---|---|---|---|
| pf35 `--lazy-mode on` | 29,60 | 403,7 | 36,9 | 333,6 | 35,6 | 3/3 y 3/3 | **28,9** |
| pf35 best (control) | 29,77 | 406,0 | 37,1 | 334,7 | 35,9 | 3/3 y 3/3 | 39,7 |

- **Calificado.** Perfil de poca memoria: −10,7 GiB, −0,6 % en prosa, −0,8 % a 48K.
- Primera calificación 48K del best con τ 0,35 (la anterior fue con τ 0,5): dec48K 35,9 frente a 29,2–29,6.
  A 48K la respuesta es corta y predecible (aceptación 1,0 frente a 0,708): con τ 0,35 se propone el 2.º token más a menudo.

### 06-dic — decisión: el perfil de poca memoria pasa a best
- El usuario elige `q4-cmtp2-pf35-lazy` (`--lazy-mode on`) como best: 28,9 GiB frente a 39,7 GiB, −0,5 % en prosa.
  `best-config.json` actualizado; `q4-cmtp2-pf35` queda en `previous`. Las próximas A/B usan el perfil lazy como control.
- Siguiente palanca: ajuste de los kernels mat-vec de la verificación para RDNA3.5 (filas por workgroup `rm_kq`/`rm_stdq`
  y tamaño de workgroup DMMV). Hoy la 880M usa los valores genéricos (solo GCN e Intel tienen ajuste propio) y nunca se probó.
  Hueco: matmul de la verificación 46,6 ms frente a ~44 ideal a 82 GB/s (expertos a 75 GB/s, HC Q8_0 m=260 k=8192 a 68 GB/s).

### 06-dic 19:30–20:29 — barrido de kernels mat-vec (queue-mmvtune.sh, mmvtune_report.py, logs/mmvtune/)
Conmutadores nuevos en el motor (por entorno; sin variables, igual que antes): `GGML_VK_MMV_RM_{STDQ,KQ,STDQ_INT,KQ_INT,ID}`,
`GGML_VK_MMV_SG`, `GGML_VK_MMV_WG` (large/auto). Casos `QWEN4_MMV_PERF=1` en test-backend-ops perf: las 13 formas reales
(9 densas + 4 de expertos) con n = 1, 2, 3. 16 variantes × 2 rondas, control cada 4. Total ponderado por forma (ms/token de matmul):

| | base | mejor variante | peor |
|---|---|---|---|
| n=1 | 36,09 | 36,00 (wgauto) | 38,92 (wglarge) |
| n=2 | 44,92 | 44,83 (wgauto) | 50,71 (wglarge) |
| n=3 | 56,23 | 55,74 (rmkq1, −0,9 %) | 70,63 (wglarge) |

- **RECHAZADO.** Las densas grandes (`attn_qkv_gate`, LM head) ya van a 83 GB/s. Ninguna variante gana más de 0,5 ms en total.
  sg32 (−16 % en q5_K down n=3) y RM_ID=1 (−10 %) empeoran otras formas. Los valores genéricos ya son casi óptimos en la 880M.
- Ojo: las formas pequeñas (1–2 MB) caben en la L2 en el microbench; sus µs son optimistas frente al modelo real.
- Anomalía vista: q5_K down (m=2048, k=512) con n=3 tarda 338 µs frente a ~222 lineal.

### 06-dic 20:29–20:40 — dedup de expertos con solape controlado (queue-dedupov.sh, logs/dedupov/)
`test_mul_mat_id_ov` (QWEN4_MMV_OV=1): los tokens 1..n-1 comparten 0/4/8 de 8 expertos con el token 0. Dedup frente a
`GGML_VK_DISABLE_MMV_ID_DEDUP` (un despacho por token), 3 + 2 pasadas.

| µs (dedup / por token) | ov 0 | ov 4 | ov 8 |
|---|---|---|---|
| q4_K gate/up n=3 | 181 / 173 | **124 / 168** | 75 / 160 |
| q5_K gate/up n=3 | 228 / 211 | **160 / 207** | 93 / 199 |
| q5_K down n=2 | 153 / 144 | **125 / 145** | 91 / 142 |
| **q5_K down n=3** | 340 / 216 | **252 / 214** | 172 / 209 |
| q6_K down (sin dedup) | igual | igual | igual |

- Causa: con dedup cada workgroup activo calcula las 3 columnas. En down (k=512, 2048 filas) hay muchos workgroups con poco
  trabajo cada uno: el cálculo y las reducciones extra pesan más que los pesos compartidos. En gate/up (k=2048) domina la lectura.
- Con el solape real (~3,5 de 8) la dedup de 3 tokens pierde en q5_K down: ~38 µs × 17 capas ≈ 0,65 ms por paso de 3 tokens.
- Cambio: `GGML_VK_MMV_ID_DEDUP_N3_MIN_K` (con 3-4 tokens, dedup solo si k ≥ N3_MIN_K). Sin pérdida: el camino por token calcula
  cada columna igual. Candidato `q4-cmtp2-pf35-lazy-dd3k` (N3_MIN_K=1024). A/B en queue-dd3k.sh.

### 06-dic 20:40–21:01 — A/B dd3k (queue-dd3k.sh, logs/queue-dd3k.out)
| | dec corto | dec16K | pp16K |
|---|---|---|---|
| lazy (control ×3) | 29,59 / 29,66 / 29,56 | 36,72 / 36,80 / 36,81 | 404,4 / 403,9 / 402,3 |
| **lazy + N3_MIN_K=1024** (×2) | **29,98 / 29,91** | 36,91 / 37,10 | 402,7 / 403,9 |

- **ACEPTADO: +1,2 % en prosa** (gana a los dos vecinos y en los 6 prompts), +0,6 % a 16K. Greedy idéntico 4/4.
  `best-config.json` = `q4-cmtp2-pf35-lazy-dd3k`. Falta la calificación 48K (va con el siguiente lote).
- Siguiente (petición del usuario: atacar el resto del decode a lo grande). Hueco del paso de 3 tokens (perfil 17:25, con logger):
  ~70 ms frente a ~49 ideal. Expertos ~6,5 ms de exceso (q6_K relee expertos compartidos, dedup ineficiente), ops pequeñas
  + GDN ~7,5 ms, borrador ×2 + catch-up ~5 ms. Tres bloques con conmutador propio: expertos compactados, fusión por capa, borrador.

### 06-dic 21:01–21:05 — perfil por op del best (lazy) en prosa, 16K y 48K (queue-decprof2.sh, logs/decprof2-*.txt)
`prof_decode.py` admite ahora un 3.er argumento CTX (documento de CTX tokens como prompt, como el bench largo).
Cifras con logger (sincroniza cada grafo; infla ~8 %). Grafo de verificación de 3 tokens:

| | prosa | 16K | 48K |
|---|---|---|---|
| verificación n=3 (ms/grafo) | 61,9 | 67,2 | 70,2 |
| FLASH_ATTN_EXT (10 capas) | 0,31 | 2,21 | 2,42 |
| GET_ROWS (142 despachos) | 0,40 | 1,19 | 2,58 |
| LIGHTNING_INDEXER | 0,19 | 0,96 | 2,13 |
| TOP_K + TOP_K_MASK | 0,06 | — | 0,53 |

- Prosa: 1.961 despachos por grafo, 636 de matmul (55,2 ms) y 1.325 del resto (7,2 ms, casi todos de 2–3 µs: suelo de despacho).
  Bloque DeltaNet ≈ 4,0 ms (GDN 1,97 + ~20 despachos/capa de conv, normas, puertas, copias de replay); HC ≈ 1,2 ms; glue MoE ≈ 0,6.
- Expertos a n=3 frente al ideal por bytes (expertos únicos con el solape real): q6_K down +2,2 ms (relee los compartidos, sin dedup),
  q5_K down +1,3 (ya con dd3k), gate/up +1,0. Total ≈ 4,5 ms.
- Borrador: 2 pasos MTP de 2,85 ms + catch-up 2,19 ms = 7,9 ms por paso (ideal por bytes ≈ 5).
- **Atención "dispersa" a 48K:** `FLASH_ATTN_EXT k(256,41728)` con máscara `m(41728,3)`: recorre todo el contexto con la
  máscara top-k en vez de leer solo las 2.048 claves elegidas (512 pools de 4). Los GET_ROWS y el indexer también crecen con el
  contexto. En el prefill a 48K, FA es la op más cara: 335 ms de 1.459 por ubatch de 512 (23 %), por encima de cualquier matmul.

## STATUS 06-dic 21:30 — prioridad nueva: velocidad para programación agéntica
Decisión del usuario: optimizar primero lo que pesa al programar con agentes (contexto largo de 16–64K, prefill incremental de
resultados de herramientas a gran profundidad, decode de código y llamadas a herramientas). La cifra "prosa" (`dec_short`: prompts
cortos, respuesta libre, aceptación 0,58) pasa a segundo plano.

Best: `q4-cmtp2-pf35-lazy-dd3k` (28,9 GiB). Distancia al techo en el uso agéntico:

| métrica | ahora | techo | % | cómo |
|---|---|---|---|---|
| decode 16K | 36,9 | ~55 | ~67 % | ~2,9 tok/paso, ~4,2 GB/paso a 82 GB/s |
| decode 48K | 35,6 | ~57 | ~62 % | aceptación 0,9–1,0 |
| decode prosa | 29,9 | ~39 | ~77 % | ~1,9 tok/paso, ~4,05 GB/paso |
| prefill 16K | 403 | ~680 duro / ~560 realista | 59 % / 72 % | 7,2 GFLOP/token a 4,9 TFLOPS; expertos a 2,5 TFLOPS |
| prefill 48K | 334 | ~620 duro | ~54 % | |

Los techos de decode con MTP son estimaciones (tok/paso deducido de la aceptación, no medido por posición en esta config).

### Plan (en este orden)
1. **Bench agéntico** (`bench_llama.py`, modo nuevo): contexto de 32–48K con código real (ficheros de llama.cpp) y definiciones de
   herramientas; 2.º turno que añade un resultado de herramienta de 2–8K tokens (prefill incremental con prefijo en caché) y pide
   código. Medir: prefill incremental a esa profundidad, TTFT, decode de código, aceptación por posición, agujas. Sin esto no se mide
   lo que importa. Repetir el barrido de τ y n_max con ese bench (en código la aceptación es mayor: puede ganar cmtp3).
2. **Atención dispersa de verdad** (decode y prefill): FA que lea solo los pools elegidos por cada token (índices por fila de
   consulta, gather dentro del kernel), sin la máscara densa; quitar los GET_ROWS que crecen con el contexto; indexer eficiente
   (213 µs/capa a 48K para ~16 MFLOP). Estimación: prefill 48K +20–25 %, decode 48K +8–10 %. Sin pérdida (mismas claves y pesos).
3. **Expertos de la verificación** (+7 % en todos los casos): dedup exacta sin columnas inactivas ni workgroups vacíos (despacho
   indirecto con lista compacta de expertos únicos por número de tokens), q6_K incluido.
4. **Bloque DeltaNet en 3 kernels por capa** (pre: conv + normas + puertas + guardado; GDN leyendo las filas pendientes sin copias,
   con doble búfer; post: norma con puerta + guardado de pendientes): −~17 despachos/capa, ~1,5 ms/paso. Luego glue de HC y MoE.
5. **Borrador:** catch-up dentro del grafo del borrador y menos coste fijo (~2–3 ms/paso).
Techo de todo lo anterior: ~90 % del techo actual. Superarlo exige más tokens por paso (árbol de especulación o mejor borrador).

### Método de medida (estándar HF kernels, skill `rocm-kernels` de huggingface/kernels)
Dos niveles, como en `scripts/benchmark_kernels.py` y `scripts/benchmark_e2e.py` de esa skill:
- **Microbench por kernel:** corrección frente a la referencia (test-backend-ops en modo test, frente a CPU), latencia con
  calentamiento y media de iteraciones (test-backend-ops perf), y uso de ancho de banda (GB/s frente a 82). Obligatorio para cada
  kernel nuevo (atención dispersa, expertos, DeltaNet) antes del A/B extremo a extremo.
- **Extremo a extremo:** base frente a optimizado con carga real (`bench_llama.py`, control-candidato-control).
- El bench agéntico se AÑADE como 2.ª carga real. `dec_short`, 16K y 48K siguen como control fijo para no romper la serie histórica.
- Las dos páginas citadas (huggingface.co/docs/kernels/cli-skills y el índice de kernels) no fijan método; el método está en los
  ficheros de la skill. No hay referencias a ella en las carpetas de Inkling.

### Estado al cierre de la sesión
- Motor `llama.cpp/` (rama qwen4-opt, d00febd + `patches-qwen4-cmtp.diff` + conmutadores nuevos, sin commit): `GGML_VK_MMV_*`,
  `GGML_VK_MMV_ID_DEDUP_N3_MIN_K`, `GGML_VK_MMV_ID_DEDUP_MAX_N` en ggml-vulkan.cpp; casos temporales `QWEN4_MMV_PERF`,
  `QWEN4_MMV_OV` y `test_mul_mat_id_ov` en tests/test-backend-ops.cpp. Hay que regenerar el diff de parches antes de publicar.
- Falta la calificación 48K de dd3k (va con el primer lote de la sesión siguiente).
- Colas terminadas; sin servidores en marcha. Entorno de medida activo (throughput-performance + EC 3).

### 06-dic 21:31–21:57 — calificación de la build publicada (queue-publish.sh, logs/queue-publish.out)
`install.sh` en checkout limpio frente a upstream a274a39 sin parches, 2 rondas intercaladas, `--long 49152`.
Clean = dd3k: dec_short 29,9 (upstream 21,2), dec 16K 37,0 (20,1), pp 16K 404 (415), pp 41K 333 (345), 29,0 frente a 37,9 GiB,
agujas 3/3, equivalencia greedy IGUAL 4/4. El dec tras 41K (30 tokens) dio 36,2 y 29,4: aceptación 1,0 y 0,71, no reloj.
Publicado en el commit 81e59c9 (README público en la raíz).

### 06-dic 22:53–23:34 — bench agéntico (bench_llama.py --agent C --agent-only; queue-agent.sh, logs/queue-agent.out)
Sesión de agente con código real (llama.cpp a274a39: sampler, speculative, batch, kv-cache, context, graph) en llamadas
`read_file` con herramientas OpenAI. t1 en frío pide una implementación en C++ (512 tok); t2 añade un `read_file` de 3,4K tokens
(prefill incremental sobre la caché) y pide más código (384 tok); t3 pregunta por 3 agujas `// build-tag N`.
El modelo prefiere llamar a herramientas: con `tool_choice: none` sigue escribiendo la llamada como texto; hace falta decirle en
el mensaje que no llame a herramientas. 2 rondas intercaladas, best dd3k frente a upstream:

| | best 32K | upstream 32K | best 48K | upstream 48K |
|---|---:|---:|---:|---:|
| t1 pp frío | 312 | 323 | 290 | 301 |
| t1 decode de código | 34,7 | 19,3 | 33,4 | 15,4–18,9 |
| t1 aceptación pos 1 / 2 | 0,90 / 0,82 | | 0,89 / 0,78 | |
| t2 pp incremental (+3,4K) | 247 | 259 | 144 | 154 |
| t2 TTFT | 13,9 s | 13,3 s | 23,9 s | 22,4 s |
| t2 decode de código | 33,1 | 19,2 | 17–19 | 10,3 |

- En código la aceptación por posición es 0,89/0,80 (prosa 0,58 de media): repetir τ y n_max con este bench (cmtp3).
- **Umbral a ~49K tokens**: al pasar el contexto de ~49.150 tokens el paso de decode pasa de 29 a 58 ms (también en t3) y el
  prefill incremental cae a la mitad. Igual en upstream. Perfil por op a 46K y 53K en `queue-decprof3.sh`.
- **El prefill no usa la ruta FA dispersa de Vulkan**: exige el colapso GQA (1 token × 8 cabezas por workgroup), que solo se
  activa con N ≤ 8. Con N=512 la atención es densa sobre todo el contexto. Microbench (test-backend-ops QWEN4_FA_PERF, hs 256,
  2 cabezas KV, GQA 8, 2.051 celdas elegidas por pools de 4): a 41,7K, n=512 tarda 63 ms denso y 63 ms con la pista dispersa
  (44 ms con solape 0,95 entre tokens, por los bloques -inf); n=3 baja de 1,24 ms a 0,19–0,24 ms con la ruta dispersa.
  Prueba: `GGML_VK_FA_SPARSE_PREFILL=1` colapsa GQA también con N > 8 si hay pista dispersa (queue-qsa2.sh).
- Upstream (48 commits tras a274a39) ya integra nuestros parches 0001 (eh_proj 2D, a105b1924) y 0014 (hnorm global, 0a069810e).

### 06–07-dic 23:40–00:27 — prefill disperso en servidor (queue-spf.sh, logs/queue-spf.out)
`GGML_VK_FA_SPARSE_PREFILL=1` (config q4-dd3k-spf) frente al best dd3k, 2 rondas intercaladas, bench agéntico 32K y 48K.
Correcto: test-backend-ops FA OK con y sin el conmutador; equivalencia greedy IGUAL 4/4 (logs/eq-spf.json).

| | dd3k (r1 / r2) | spf (r1 / r2) | cambio |
|---|---:|---:|---:|
| pp 16K frío | 404,9 / 409,1 | 383,7 / 386,3 | −5,4 % |
| 32K t1 pp frío | 312,5 / 315,3 | 321,1 / 321,5 | +2,4 % |
| 32K t2 pp incremental / TTFT | 248 / 249 · 14,1 / 13,8 s | 287 / 288 · 12,0 / 11,9 s | +16 % · −2 s |
| 48K t1 pp frío | 289,7 / 292,1 | 257,0* / 314,6 | +8 % (r2) |
| 48K t2 pp incremental / TTFT | 143 / 145 · 24,1 / 23,7 s | 274 / 189 · 12,5 / 18,2 s | +60–90 % |
| decode de código | igual (34–37; 17–18 pasado el umbral de 49K) | igual | |

\* fase lenta (decode 20,5 a 46K): estado lento aleatorio, no el umbral.
- El decode no cambia: la ruta es solo de prefill (N > 8).
- El umbral de 49K se repite en las 4 pasadas de t2 salvo spf r1: decode 17–18 tok/s y pp incremental a la mitad. Es
  determinista, no presión de memoria: memwatch (logs/memwatch.csv) da 0 fallos mayores y 0 swap del servidor en la fase lenta.
- Pérdida a 16K: con KV corto la recolección por token no compensa. Variante híbrida: el valor del conmutador es ahora el
  KV mínimo (`GGML_VK_FA_SPARSE_PREFILL=16384`); el umbral sale de un barrido de microbench (QWEN4_FA_KV=8192,12288,...).
- t3 de agujas: una vez el modelo se negó ("no puedo revelar configuraciones internas"). Pregunta reescrita como cita de
  comentarios de código para las notas de versión.

### 07-dic 00:27–00:47 — causa del umbral de 49K (decprof3, thermal.py, QSA_UNION)
- **Perfil por op** (prof_decode.py, best dd3k, prompt de 46K frente a 53K reales): a 53K **todas** las ops tardan ~1,8–2× más,
  también las matmul de pesos que no dependen del contexto (MUL_MAT_VEC q8_0 m=12288 n=3: 10,0 → 19,9 ms/grafo con logger;
  MTP n=1: 3,55 → 6,13 ms/grafo). No es una op de atención: es el ancho de banda efectivo de todo el proceso.
- Relojes normales en la fase lenta (sclk 2,88 GHz, mclk 2800, fclk 1500, busy 100 %), potencia más baja (35–45 W): la GPU espera.
- **No es térmico** (thermal.py, logs/queue-thermal.out): el mismo prompt de 43,8K en caché da 39,6 ms/tok con la RAM a 77 °C y
  39,5 ms/tok a 58 °C; contexto corto 26,5–27,0 frío y 27,8 caliente. (El prompt "52K" quedó en 43,8K reales: no cruzó el umbral.)
- No es swap del proceso: memwatch da 0 fallos mayores y 0 VmSwap del servidor en la fase lenta.
- Hipótesis en prueba: `ttm.pages_limit` = 8.081.299 páginas (30,8 GiB, la mitad de la RAM) aunque `amdgpu.gttsize=65536`.
  Si la GTT del proceso cruza ese límite al crecer los buffers con el contexto, TTM expulsa BOs y cada envío los revalida.
  Prueba: queue-cliff.sh (cliff.py + logs/memwatch2.csv con gtt_used). Si se confirma, el arreglo es subir `ttm.pages_limit`
  (parámetro de arranque o sysfs como root): necesita al usuario.
- **Unión real de pools** (QSA_UNION, prompt de código de 38K): un tile de T tokens consecutivos lee 1,30 / 1,69 / 2,19 / 2,82 /
  3,57 / 4,44 veces los pools de un token para T = 2 / 4 / 8 / 16 / 32 / 64. Con T=4 el tráfico K/V por token baja 2,4×; con T=8, 3,7×.
  Implementado `GGML_VK_FA_SPARSE_TILE=T` (compactación por tile + GQA_TOK con máscara por fila; corte en el primer bloque de
  relleno). Corrección y microbench en queue-tile.sh.

### 07-dic 00:50–01:15 — microbench del prefill disperso (queue-thermal.sh, queue-tile*.sh)
FA de un ubatch (n=512, hs 256, 2 KV, GQA 8, pista 2.051), µs por capa:

| KV | denso | disperso T=1 | T=2 (cm1 16 filas) | T=4 (cm1 32 filas) |
|---:|---:|---:|---:|---:|
| 8.192 | 12.900 | 19.000 | 12.500 | 18.100 |
| 16.384 | 25.600 | 20.200 | 14.300 | 19.800 |
| 32.768 | 50.100 | 21.300 | 16.000 | 21.400 |
| 49.152 | 74.400 | 22.100 | 16.700 | 22.400 |

- El disperso por token (T=1) cuesta ~19–22 ms casi fijos: recoge 2.051 filas K/V por token (~2,1 GB por capa y ubatch).
- T=2 (unión de 2 tokens, `GGML_VK_FA_SPARSE_TILE=2`) baja un 25–30 % más. T=4 pide 32 filas: cm1 con block_rows doble
  es más lento y anula la ganancia. T=8 cae en la ruta flip, que no recoge índices: no se activa.
- Cruce con el denso: ~13K para T=1, ~8K para T=2. Config spf2 = `GGML_VK_FA_SPARSE_PREFILL=8192` + `GGML_VK_FA_SPARSE_TILE=2`.
- Corrección: test-backend-ops FLASH_ATTN_EXT 6033/6033 con T=2/4/8 y con máscara QSA (OV 0,8).

### 07-dic 00:59–01:10 — el "umbral de 49K" no existe (cliff.py, logs/queue-cliff.out)
Mismo servidor, prompts de 39,9K / 46,0K / 49,9K / 53,0K reales: decode 32,9 / 36,0 / 36,9 / 36,5 ms/tok. Sin salto.
El prompt de 53K es el mismo que el de decprof3 (seed 62900), que fue lento: es el **estado lento aleatorio**.
GTT 27,1–28,9 GiB, bajo el límite TTM (30,8 GiB): descartado.
- Pista: kcompactd0 lleva 38 min de CPU desde el arranque; pgmigrate_success = 1.619 millones de páginas (~6 TB copiados);
  compact_stall 710K. La compactación de memoria en segundo plano copia páginas y roba ancho de banda a la GPU.
  En el bench, las fases lentas de t2 empiezan con ráfagas de 10K–30K fallos mayores (lectura perezosa del PLE).
  Prueba: queue-slow.sh con logs/memwatch3.csv (pgmigrate, compact_migrate_scanned, ticks de kcompactd y kswapd).
  Si se confirma: `vm.compaction_proactiveness=0` y/o menos presión de caché (root: lo decide el usuario).

### 07-dic 01:24–02:13 — A/B spf2 frente a dd3k (queue-spf2.sh, logs/queue-spf2.out)
spf2 = dd3k + `GGML_VK_FA_SPARSE_PREFILL=8192` + `GGML_VK_FA_SPARSE_TILE=2`. Greedy IGUAL 4/4 (logs/eq-spf2.json).
El estado lento contaminó muchas fases (marcadas con *): decode de 48K a 17–27 en vez de 33–36.

| | spf2 r1 / r2 | dd3k r1 / r2 | cambio (fases sanas) |
|---|---:|---:|---:|
| pp 16K frío | 402,3 / 392,2 | 404,8 / 395,9 | −0,9 % (ruido) |
| 32K t1 pp | 330,5 / 325,5 | 313,3 / 306,9 | **+6 %** |
| 32K t2 pp incremental | 290,7 / 265,2* | 248,4 / 157,9* | **+17 %** |
| 48K t1 pp | 320,2 / 216,0* | 252,4* / 196,0* | +10 % frente a dd3k sano (290) |
| 48K t2 pp | 193,6* / 188,8* | 224,1 / 145,7* | spf r1 sano: 274 frente a 224 (+22 %) |
| dec_short | 30,58 / 30,21 | 30,50 / 30,31 | igual |

- **ACEPTADO** como best agéntico: `q4-dd3k-spf2`. Frente a spf (T=1): pp 16K sin pérdida (402 frente a 384), 32K t1 +3 %.
- **Estado lento** (sin resolver): episodios de minutos en los que todo el grafo va ~2× más lento con relojes normales,
  busy 95 % y potencia 37 W en vez de 50. Descartado: térmico (RAM), umbral de posición, límite TTM, swap del proceso,
  expulsión de VRAM (memwatch4: VRAM del servidor fija en ~100 MB), compactación (sin correlación) y otro cliente de GPU
  (gpuwatch.log: solo bitwarden-app, ~1 ms/s). Cada vez más frecuente durante la noche. Pendiente con el usuario: probar con
  `vm.compaction_proactiveness=0`, sin chrome/bitwarden y sin los servicios de fondo (orbit/osqueryd, contenedores), y tras reiniciar.

### 07-dic 02:49–03:02 — **el estado lento es la RAM a 80 °C** (heat.py, logs/queue-heat.out)
Decode corto greedy (misma salida y aceptación, 99/117) entre prefills de 16K que calientan la RAM, y luego en reposo:

| RAM (spd5118, máx.) | 59,8 | 67 | 72 | 75,5 | 78,0 | 79,5 | **80,2** | 79,8 | 79,0 | reposo 73,8 | 62,2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| decode (tok/s) | 36,6 | 38,0 | 36,9 | 37,6 | 37,8 | 37,1 | **23,0** | 20,8 | 21,7 | 37,9 | 37,2 |
| prefill 16K previo | | 392 | 398 | 397 | 399 | 396 | 376 | **309** | 296–303 | | |

- **Estrangulamiento térmico de la DDR5**: al llegar a ~80 °C el ancho de banda cae ~40 % (decode −42 %, prefill −25 %), con
  histéresis: sigue lento a 79 °C y se libera al bajar (a 73,8 °C ya va normal). Relojes de GPU y memoria sin cambios: es el
  controlador de memoria. thermal.py dio negativo porque no pasó de 77,8 °C.
- Explica todo el "estado lento aleatorio" y el "umbral de 49K": el bench encadena ~4–5 min de carga (16K, 32K, 48K) y la RAM
  cruza 80 °C hacia el 48K. En una sesión agéntica larga pasa lo mismo: **hasta −40 % de velocidad sostenida**.
- La RAM tarda ~2–3 min de carga continua en pasar de 60 a 80 °C, y ~30 s de reposo en bajar de 79 a 74 °C.
- Arreglos (necesitan al usuario): ventilador al máximo durante la carga (`/sys/devices/platform/qc71_laptop/hwmon/hwmon11/pwm1_enable`
  = 1 y `pwm1` = 255, root; ahora va en automático a PWM 130/255, ~4.000 rpm), base refrigerada, o menos tráfico de memoria
  (el prefill disperso ya lo reduce). Método: los A/B deben enfriar a < 60 °C antes de cada fase larga (COOL_C) y marcar las
  fases con la RAM ≥ 79 °C como contaminadas.
- Corrige lo anotado arriba: las fases "lentas" de los A/B de spf/spf2 y de idxrows (rondas 3–4, RAM a 80 °C) son térmicas.

### 07-dic 02:45–04:10 — indexer QSA de decode: por filas + vec (queue-livec.sh, queue-idx2.sh)
- `ggml_lightning_indexer_rows` (op nuevo, src[4] = filas): el indexer lee cada clave agrupada en su fila de la caché, sin el
  GET_ROWS de todos los pools a f32 (CPU de referencia + Vulkan). `LLAMA_QSA_INDEXER_ROWS=1` lo usa en qwen4exp.
- `lightning_indexer_vec.comp`: para ≤ 4 tokens y ≤ 8 cabezas, un hilo por clave (fila en registros, q en compartida, sin barrera
  por cabeza); mismas sumas que el kernel de mosaico. Por defecto en la build; `GGML_VK_LI_VEC_DISABLE=1` vuelve al de mosaico.
- Corrección: test-backend-ops LIGHTNING_INDEXER 277/277 (casos nuevos: filas f16/f32 con n=1/3/8/512, vec con n=1..4 y 4/8
  cabezas). Greedy IGUAL 4/4.
- Microbench (12.288 pools, 3 tokens): gather 152 µs + indexer 245 µs = 397 µs → indexer por filas vec 97 µs (−300 µs por capa).
- A/B greedy en servidor (cliff.py, RAM < 60 °C antes de cada prompt, 2 rondas, ms por paso de verificación con pasos reales):

| ms/paso | mosaico (livecoff) | vec | vec + filas |
|---|---:|---:|---:|
| 40K | 80,8* / 82,3 | 79,6* / 81,0 | **77,0* / 78,7** |
| 53K | 81,5* / 83,1 | 80,7* / 82,3 | **77,8* / 79,6** |
| corto | 72,4 / 73,2 | 71,5 / 72,9 | 72,2 / 72,6 |

  (* ronda 1 con la fórmula aproximada de pasos). **ACEPTADO: −4,4 % por paso a 40–53K**, igual en corto.
- Nota de medida: en greedy la aceptación aún varía entre ejecuciones (0,60–0,71 con el mismo prompt): hay algún no
  determinismo en el objetivo a contexto largo. Por eso se compara ms por paso, no tok/s.
- Candidato combinado `q4-dd3k-spf2-idx` (spf2 + filas; vec va en la build). Calificación en queue-qual-idx.sh con
  `COOL_PHASE_C=60` (bench_llama enfría la RAM antes de cada fase larga y guarda `ram_<fase>`).

### 07-dic 04:11–05:15 — calificación de spf2-idx (queue-qual-idx.sh, logs/queue-qual-idx.out)
`q4-dd3k-spf2-idx` frente al best anterior (dd3k con el indexer de mosaico = livecoff), 2 rondas intercaladas,
`COOL_PHASE_C=60` (RAM ≤ 60 °C al empezar cada fase; ninguna fase estrangulada). Greedy IGUAL 4/4.

| | spf2-idx r1 / r2 | best anterior r1 / r2 | cambio |
|---|---:|---:|---:|
| dec_short | 29,73 / 29,78 | 29,60 / 29,41 | igual |
| pp 16K frío | 389,5 / 390,0 | 392,4 / 391,1 | −0,6 % |
| 32K t1 pp | 324,5 / 323,9 | 307,9 / 301,0 | **+6,6 %** |
| 32K t2 pp incremental | 274,0 / 281,2 | 239,8 / 235,7 | **+16,8 %** |
| 48K t1 pp | 315,7 / 313,8 | 284,9 / 284,7 | **+10,5 %** |
| 48K t2 pp incremental | 266,0 / 265,5 | 214,6 / 211,6 | **+24,6 %** |
| 48K t2 TTFT | 12,9 / 12,9 s | 16,0 / 16,2 s | **−20 %** |
| decode de código 48K t1 | 35,0 / 35,1 | 35,2 / 34,0 | igual (la aceptación domina) |
| memoria | 31,0 GiB | 31,0 GiB | |

- **CALIFICADO: best agéntico = `q4-dd3k-spf2-idx`** (best-config.json). El −4,4 % por paso del decode a 40–53K no se ve en
  tok/s con muestreo: la aceptación varía ±10 % entre ejecuciones.
- Con la RAM fría el best anterior ya no tiene "umbral": 48K t2 da 212–215, no 143. Las cifras de antes de esta noche a 48K
  estaban estranguladas por temperatura.

### 07-dic 05:16–06:14 — ubatch 1024 / 2048 (queue-ub.sh, logs/queue-ub.out)
spf2-idx con `-b 2048 -ub N`, RAM ≤ 60 °C por fase. Greedy IGUAL 4/4 con ub2048.

| | ub512 (3 pasadas) | ub1024 | ub2048 r1 / r2 | ub2048 frente a ub512 |
|---|---:|---:|---:|---:|
| pp 16K frío | 389,4 | 410,9 | 413,7 / 410,9 | **+5,6 %** |
| 32K t1 pp | 323,7 | 364,2 | 380,7 / 377,0 | **+16,8 %** |
| 32K t2 pp | 278,1 | 306,8 | 326,2 / 327,5 | **+18,3 %** |
| 48K t1 pp | 314,4 | 352,6 | 369,3 / 366,4 | **+16,9 %** |
| 48K t2 pp / TTFT | 265,1 / 12,9 s | 295,1 / 11,6 s | 313,0 / 310,0 · 11,0 / 11,1 s | **+17,9 %** |
| dec_short | 29,5 | 29,9 | 29,8 / 29,5 | igual |
| memoria | 31,0 GiB | | 32,45 GiB | +1,45 |

- **ACEPTADO: best = `q4-spf2-idx-ub2048`.** Más tokens por experto en cada ubatch (MoE) y menos pasadas. La GTT llega a
  29,99 GB frente al límite TTM de 30,8 GiB (`ttm.pages_limit`): ub4096 no cabe sin subirlo (root).
- Frente al best de ayer (dd3k, ub512, FA densa; con la RAM fría): 48K t2 pp 213 → 311 (**+46 %**), TTFT 16,1 → 11,0 s
  (**−32 %**); 48K t1 285 → 368 (+29 %); 32K t2 238 → 327 (+37 %); pp 16K 392 → 412 (+5 %). Decode igual.

### 07-dic 06:15–07:05 — borrador de 3 tokens en el best (queue-nmax3.sh, logs/queue-nmax3.out)
`--spec-draft-n-max 3` (p_min 0,35) frente a 2, best ub2048, 2 rondas, RAM ≤ 60 °C por fase.

| | n_max 3 | n_max 2 | cambio |
|---|---:|---:|---:|
| decode de código (agente 32K/48K, t1+t2, 8 muestras) | 37,7 | 35,3 | **+6,7 %** |
| decode tras 16K (texto predecible) | 43,2 / 39,8 | 37,1 / 38,0 | **+10,7 %** |
| dec_short (prosa) | 28,37 / 28,38 | 29,55 / 29,71 | −4,2 % |
| prefill | igual | igual | |

- **ACEPTADO para el uso agéntico: best = `q4-best-nmax3`.** En prosa libre pierde un 4 % (la 3.ª posición casi no acierta).

## STATUS 07-dic 07:10 — fin de la noche
Best: `q4-best-nmax3` = dd3k + prefill disperso (KV ≥ 8192, tile 2) + indexer QSA por filas + indexer vec + `-ub 2048` +
borrador de 3 tokens. 32,45 GiB. Frente al best de ayer, medido con la RAM fría:

| métrica | ayer (dd3k) | ahora | cambio |
|---|---:|---:|---:|
| TTFT de 3,4K tokens sobre 47K en caché (48K t2) | 16,1 s | 10,7 s | −33 % |
| prefill incremental 48K | 213 | 320 | +50 % |
| prefill frío 46,7K (48K t1) | 285 | 372 | +31 % |
| prefill incremental 32K | 238 | 335 | +41 % |
| prefill 16K | 392 | 419 | +7 % |
| decode de código (agente) | ~35 | ~37,7 | +7 % |
| decode prosa | 29,6 | 28,4 | −4 % |

Pendiente con el usuario (root o decisión):
1. **RAM a 80 °C → −40 % de velocidad** (estrangulamiento térmico de la DDR5, sección 02:49). `sudo ./fan.sh max` antes de
   sesiones largas (sin probar: necesita root) o base refrigerada. Es la palanca más grande que queda en uso sostenido.
2. `ttm.pages_limit` (30,8 GiB) limita el ubatch a 2048: subirlo permitiría probar ub4096.
3. Contenedores parados anoche: los gestiona el usuario (no rearrancar desde aquí).
4. Nada commiteado: cambios en llama.cpp (ggml-vulkan.cpp, flash_attn*.comp, lightning_indexer*.comp, ggml.c/h, ggml-cpu ops,
   qwen4exp.cpp, llama-memory-hybrid-idx, test-backend-ops) y en optim/. Para publicar hay que regenerar `patches/`.
Siguientes palancas: indexer vec con lecturas coalescentes (97 → ~40 µs/capa), FA de prefill con unión de 4 tokens sin el
block_rows doble de cm1, kernels de matmul de prefill (q8_0 a ~33 % del pico fp16), ops pequeñas de DeltaNet (~4 ms/paso).

### 07-dic 08:30 — el escaneo semanal de ClamAV contamina las fases tras las 03:00
`clamscan-weekly.timer` arranca `clamscan -ri /home /tmp` cada lunes a las 03:00 (nice 15, un núcleo al 100 %, ~4,5 h,
766 GB leídos, pico de 31,8 GB de RAM el 30-nov). Esta noche corrió desde las 03:00:23 hasta pasadas las 08:00.
- **Efecto medido: decode −3 %.** En el reposo de heat.py (logs/queue-heat.out) el decode pasa de 37,8 a 36,6 tok/s a las
  03:00:47, 24 s después del arranque. El best anterior (dd3k) da tras las 03:00 un 2–3 % menos que antes: prosa 30,4 → 29,5,
  pp 16K 400 → 391, pp frío 48K 290 → 285.
- Sin cambio de presión de memoria: memwatch4 da el mismo swap y 14–17 GiB libres antes y después de las 03:00. Causa probable
  (sin comprobar): CPU y GPU comparten el límite de potencia del APU.
- Los A/B siguen siendo válidos: rondas intercaladas, las dos ramas con el escaneo. La columna "ahora" del STATUS 07:10 se midió
  con el escaneo y "ayer" sin él: las mejoras reales son algo mayores. El estrangulamiento a 80 °C (02:53–02:58) es anterior.
- Método: antes de una cola de los lunes por la noche, comprobar `systemctl is-active clamscan-weekly.service` y pararlo o
  marcar las fases. El arreglo del servicio (override con exclusiones de pesos, CPUQuota, MemoryMax) lo lleva el usuario fuera
  del repo.

### 07-dic 08:14–08:17 — perfil por op del prefill del best (queue-ppprof48.sh, logs/ppprof-best-*.txt)
`q4-best-nmax3` con GGML_VK_PERF_LOGGER, ClamAV parado, RAM ≤ 60 °C por petición. `prof_prefill.py` acepta ahora un 3.er
argumento: tokens de prefill incremental sobre la caché (como el t2 del bench agéntico). Los documentos salen más cortos
que lo pedido (`document()` estima 1,25 tok/palabra): 13,9K y 37,9K reales.

| % del tiempo de GPU | frío 13,9K (427 tok/s) | frío 37,9K (389) | incremental +5,0K sobre 35,9K (333) |
|---|---:|---:|---:|
| FLASH_ATTN_EXT (disperso, tile 2) | 11,4 | 15,4 | **17,1** |
| LIGHTNING_INDEXER | 2,1 | 4,9 | **8,5** |
| TOP_K + TOP_K_MASK | ~0,4 | ~0,6 | ~2,5 |
| MUL_MAT q8_0 (densas) | ~27 | ~26 | ~26 |
| MUL_MAT_ID (expertos) | ~19 | ~17 | ~18 |
| GATED_DELTA_NET | 8,9 | 8,2 | 7,0 |
| glue HC / normas / MUL / GLU / CONCAT | ~15 | ~14 | ~13 |

- La atención (FA + indexer + top-k) pasa del 14 % a 14K al **28 % en el incremental a ~40K**, y sigue creciendo con el contexto.
  Es la parte que separa el incremental (333) del frío (389).
- FA: ~57 ms por capa y ubatch de 2.048, casi fijo con el contexto (recoge ~2.051 filas K/V por par de tokens).
- **Indexer de prefill: 28 ms por capa y ubatch a ~9,5K pools, ≈ 0,7 TFLOPS** (4 cabezas × 128). Las matmul q8_0 densas van a
  ~5,8 TFLOPS. Kernel escalar de mosaico (BK 64 claves × BT 8 tokens, sin coopmat): relee Q y K muchas veces.
- MUL_MAT q8_0 m=12288 k=2048 (`attn_qkv_gate`): ~5,8 TFLOPS con KHR_coopmat (~33 % del pico fp16 teórico de la 880M).
- Siguiente palanca: **indexer de prefill** (más tokens por mosaico o coopmat; objetivo 28 → ≤ 8 ms, −6 % del incremental a 40K,
  más a 64K). Después FA con unión de 4 tokens sin el block_rows doble de cm1. Las matmul genéricas quedan detrás.

### 07-dic 08:20–09:09 — indexer de prefill con la clave en registros (lightning_indexer_pp.comp, queue-lipp.sh)
Kernel nuevo para n_tokens > 4 y ≤ 8 cabezas: cada invocación guarda una clave (128 f16) en registros para 64 tokens; las
consultas de 4–8 tokens × todas las cabezas van en 8 KB de memoria compartida y se leen por difusión; 4 tokens a la vez
(sumas independientes, cada una en el orden de referencia). Mismas sumas que el kernel de mosaico. `GGML_VK_LI_PP_DISABLE=1`
vuelve al de mosaico.
- Microbench (QWEN4_IDX_PP, 4 cabezas, ubatch 2048, por filas f16): 4.096 pools 18,1 → 4,9 ms; 16.384 pools 73,1 → 19,6 ms
  (0,48 → 1,76 TFLOPS). Lo que más pesaba: 33,8 KB de memoria compartida por grupo (1 grupo por CU). Dos claves por
  invocación o 4 tokens sin reducir la memoria compartida fueron más lentos. test-backend-ops LIGHTNING_INDEXER OK.
- A/B en servidor, 2 rondas intercaladas, RAM ≤ 60 °C por fase, ClamAV parado:

| | lipp r1 / r2 | mosaico r1 / r2 | cambio |
|---|---:|---:|---:|
| 48K t2 pp incremental | 351,0 / 355,2 | 323,3 / 328,6 | **+8,3 %** |
| 48K t2 TTFT | 9,80 / 9,68 s | 10,64 / 10,47 s | **−8 %** |
| 32K t2 pp incremental | 357,0 / 361,1 | 337,5 / 341,8 | +5,7 % |
| 48K t1 pp | 394,9 / 397,9 | 376,1 / 380,9 | +4,7 % |
| 32K t1 pp | 401,7 / 405,7 | 389,7 / 392,5 | +3,2 % |
| pp 16K | 431,3 / 438,4 | 426,1 / 429,5 | +1,6 % |
| dec_short | 28,90 / 29,07 | 28,93 / 29,04 | igual |

- **Greedy: lipp = mosaico en los 4 prompts** (logs/eq-lipp.json frente a logs/eq-lippoff.json). Los dos difieren de
  logs/eq-ub2048.json porque esa referencia es de n_max 2: verificar 4 tokens en vez de 3 cambia el orden numérico (como
  mtp2 frente a mtp1, sección 06-dic). **La referencia greedy del best con n_max 3 es logs/eq-lippoff.json.** La subida a
  n_max 3 (06:15) se aceptó sin equivalencia propia.
- Agujas: una vez 0/3 (lipp r2, 48K): el modelo se negó ("I can't provide verbatim `// build-tag` comment lines"), igual que el
  06-dic con el kernel de mosaico. No es un fallo de recuperación.
- **ACEPTADO: best = `q4-best-lipp`.** Fuera de la publicación de hoy por decisión del usuario: va en el siguiente parche.

### 07-dic 09:13–09:49 — calificación de la publicación con los parches 0017–0018 (queue-publish2.sh)
`install.sh` en el checkout limpio aplica 18 parches sobre a274a39 (el best sin lipp). Greedy IGUAL 4/4 frente a
logs/eq-lippoff.json. Una sola ronda upstream / repo (el usuario pidió publicar ya; la 2.ª ronda se cortó). Las cifras del
repo cuadran con las 2 rondas del A/B lipp (control lippoff: 48K t2 323–329, aquí 327,6).

| | upstream | repo | cambio |
|---|---:|---:|---:|
| agente 32K t1 pp / t2 pp / TTFT / decode de código | 324 / 261 / 13,2 s / 19,4 | 394 / 344 / 10,0 s / 37,3 | +22 % / +32 % / −24 % / +92 % |
| agente 48K t1 pp / t2 pp / TTFT / decode de código | 301 / 235 / 14,6 s / 18,8 | 381 / 328 / 10,5 s / 39,5 | +27 % / +39 % / −28 % / +110 % |
| dec_short / dec tras 16K | 21,24 / 20,11 | 28,60 / 43,98 | +35 % / +119 % |
| pp 16K / pp 41K | 414,3 / 344,1 | 428,7 / 392,3 | +3 % / +14 % |
| memoria pico (GiB) | 41,94 | 34,94 | −7,0 |

- Agujas 3/3 en todo el repo; upstream 1/3 en el agente 32K por negativa del modelo.
- Incidencias: el checkout limpio tenía copias sin seguimiento de los ficheros de 81e59c9 y el `git pull` falló; la cola siguió
  con la build vieja (el `|| {}` tras el subshell anula `set -e`). Copias verificadas idénticas, borradas y cola corregida.

### 07-dic 19:18–20:30 — listas de expertos en la verificación MTP (MUL_MAT_ID de 2–4 tokens), parche 0020
Palanca #2 del techo: en la verificación de 4 tokens, cada experto repetido entre tokens se leía varias veces (por token)
o con columnas vacías (dedup). Ahora `mmv_id_compact.comp` (1 grupo de 64 hilos) agrupa los huecos (token, k) por experto
en listas de 1–4 huecos, y una dispatch indirecta por número de columnas c lanza el mat-vec con NUM_COLS = c solo sobre los
expertos con c huecos. Cada experto se lee una vez y ningún grupo calcula columnas vacías. Q4_K/Q5_K/Q6_K, f32 y q8_1.
Una compactación sirve a gate, up y down con los mismos ids (tabla de hasta 4 formas, anillo de 8 huecos de lista).
Mismo orden de suma que el pipeline por token: sin pérdida. `GGML_VK_DISABLE_MMV_ID_LIST=1` vuelve al camino anterior.

- **Bug de RADV:** un índice divergente (distinto por invocación) en un array de push constants (`p.gx[shape]`) leía
  valores falsos para shape ≥ 1. Todas las pruebas de test-backend-ops pasaban (un nodo por grafo = 1 forma) y el servidor
  daba basura (aceptación 0). Se aisló con conmutadores (NOCACHE, ONESHAPE, DUMMY0) y se corrigió con índices constantes.
- La primera cola (queue-list-fallida.out) se paró a mano; su ronda de control no vale.
- El usuario avisó de que unos tests de Rails de otra sesión pudieron competir por la CPU antes de las ~19:30. Las rondas
  r1/r2 del microbench cuadran a ±2–3 %, así que esta cola no se ve afectada. La medida informal de las 13:5x sí puede estarlo.
- test-backend-ops: 159/159 (perf como test, n=2..4, fusión, skip, offset) y 1302/1302 MUL_MAT_ID. Greedy IGUAL 4/4 frente a
  logs/eq-lippoff.json.
- Microbench (µs, media r1/r2; 3 capas con los mismos ids, solapamiento 3): q4_K gate/up 207 → 176 (−15 %), q5_K gate/up
  244 → 215 (−12 %), q5_K down 281 → 230 (−18 %), q6_K down 338 → 268 (−21 %). n=2 sin solapamiento: +3 % a +7 % (la
  compactación no se reparte entre nodos en el test).
- A/B en servidor, 2 rondas intercaladas (listoff = best lipp):

| | listoff r1 / r2 | list r1 / r2 | cambio |
|---|---:|---:|---:|
| dec_short (acept. 0,507 en todas) | 28,97 / 28,90 | 30,30 / 30,21 | **+4,6 %** |
| agente 32K t1 decode de código | 38,45 / 39,28 | 40,22 / 39,76 | +3 % |
| agente 32K t2 decode de código | 35,85 / 34,44 | 37,63 / 38,26 | **+7 %** |
| agente 48K t1 decode de código | 40,30 / — (48 tok) | 41,06 / 43,35 | +2 a +8 % |
| agente 48K t2 decode de código | 34,62 / 36,62 | 36,49 / 33,58 (64 tok) | ruido |
| dec tras 16K | 44,22 / 44,39 | 42,27 / 42,76 | −4 % (ver abajo) |
| pp 16K / 32K t1 / 48K t1 / 48K t2 | 433 / 403 / 395 / 351 | 432 / 402 / 395 / 351 | igual |

- El −4 % tras 16K es de la trayectoria muestreada (aceptación 1,0/0,97 frente a 0,861). Greedy en ese documento
  (eq_long.py, 128 tok): list 45,3 / 45,7 / 43,7 / 40,2 frente a listoff 43,5 / 39,6 / 43,3 / 43,3 / 41,8 / 43,3.
- **No determinismo previo en el prefill largo:** con temp 0 el primer token del documento de 16K cambia a veces ("Secret code…"
  frente a "1. …"). listoff 1/6 ejecuciones, list 3/4 (p ≈ 0,12, no significativo). El primer token sale del prefill, donde la
  lista no actúa; list-3 y listoff-5 dan el mismo texto alternativo carácter a carácter. La aceptación del draft varía con el
  mismo texto (listoff 0,97 / 0,861). Pendiente: buscar el origen (prefill disperso, indexer, atomics).
- **ACEPTADO: best = `q4-best-list`.** Commit de motor c51d47e30 (tests TEMP aparte en 196076eb2), parche 0020.

### 07-dic 20:40–21:50 — FA dispersa de prefill con unión de 4 tokens en el shader flip (parche 0021)
Palanca #3 del techo. La FA dispersa es el 17 % del prefill incremental a 40K y la limita el ancho de banda: el tile de 2
tokens lee 0,65 unidades de K/V por token, uno de 4 leería 0,42. En cm1, 4 tokens × 8 cabezas = 32 filas con block_rows doble
derrama registros y era más lento (sección 07-dic 00:50). Cambio: el shader flip (16 filas por subgrupo, K/V en LDS) recoge
ahora las posiciones seleccionadas (fa_kv_index ya lo hacía en la carga) y acepta filas token × cabeza (GQA_TOK): Q, máscara
por columna recogida, corte en el primer bloque de relleno, salida y split_k por fila. Un subgrupo por cada 16 filas: T=4 →
2 subgrupos, T=8 → 4. Sin bias ni ALiBi (el host lo exige).
- test-backend-ops FLASH_ATTN_EXT 6033/6033 con T=2/4/8 en flip, con y sin QWEN4_FA_OV=0.8.
- Microbench (FA de un ubatch de 512, hs 256, OV 0,8, ms por capa; control r1/r2):

| KV | T=2 cm1 | T=4 flip | T=8 flip | T=4 flip Bc 32 | T=2 flip |
|---:|---:|---:|---:|---:|---:|
| 16K | 14,25 / 14,27 | **11,47** | 11,95 | 21,20 | 22,91 |
| 32K | 15,93 / 15,94 | **13,26** | 13,81 | 22,79 | 25,14 |
| 48K | 16,68 / 16,61 | **14,15** | 14,99 | 23,95 | 26,36 |

- T=8 pierde frente a T=4: la unión de 8 tokens cuesta más cálculo del que ahorra en lecturas. Bc 32 (45 KB de LDS, 1 grupo
  por CU) y T=2 en flip (1 subgrupo por grupo) se quedan sin ondas para tapar la latencia de la recogida. Separar las regiones
  de LDS de K y V (27 → 23 KB) no cambió nada (11,44 frente a 11,47): revertido.
- Greedy: IGUAL 4/4 frente a logs/eq-lippoff.json (prompts cortos, no llegan al disperso) y el documento de 16K
  (eq_long.py) da 2/2 el texto de referencia de logs/eqlong-listoff-1.json, agujas 3/3.
- A/B en servidor, 2 rondas intercaladas (control = best list, T=2 en cm1):

| | list r1 / r2 | sflip r1 / r2 | cambio |
|---|---:|---:|---:|
| pp 16K | 435,3 / 434,4 | 443,0 / 443,9 | +2,0 % |
| 32K t1 pp frío | 404,9 / 404,0 | 413,6 / 414,1 | +2,3 % |
| 32K t2 pp incremental / TTFT | 359,2 / 360,5 · 9,57 / 9,54 s | 369,3 / 368,9 · 9,31 / 9,32 s | **+2,6 % / −2,6 %** |
| 48K t1 pp frío | 396,6 / 396,0 | 405,5 / 406,0 | +2,4 % |
| 48K t2 pp incremental / TTFT | 352,3 / 351,3 · 9,76 / 9,80 s | 359,4 / 357,4 · 9,57 / 9,63 s | +1,9 % / −1,9 % |
| dec_short | 30,33 / 30,33 | 30,31 / 30,39 | igual |

- Las dos rondas de sflip ganan a los dos controles en todas las fases de prefill. El decode no cambia (la ruta es solo N > 8).
  La ganancia (+2–3 %) es la esperada: 17 % de FA × 15–17 % más rápida.
- **ACEPTADO: best = `q4-best-sflip`.** Flip por defecto en la unión de tile (`GGML_VK_FA_SPARSE_FLIP_DISABLE=1` lo quita);
  serve.sh pasa a `GGML_VK_FA_SPARSE_TILE=4`.

### 07-dic 22:50–23:10 — palanca 4: matmul densa q8_0 del prefill (tile del shader int8 coopmat)
- Perfil de 14K (ppprof-best-16k): las matmul densas q8_0 son el 32 % del prefill, a 3–6 TFLOPS (techo WMMA int8 ≈ fp16 ≈ 17,8).
- Ruta actual (QWEN4_MM_TRACE): `matmul_q8_0_q8_1` del shader `mul_mmq_cm1.comp` (int8 coopmat, B cuantizada a q8_1),
  tile L 128x128 con 512 hilos (16 warps de 32x32). Es la mejor ruta del motor: f16 coopmat va 25 % más lento, sin coopmat
  30–40 % más lento; `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT` no cambia nada (queue-mm.sh).
- Barrido del tile L por env temporal (queue-mmtile.sh, 3 barridos, n=2048, 7/7 correctos en cada tile). TFLOPS:

| tile (hilos, BMxBN, warp) | 12288x2048 | 2048x4096 | 8192x2048 | 8192x256 | 260x8192 | 512x2048 | 2048x512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512, 128x128, 32x32 (actual) | 5,9 | 6,2 | 5,8 | 3,5 | 4,5 | 5,6 | 4,8 |
| 256, 128x128, 32x64 | 7,0 | 7,1 | 7,0 | 4,1 | 5,1 | 6,6 | 5,7 |
| **128, 64x64, 32x32 (tile M)** | **6,9–7,25** | **6,9** | **6,8–6,9** | **4,7** | **5,8** | **7,35** | **6,7–6,95** |
| 128, 64x128, 32x64 | 7,1 | 6,9 | 7,1 | 5,0 | 5,2 | 6,6 | 6,0 |
| 64, 32x64, 32x32 | 6,4 | 6,3 | 6,5 | 4,4 | 5,8 | 6,75 | 6,2 |
| 128, 128x128, 64x64 | 3,1 | 3,2 | 3,1 | 2,0 | 1,9 | 2,6 | 2,3 |
| 512, 256x128, 64x32 | 1,9 | 1,9 | 1,9 | 1,9 | 1,0 | 2,6 | 2,0 |

- Los tiles con warp de 64x64 o de 256 filas se hunden (registros/LDS). Gana el tile M que ya existe: grupos de 128 hilos,
  más grupos por CU. En 12 CU el tile grande deja pocos grupos y cada barrera para 16 ondas.
- Expertos (MUL_MAT_ID q4_K/q5_K/q6_K, 256 exp, 8 usados, n=2048): el tile M en el hueco L no cambia nada (±1 %): ya usan
  tiles pequeños por las pocas filas por experto (queue-mmsmall.sh).
- Cambio: en RDNA3 con ≤16 CU, las matmul densas int8 del shader cm1 (todos los tipos salvo q3_K, q6_K y nvfp4, que usan el tile _k) usan el tile M también en el hueco L.
  `GGML_VK_MMQ_LARGE_TILE=1` deja el tile grande. Sin cambio numérico esperado: cada salida suma los bloques de K en el
  mismo orden. Esperado en prefill: 32 % × ~22 % ≈ −7 % de tiempo.
- 23:10–23:53 (queue-mmq-ab.sh): test-backend-ops MUL_MAT 2897/2897. Greedy corto IGUAL 4/4 frente a eq-lippoff.
  A/B en servidor, 2 rondas intercaladas (control = mismo binario con `GGML_VK_MMQ_LARGE_TILE=1` = best sflip):

| | large r1 / r2 | small r1 / r2 | cambio |
|---|---:|---:|---:|
| pp 16K | 445,2 / 443,0 | 475,5 / 476,8 | **+7,2 %** |
| 32K t1 pp frío | 414,5 / 413,6 | 442,3 / 442,2 | **+6,8 %** |
| 32K t2 pp incremental / TTFT | 372,9 / 368,7 · 9,62 / 9,33 s | 391,2 / 391,9 · 8,79 / 8,78 s | **+5,5 % / −6 %** (r2, misma caché) |
| 48K t1 pp frío | 405,9 / 405,6 | 432,8 / 432,6 | **+6,7 %** |
| 48K t2 pp incremental / TTFT | 366,0 / 358,6 · 10,80 / 9,59 s | 381,4 / 379,8 · 9,02 / 9,06 s | **+4–6 % / −6 %** (r2) |
| dec_short | 30,21 / 30,41 | 30,24 / 30,30 | igual |

- r1 del control tuvo otra respuesta en t1 (caché 31881/46720 frente a 32396/47235): su t2 no es comparable; uso r2.
- Agujas: el control r2 dio 0/3 en agent_32768 t2 (respuesta de 209 tokens sin las agujas). Es el best actual, sin el
  cambio: fallo previo de la respuesta, no del tile. El candidato dio 3/3 en todas las fases.
- eq_long 16K: large = texto de referencia; small = la variante "1. Secret code…" que ya salió en listoff-5 y list-3
  (no determinismo previo). Repito 3+3 intercalado para separarlos (queue-mmq-eq.sh).
- 23:53–23:58 (queue-mmq-eq.sh): eq_long 16K, 4 por tile, intercalado. large: referencia 3/4 (la otra, "1. 369QT59Z…" =
  list-4). small: referencia 3/4 (la otra, "1. Secret code…" = listoff-5). Misma tasa: es el no determinismo previo del
  prefill, no el tile. Agujas 3/3 en las 8. Split-k no cambia con n=1604–2048 en ninguna forma (ggml_vk_guess_split_k).
- **ACEPTADO: best = `q4-best-mmqsmall`** (sin env nueva: es el comportamiento por defecto en RDNA3 con ≤16 CU).
  Prefill +6–7 % en frío, +5–6 % incremental, TTFT −6 %, decode igual.
- Siguiente dentro de la palanca 4: el shader int8 sigue al ~40 % del techo WMMA. Pendiente de mirar: BK_STEP, carga de A
  de q8_0 con lecturas de 16 bits (bloques de 34 B sin alinear) y el reescalado por bloque de 32 en VALU.

### 08-dic 00:15–00:20 — tile int8 de los expertos (MUL_MAT_ID, queue-mmidtile.sh) — RECHAZADO
- Los expertos ya corren con el tile M (64x64, 128 hilos): `matmul_id_subgroup_q4_k_q8_1_1 (wg 64 x 64)`.
- Barrido de 8 tiles por env temporal (QWEN4_MMQID_TILE, todos los huecos), 4/4 correctos: ninguno mejora al actual.
  q4_K gate/up 7,82–7,88 ms (4,4 TFLOPS) en el actual; 64x32 8,55, 128x32 8,48, 32x32 9,46, 128x64 9,14, 128x128 9,11,
  32x64 8,65, 128x64 warp 64x32 8,05. q6_K down 10,0 ms (3,45 TFLOPS); el resto 10,3–12,3.
- Los expertos van a 3,4–4,4 TFLOPS frente a ~7 de la densa q8_0 con el mismo tile. Diferencias: la decuantización de
  los K-quants (escalas de 6 bits y mínimos), BK_STEP 2 en vez de 4 y la recogida de filas por experto.

### 08-dic 00:21–00:23 — BK_STEP del shader int8 (queue-bkstep.sh) — RECHAZADO
- Densa BK_STEP 2 (en vez de 4, menos LDS): 12288x2048 14,8 → 15,4 ms, 2048x4096 4,95 → 5,1, 2048x512 0,64 → 0,65:
  −3–4 %. Expertos BK_STEP 4 (en vez de 2): q4_K igual, q6_K 10,0 → 11,4 ms (−14 %). Revertido.

### 08-dic 00:20–00:27 — GDN de prefill (9–10 % del prefill, 12,3 ms por capa y ubatch de 2048) — RECHAZADO
- La versión por bloques con coopmat necesita bf16; RADV en el 880M da `bf16: 0`, así que solo existe el escaneo. El
  umbral de 4096 tokens (QWEN4_GDN_CM_MIN) no cambia nada aquí.
- Escaneo: subgrupo 32/64 y 2–16 carriles por columna (QWEN4_GDN_SG/LANES): a 2048 tokens todo da 12,3 ms (ruido en
  n=512). Precarga del token siguiente en registros (bit-exacta, 98/98 tests): 12,3–14,8 ms, sin ganancia. Revertido.
- Lectura: ~6 µs por token y no depende de la forma ni de la latencia de carga. Está en el trabajo VALU del bucle
  secuencial (0,5 TFLOPS fp32). Sin bf16, la versión por bloques necesitaría fp16 (riesgo de rango) o fp32 sin coopmat.

### 08-dic 00:28–01:17 — pesos del router en el epílogo de la MUL_MAT_ID int8 de prefill (parche 0023)
- Perfil con forma por op (QWEN4_PERF_SHAPES, logs/ppprof-shapes-16k.txt, 470 tok/s): `MUL f32[2048,8,T]
  ffn_moe_weighted` es el 3,4 % del prefill (3,5 ms por capa). Escribe y vuelve a leer 128 MB por capa.
- Cambio: MUL_MAT_ID + MUL por los pesos [1, n_used, T] en un solo op en la ruta matriz-matriz. El shader int8 coopmat1
  multiplica cada resultado por su peso antes de guardarlo (binding 5, push constant fuse_scale). Otros pipelines hacen
  el MUL en sitio después. Mismo producto f32 que el MUL aparte: bit-exacto. `GGML_VK_DISABLE_MMID_MUL_MMQ=1` lo apaga.
- test-backend-ops MUL_MAT_ID_FUSION 14/14, MUL_MAT_ID 1302/1302, formas Qwen4 2/2. Microbench down (n=2048):
  q5_K 6,67 → 5,45 ms, q6_K 6,76 → 5,68 ms (−18 %).
- Greedy corto IGUAL 4/4; eq_long 16K = texto de referencia, agujas 3/3.
- A/B en servidor (queue-mmidmul-ab.sh), 2 rondas intercaladas (control = mismo binario con la fusión apagada):

| | off r1 / r2 | on r1 / r2 | cambio |
|---|---:|---:|---:|
| pp 16K | 476,8 / 473,6 | 492,8 / 492,4 | **+3,7 %** |
| 32K t1 pp frío | 442,5 / 439,6 | 455,4 / 455,7 | +3,3 % |
| 32K t2 pp incremental / TTFT | 391,5 / 388,6 · 8,78 / 8,85 s | 403,2 / 401,6 · 8,53 / 8,56 s | **+3,2 % / −3 %** |
| 48K t1 pp frío | 434,0 / 431,1 | 438,1 / 446,6 | +2,3 % |
| 48K t2 pp incremental / TTFT | 380,0 / 375,8 · 9,05 / 9,16 s | 381,5 / 389,5 · 9,02 / 8,83 s | +2,0 % |
| dec_short | 30,31 / 30,32 | 30,31 / 30,40 | igual |

- El control r1 dio 0/3 agujas en agent_49152 t2 (respuesta de 84 tokens): otra vez el fallo previo, en el control.
- **ACEPTADO: best = `q4-best-mmidmul`** (sin env nueva, la fusión va por defecto). Commit local da5854574, parche 0023.

### 08-dic 01:18–01:21 — expertos: gate_up fusionado y coste de los K-quants (queue-mmidmerge.sh, queue-mmkq.sh) — RECHAZADO
- Gate y up tienen el mismo tipo por capa (q4_K en 0–23, q5_K en 24–40). Una MUL_MAT_ID m=1024 cuesta justo el doble que
  una m=512 (q4_K 15,3 frente a 7,75 ms; q5_K 16,4 frente a 8,37): fusionar gate_up no ahorra nada por sí solo.
- Densas m=4096 k=2048 (n=2048): q8_0 6,9 TFLOPS, q4_0 7,7–8,1, q4_K 5,9, q5_K 5,7, q6_K 6,4. m=2048 k=512: q8_0 6,9,
  q4_K/q5_K/q6_K 5,3–5,4. Los expertos van a 3,5–4,4: la decuantización K cuesta un 15–20 % y la ruta MUL_MAT_ID
  (tiles parciales por experto con ~64 tokens de media, recogida de filas de B) otro 25–35 %.
- 01:25–01:27: una pasada con tres reducciones independientes (q·S_new = q·gS + (q·k)δ; no bit-exacto, 98/98 tests):
  12,3–12,5 ms, sin ganancia. Diagnóstico con k/q fijos (resultado incorrecto): 10,8 ms (−12 %). El escaneo está
  limitado por el trabajo VALU (~80 operaciones por fila y token), no por latencia ni cargas. Revertido; GDN aparcado.

### 08-dic 01:30–02:23 — MUL_MAT de la puerta hc + DSV4_HC_PRE en el epílogo int8 (queue-hcpre*.sh) — RECHAZADO
- Idea: la matmul q8_0 m=8192 k=256 (`hc_gate`, escribe 64 MB) y DSV4_HC_PRE (lee 144 MB) son el 7 % del prefill frío.
  Variante HC_PRE de mul_mmq_cm1.comp: las filas de A de un tile son 16 filas de embedding × 4 corrientes, y el epílogo
  junta las 4 corrientes con subgroupShuffleXor (disposición RDNA3) y hace la cuenta exacta de DSV4_HC_PRE. graph_optimize
  pone el DSV4_HC_PRE justo detrás de su matmul (había un CPY de la caché en medio).
- Correcto: HC_GATE_PRE 5/5 (fusionado y sin fusión), DSV4_HC_PRE 6/6, MUL_MAT 2897/2897; greedy corto IGUAL 4/4.
- Microbench (n_embd 2048, T 2048): 1,99 → 1,89 ms (−5 %). En el grafo el par sin fusión cuesta 3,25 ms, pero el
  microbench solo 2,0: no se ve el tráfico que se quería ahorrar.
- A/B en servidor, 2 rondas: **más lento**. pp 16K 493,4 / 489,7 → 477,2 / 475,1 (−3 %); 32K frío 456 → 444;
  32K incremental 402 → 394; 48K frío 446 → 435. El epílogo (lecturas de x con paso, 4 exp por carril, la mitad de los
  carriles parados) cuesta más que los 64 MB que ahorra. Revertido; diff en logs/rejected-hcpre-fusion.diff.
- Agujas 0/3 en varios t2 de **ambos** brazos (control incluido): variación previa de la respuesta, no del cambio.

### 08-dic 02:25–02:28 — diagnóstico: coste de las cargas de A en la densa q8_0 (queue-mmdiag.sh)
- Sin cargas de A (resultado incorrecto): 12288x2048 14,87 → 12,5 ms (−16 %), 2048x4096 −15 %, 8192x2048 −17 %,
  hc 8192x256 −4 %, 260x8192 −10 %, 512x2048 / 2048x512 −12 %. Las cargas de A cuestan ~15 % de la densa: los bloques
  q8_0 de 34 B no están alineados y se leen a 16 bits. Recuperarlo pide reempaquetar q8_0 al cargar (d aparte, qs
  alineados) y otros shaders mat-vec para el decode: mucho trabajo para ≤ 2 % del prefill. Aparcado.

### 08-dic 02:24–02:40 — calificación: build limpio de a274a39 + parches 0001–0023 (queue-clean23.sh)
- `git am` de los 23 parches limpio; build con las opciones de install.sh en ~/Documentos/qwen4/llama.cpp-clean23.
- Greedy corto IGUAL 4/4 frente a eq-lippoff; eq_long 16K: la variante "1. Secret code…" (no determinismo previo), 3/3 agujas.
- Una ronda de bench: pp 16K 493,0 (dev 492,6); 32K frío 457,6, incremental 404,0 (TTFT 8,51 s); 48K frío 448,5,
  incremental 393,0 (TTFT 8,76 s); dec_short 30,32; agujas 3/3 en todas. El build limpio da lo mismo que el de desarrollo.

### 08-dic 02:40–02:43 — indexer vec de decode con las claves por memoria compartida (queue-livs.sh) — RECHAZADO
- Claves f16 en LDS por mitades (64 dims, cargas de 128 B contiguos por 16 carriles), mismas sumas: 277/277 tests.
  kv 12.288 (3 tokens, filas recogidas): 90 µs → 146 µs; con la media fila en registros, 139 µs. Más lento: con
  12.288 claves solo hay 96 grupos y las barreras pesan más que la coalescencia. La nota "97 → ~40 µs" no se cumple
  por esta vía. Revertido.

## STATUS 08-dic 02:45 — palanca 4 (matmul de prefill) y búsqueda de las siguientes

| métrica (bench_llama, mediana de 3, RAM < 60 °C) | best sflip (0021) | ahora (0023) | cambio |
|---|---:|---:|---:|
| prefill 16K | 444 | 493 | **+11 %** |
| 32K frío / incremental | 414 / 369 | 456 / 403 | +10 % / +9 % |
| TTFT 32K t2 (3,4K tokens sobre 32K) | 9,33 s | 8,55 s | −8 % |
| 48K frío / incremental | 406 / 359 | 445 / 390 | +10 % / +9 % |
| TTFT 48K t2 | 9,59 s | 8,8 s | −8 % |
| decode corto / código | 30,3 / ~41 | 30,3 / ~41 | igual |

- Aceptado: 0022 (tile medio int8 en el hueco grande, +7 %, publicado en PR #3) y 0023 (pesos del router en el epílogo de
  la MUL_MAT_ID int8, +3,7 %, commit local en la rama `router-weights` del repo qwen4, sin push).
- Calificado: build limpio de a274a39 + 0001–0023 igual que el de desarrollo (greedy y bench).
- Rechazado esta noche (todo en este PLAN): tile de expertos, BK_STEP, GDN (umbral coopmat, forma del escaneo, precarga,
  una pasada), gate_up fusionado, puerta hc + DSV4_HC_PRE (más lento), indexer vec por LDS (más lento).
- Dónde va el prefill ahora (16K frío): densas q8_0 ~26 % (6,9 TFLOPS, ~40 % del pico WMMA; las cargas de A son ~15 % de
  su tiempo), expertos ~21 % (3,5–4,4 TFLOPS: decuantización K +15–20 %, ruta MUL_MAT_ID +25–35 %), FA 10 % (23 % en el
  incremental largo), GDN 10 % (escaneo limitado por VALU), hc elementwise ~10 % (al ancho de banda).
- Palancas que quedan, por ganancia estimada / coste:
  1. ub 4096 (necesita subir ttm.pages_limit, root): menos pasadas por los pesos de expertos, ~+2–3 % prefill.
  2. Reempaquetar q8_0 al cargar (cargas de A alineadas): ≤ 2 % prefill, mucho trabajo (también los mat-vec de decode).
  3. GLU + cuantización q8_1 de la B de la down en un kernel: ~0,7 % prefill.
  4. CONCAT del estado conv dentro de CONT_SSM_CONV_SILU: ~1 % prefill, toca el camino de replay.
  5. Decode: bloque DeltaNet en menos despachos (~2,5 % decode, grande).

### 08-dic 02:45–03:04 — nodos por envío (GGML_VK_MAX_NODES_PER_SUBMIT, queue-nps.sh) — RECHAZADO
- 50 / 100 (por defecto) / 200 / 400 / 1000, control al principio y al final: dec_short 30,09–30,35, pp 16K 491,9–493,6,
  dec 16K 46,3–46,5 (41,1 en 400: muestreo). Sin efecto: la GPU no espera entre envíos. El decode lo marcan los
  ~1.300 ops pequeños del paso de verificación (8,6 ms/paso con logger) y las matmul al ancho de banda.

### 08-dic 03:05–04:28 — origen del "no determinismo" del primer token tras 16K (pendiente de lever 2)
- nd_probe.py: un servidor, N prefills del documento de 16K sin caché de prompt, 1 token con logprobs (top-3).
- Dentro de un servidor, las corridas 1–2 cambian y la 3–4 coinciden, en todas las variantes (sin graph_optimize, sin
  fusiones, sin envíos asíncronos, sin el pull de la caché GDN, sin lazy-mode, buffers a cero, sin MTP) **y también en
  upstream a274a39 sin parches**. Causa: los checkpoints de contexto y la caché de prompts en RAM del servidor
  (`--ctx-checkpoints`, `--cache-ram`) reutilizan estados aunque `cache_prompt` sea false. Con
  `LLAMA_ARG_CTX_CHECKPOINTS=0 LLAMA_ARG_CACHE_RAM=0`, cada servidor es determinista (4/4, 3/3).
- Entre procesos sigue cambiando (logprob de 'Secret' −0,07 … −0,92), también sin graph_optimize, sin ASLR y **en upstream
  a274a39 sin parches** (−0,65 / −0,45 / '1' arriba en 3 servidores). No lo introduce ningún parche nuestro.
- El orden de salida del top-k radix usa atomicAdd (no determinista); hacerlo determinista (scan por grupo, 534/534
  TOP_K, 6033/6033 FA) no cambia nada de lo anterior: revertido.
- Consecuencia para el método: las variantes de eq_long ("1. Secret code…", "1. 369QT59Z…") no son señal de un cambio;
  la equivalencia greedy fiable es la de prompts cortos (equiv_q4) o la comparación dentro del mismo proceso.

### 08-dic 04:29–04:43 — tile de expertos con el reparto real del router (queue-idtile-srv.sh) — RECHAZADO
- pp 16K en el servidor (control al principio y al final): 64x64 actual 490,6 / 490,6; 64x32 480,9; 128x32 472,5;
  32x64 483,5; 32x32 466,1. Con el reparto real también gana el tile actual (confirma el microbench uniforme).

### 08-dic 04:44–05:31 — SwiGLU de expertos dentro de la cuantización q8_1 de la down (queue-glummid*.sh) — RECHAZADO
- Variante SWIGLU de quantize_q8_1_x4 (lee gate y up, misma cuenta que swiglu.comp) y fusión GLU → MUL_MAT_ID (→ MUL).
  GLU_MMID 6/6 (fusionado y sin fusión), MUL_MAT_ID 1302/1302, MUL_MAT_ID_FUSION 14/14; greedy corto IGUAL 4/4.
- A/B en servidor, 2 rondas: pp 16K off 490,7 / 493,0, on 487,0 / 493,0; 32K frío 450,9 / 457,1 frente a 456,2 / 456,4;
  32K incremental 402,5 frente a 399,5 / 401,7; 48K igual (444–448 / 391–393). Dentro del ruido: no compensa.
  Revertido; diff en logs/rejected-glu-mmid-fusion.diff.

### 08-dic 05:32–05:34 — q8_0: la escala d solo en la invocación loadr 0 (queue-mmdload.sh) — RECHAZADO
- Carga condicional por carril de la escala: 7/7 correcto pero 12288x2048 14,9 → 20,0 ms (−35 %), todas las formas peor.
  La condición divergente rompe la carga agrupada. Revertido.

## STATUS 08-dic 05:35 — meseta de las palancas baratas

| métrica (bench_llama, mediana de 3) | inicio de la noche (0021) | ahora (0023) | cambio |
|---|---:|---:|---:|
| prefill 16K | 444 | 491–493 | **+11 %** |
| 32K frío / incremental | 414 / 369 | 456 / 402 | +10 % / +9 % |
| TTFT 32K t2 | 9,33 s | 8,55 s | −8 % |
| 48K frío / incremental | 406 / 359 | 446 / 391 | +10 % / +9 % |
| TTFT 48K t2 | 9,59 s | 8,76 s | −9 % |
| decode corto / código | 30,3 / ~41 | 30,3 / ~41 | igual |

- Meseta: las seis últimas palancas quedaron en ruido o peor (hc_pre fusionada, indexer por LDS, nodos por envío,
  tile de expertos con reparto real, SwiGLU en la cuantización, escala q8_0 condicional).
- Lo que limita ahora: densas q8_0 a 6,9 TFLOPS (las cargas no alineadas de A son ~15 %); expertos a 3,5–4,4 TFLOPS
  (decuantización K y tiles parciales por experto); FA dispersa 23 % del incremental largo (recogida); GDN 10 % (VALU del
  escaneo, sin bf16 no hay versión por bloques); ops hc al ancho de banda. Decode: matmul al ancho de banda y ~1.300 ops
  pequeños por paso de verificación.
- Palancas que quedan (todas grandes o con decisión del usuario):
  1. ub 4096: subir ttm.pages_limit (root). Estimado +2–3 % prefill.
  2. Reempaquetar q8_0 al cargar (A alineada): ≤ 2 % prefill; toca también los mat-vec de decode.
  3. Bloque DeltaNet de decode en menos despachos: ~2,5 % decode.
  4. Ventilador al máximo en sesiones largas (RAM a 80 °C = −40 %): la mayor en uso sostenido (root).
- Determinismo: dentro de un servidor el prefill es determinista si se apagan los checkpoints y la caché en RAM del
  servidor; entre procesos cambia también en upstream a274a39 sin parches (no es nuestro).

### 08-dic 08:55–09:51 — borrador de 4 y 5 tokens (queue-nmax45.sh, logs/queue-nmax45.out) — RECHAZADO
n_max 3 / 4 / 5 sobre el best (0023), p_min 0,35 desde la 2.ª posición, 2 rondas intercaladas (n3 al principio y al final).

| | n3 (r1 / r2) | n4 | n5 |
|---|---:|---:|---:|
| dec_short | 30,37 / 30,19 | 23,68 / 23,66 (−22 %) | 26,89 / 26,86 (−11 %) |
| dec tras 16K | 46,4 / 47,1 | 44,0 / 39,4 (−9 %) | 38,7 / 39,0 (−17 %) |
| decode de código (agente 32K/48K, t1+t2, media de 8) | 39,2 | 36,6 (−7 %) | 33,3 (−15 %) |
| prefill | igual | igual | igual |

- Pierde en todo. Con 5–6 tokens la verificación sale de las listas de expertos (0020) y de la dedup, que solo cubren
  2–4 tokens: cada experto compartido se lee varias veces. Además se paga un paso más del borrador (~3,2 ms).
- La aceptación media por token propuesto baja (código t1 0,85–0,89 → 0,78–0,83 con n4): la 4.ª posición acierta poco.
- Para juzgarlo bien habría que extender las listas a 5–6 tokens. Con esta aceptación no parece que compense. Aparcado.

### 08-dic 10:05–11:20 — palanca #3: borrador más barato (sptime.py, queue-ccu.sh) — RECHAZADO
- **Reloj por fase del servidor** (`LLAMA_SERVER_TIMINGS=1`, temporizadores TEMP en update_slots, `sptime.py`; código, prosa
  y tras 16K). Paso de ~80 ms en código: verificación 64,3 ms (80 %), borrador 10,2 ms (3 pasos de ~3,4), catch-up 3,6 ms,
  muestreo 1,1 ms. No hay sobrecoste de CPU oculto: el paso lo marca la GPU. El paso del borrador (perfil decprof4):
  LM head d2t 64K 1,31 ms al ancho de banda + capa MTP ~1,4 ms al ancho de banda + ~0,5 ms de ops pequeñas.
  Ideal por bytes ≈ 2,7–2,8 ms por paso, no 2,1 como estimé.
- **Catch-up dentro del primer paso del borrador** (common/speculative.cpp, `LLAMA_MTP_CATCHUP_SPLIT=1` lo apaga): un lote
  pequeño de una secuencia no se decodifica en process(); sus filas aceptadas (copia en host) van en el grafo del primer paso.
  Correcto: equivalencia con el cambio apagado 4/4 IGUAL frente a lippoff; con el cambio, determinista 4/4 frente a sí mismo
  y 2/4 con el texto distinto tarde (car. 260 y 709): otros borradores, otros lotes de verificación (ya visto con hnorm/CodeMTP).
- Sonda: catch-up 3,5 → 0,45 ms, primer paso +1,1 ms. Pero la sonda sincroniza tras el catch-up y exagera la ganancia.
- A/B en servidor, 2 rondas intercaladas, ms por paso de verificación por tarea (no depende de la aceptación):
  off 77,5 / 78,7 / 76,3 / 83,4 / 84,2 / 84,2 / 85,7; on 77,6 / 77,2 / 75,3 / 84,4 / 84,2 / 84,7 / 85,9. Diferencia
  −0,1 ms (ruido ±1). Sin el sync, el catch-up antiguo ya se solapa con el muestreo en CPU. tok/s: ruido de trayectoria.
- Agujas 0/3 y 1/3 en algunas t3, con y sin el cambio: negativas del modelo ("I cannot fulfill this request"), no fallos.
- d2t más pequeño (32K): ya rechazado el 05-dic (aceptación 0,725 → 0,635). Lo que queda (fusiones de ops pequeñas en el
  grafo MTP) da ≤ ~1,5 ms por paso (≤ 2 %) con mucho trabajo. Palanca cerrada.
- Revertido; diff en logs/rejected-mtp-catchup-merge.diff (incluye los temporizadores del servidor).

## 08-dic 12:03–12:45 — palanca #4a: unión del tile disperso en la verificación MTP — ADOPTADO

- Cambio: `GGML_VK_FA_SPARSE_VERIFY=1` usa la unión del tile (flip cm1) también para 2–8 tokens.
  Splits de split_k con bloques intercalados (la unión llena solo la cabeza de la lista).
  Compactación: cargas de hasta 8 filas sin cortocircuito, conteo desenrollado ×4, ballots en LDS.
- Microbench FA (4 tok): 16K 202→140 µs, 41K 210→167 µs.
- Servidor, ms por paso de verificación (ronda 2): 32K 82.28→81.90, 48K 83.66→83.26, t2 83.37→82.56 / 84.89→84.79.
  Ganancia ~0,4 ms/paso (~0,5 %). Prompt corto sin cambio (no usa la ruta dispersa).
- Prefill sin cambio: pp16K 490.9–493.2 vs 492.6–494.5; 32K 456–458; 48K 448–450.
- Equivalencia: 4/4 prompts cortos iguales; eq_long 16K texto idéntico, needles 3/3.
- best-config.json → q4-best-fav.

## 08-dic 12:50–13:35 — palanca #4b: fila rep del pool rotada + indexer de 16 lanes — ADOPTADO

- Causa: la clave agrupada de cada pool vive en la fila del último miembro. Las filas son de 512 B, así que
  las lecturas del indexer van a paso fijo de 2 KB y caen en el mismo canal de DRAM.
  Microbench (6912 claves, 4 tok): filas aleatorias 56 µs, filas reales 120 µs.
- Cambio 1 (`LLAMA_QSA_REP_ROTATE=1`, src/llama-memory-hybrid-idx.cpp): la clave del pool pi va al miembro
  pi % kpool. El valor no cambia. Microbench: 120 → 59 µs.
- Cambio 2 (`GGML_VK_LI_CL=2`, lightning_indexer_cl.comp): 16 lanes leen cada clave juntas, butterfly
  de 15 shuffles, para 2–4 tokens y ≤4 cabezas. Microbench: 59 → 55 µs. test-backend-ops 277/277 OK.
- Servidor, ms por paso de verificación (ronda 2): 32K 82.42→81.68, t2 82.86→81.43, 48K 83.05→82.23.
  Ganancia ~0,8 ms/paso (~1 %). Prompt corto sin cambio.
- Prefill sin cambio: pp16K 492–495, 32K 457–460, 48K 448–451.
- Equivalencia: 4/4 prompts cortos iguales; eq_long 16K texto idéntico al control, needles 3/3.
- Mejora posible: claves agrupadas en un tensor contiguo (~20 µs/capa). Cambio mayor en la caché.

## 08-dic 18:00–19:31 — palanca #1 del plan externo: capa MTP solo KV sin salidas (queue-kvo.sh) — ADOPTADO

- Plan externo guardado en `PLAN-EXTERNO-2026-12-08.md` (revisión: #1, #2/#3 y #9a+#9b valen; #5, #8 y #4 sobrestimados).
- Causa: `graph_mtp` calcula la capa entera (Q, indexer, top-k, FA, wo, FFN de 256 expertos, cabeza) y recorta filas
  al final. En el prefill del MTP (`n_outputs == 0`) solo importan las escrituras de K, V y la clave del indexer:
  169 ms por ubatch de 2048 (logs/decprof4-32k.txt:43) para nada.
- Cambio (`LLAMA_MTP_KV_ONLY=1`, src/models/qwen4exp.cpp): con 0 salidas, graph_mtp corta tras cpy_k/cpy_v y
  scatter_pooled. Mismos nodos de K/V que el camino completo. `build_inp_kpool(select = false)` no crea las 4 entradas
  de selección y set_input_kpool las salta (llama-memory-hybrid-idx.cpp).
- Dos fallos en el camino: (1) `inp_out_ids` sin consumidor no tiene buffer (assert en set_input): se crea tras el corte.
  (2) La máscara del pool (f16, −inf) sin consumidor: el asignador da su memoria a los tokens y set_input pisa los ids
  (GET_ROWS de token_embd con i01 = 0xFC010000). Por eso las entradas de selección no se crean en ese grafo.
- Equivalencia: 4/4 prompts cortos IGUAL; eq_long 16K texto IGUAL, agujas 3/3 (aceptación 1,00 frente a 0,97: el
  prefill entre procesos no es determinista, ver 08-dic 03:05).
- A/B en servidor, 2 rondas intercaladas (rot / kvo / kvo / rot):

| | best (rot) | kvo | cambio |
|---|---:|---:|---:|
| pp 16K | 499,6 / 500,7 | 511,4 / 513,0 | **+2,4 %** |
| 32K t1 / t2 | 464,4–464,5 / 409,0–412,3 | 477,3–477,6 / 426,4–433,9 | **+2,8 % / +4,3 %** |
| 48K t1 / t2 | 455,7–456,0 / 401,2–404,0 | 469,4–470,4 / 416,6–417,3 | **+3,1 % / +3,5 %** |
| TTFT 48K t2 | 8.573 / 8.516 ms | 8.243 / 8.259 ms | −3,4 % |
| dec_short | 30,59 / 30,52 | 31,04 / 31,01 | +1,5 % |
| dec tras 16K | 47,3 / 47,6 | 48,0 / 48,0 | +1,2 % |

- Decode de código: ruido de trayectoria (41–45 en los dos). La ganancia de decode viene del catch-up más barato.
- best-config.json → q4-best-kvo. Diff en logs/kvo-only.diff (sin commit en qwen4-opt).

## 08-dic 19:35–20:15 — palanca #2: conv de la PLE como SSM_CONV dilatada (queue-plec.sh) — PENDIENTE (no equivalente)

- Cambio (`LLAMA_PLE_CONV_SSM=1`): `ggml_ssm_conv_dilated` (op param de dilatación en SSM_CONV; CPU, Vulkan y 18 tests
  nuevos, 93/93 OK frente a CPU). La PLE pasa de IM2COL f32[4,2048,8192] + MUL_MAT f16 k=4 + CONT del permute a una
  SSM_CONV+SILU fusionada que lee la entrada una vez.
- A/B 2 rondas (kvo / plec / plec / kvo): pp16K 513,4–513,5 → 523,6–525,7 (+2,2 %); 32K t1 477,7–478,3 → 488,1–488,3
  (+2,1 %); 48K t1 470,4–470,9 → 481,3–481,4 (+2,3 %); TTFT 48K t2 8.247 → 8.110 ms (−1,7 %). Decode igual.
- **Equivalencia: 4/4 prompts cortos DIFIEREN** (carácter 38, 41, 112, 192). eq_long 16K igual. dec_short: aceptación
  0,507 → 0,462 (trayectoria distinta).
- Causa probable: la ruta vieja es un matmul f16 × f32 que redondea x a f16 (y en Vulkan probablemente acumula en f16);
  la nueva multiplica y suma en f32. Es más precisa, pero no da el mismo texto. Decisión del usuario.

### 08-dic 21:24–21:31 — KLD de la palanca #2 (PLE conv por SSM_CONV, f32) — ADOPTADA (08-dic 21:53, best-config = q4-best-plec)
Base f32 (GGML_VK_DISABLE_F16=1), wiki.test, 20 chunks, ctx 2048.
| métrica | ruido (base vs base) | vieja (im2col f16) | nueva (#2, f32) |
|---|---:|---:|---:|
| Mean KLD | 0.000000 | 0.018549 ± 0.000394 | 0.018512 ± 0.000396 |
| Median KLD | 0 | 0.006210 | 0.006061 |
| 99 % KLD | 0.00004 | 0.1996 | 0.2040 |
| PPL(Q)/PPL(base) | 1.0007 | 1.00222 | 1.00180 |
| Same top p | 100 % | 94.555 % | 94.497 % |
| RMS Δp | 0.001 % | 3.712 % | 3.745 % |
Conclusión: calidad igual (diferencias dentro de ±1σ). El KLD de 0.0185 viene del resto de rutas f16, no del conv del PLE. Decisión pendiente del usuario.

### 08-dic 21:31–21:51 — palancas #9a+#9b con tarea de copia (agent 32K --edit) — RECHAZADA #9b
Orden kvo / ng / ng / kvo. ng = kvo + MMV_ID_LIST_MAX_N=8 + spec ngram-mod,draft-mtp.
| métrica | kvo | ng |
|---|---:|---:|
| copy dec (768 tok) | 47.57 / 47.85 | 46.77 / 47.93 |
| acc copia | 0.986 / 0.988 | 0.874 / 0.882 |
| acc pos 4–7 (n-gram) | — | 0.18–0.22 |
| code dec t1 | 44.24 / 44.67 | 42.67 / 42.91 (−3.5 %) |
| pp t1 32K | 476.5 / 476.7 | 478.2 / 478.9 |
Conclusión: la MTP sola ya acepta 96–100 % en las 3 posiciones al copiar. El n-gram añade posiciones 4–7 con ~20 % de aceptación: no compensa y baja el decode de código. #9b rechazada. #9a se queda en el código (por defecto 4, sin efecto); solo serviría con lotes de verify >4 tokens (p. ej. MTP n_max 4).

### 08-dic 22:10–22:48 — palanca #3: CONCAT del estado conv no escrito (GGML_VK_CONV_CAT=1) — ADOPTADA (23:00, best-config = q4-best-cc)
Fusión en Vulkan (como upstream #33868): el CONCAT(ventana, x) de las capas GDN en prefill no se escribe; la conv fusionada
(CONT_SSM_CONV_SILU) lee ventana y x, y el guardado de la cola copia de ellas. Comprueba en memoria real que nada escribe
ventana ni x antes del último lector; si no, ruta normal. Solo con ≥ 64 tokens. test-backend-ops: 19 casos nuevos (grafo completo).
Equivalencia: 4/4 IGUAL, eq_long 16K IGUAL (bit a bit, como se esperaba).
| métrica | plec | cc |
|---|---:|---:|
| pp16K | 525.1 / 525.1 | 526.5 / 526.8 (+0.3 %) |
| 32K t1 | 486.5 / 488.9 | 490.0 / 489.6 (+0.4 %) |
| 48K t1 | 479.5 / 481.3 | 482.2 / 482.1 (+0.4 %) |
| dec_short | 31.06 / 30.86 | 30.75 / 30.90 (ruido) |
Conclusión: +0.3–0.4 % de prefill, constante (todas las cifras cc > todas las plec), salida idéntica. El plan externo
esperaba +1.3 %. Un needles 0/3 en una t2 de cc es el fallo de muestreo ya visto antes (salida corta, ~160 tok).

### 08-dic 22:55 — palanca #6 (atención dispersa desde los índices TOP_K): medida previa
Microbench FA dispersa (hs 256, GQA 8, 2048 tokens, QWEN4_FA_OV=0.8): 45.6 ms a 16K, 52.7 ms a 41K.
Compactación de la máscara (repetida ×5, temporal): 1.4 ms a 16K, 2.4 ms a 41K por capa y ubatch.
De los 7 ms que sube la FA de 16K a 41K, la compactación explica ~1 ms; el resto es el flip (gather K/V y lecturas de máscara).
Estimación de la #6: compactación + escritura de la máscara (168 MB) + lecturas de máscara en el flip ≈ 5–8 ms por capa a 41K
→ 10 capas ≈ 50–80 ms por ubatch de ~4.4 s ≈ +1–2 % de prefill a 41K, menos a 16–32K. El plan externo decía +2.5–4 %.

### 08-dic 23:20 — palanca #6: diseño (en curso, sin código aún)
Fusión en Vulkan tras GGML_VK_FA_SPARSE_LIST=1, grafo y CPU sin cambios, salida bit a bit idéntica:
- TOP_K_MASK diferido (como el CONCAT de la #3): no se escribe la máscara f16 [n_kv, T] (168 MB a 41K). Condiciones: keep = FILL 0,
  único lector = la FA (use count 1 vía el reshape), nada entre medias escribe top_k/score/pool_idxs/tail/keep.
- En la FA, si la ruta es sparse_flip (tile ≤ 4, nem2 = nem3 = 1, KV ≤ ~67K): shader nuevo fa_sparse_list.comp sustituye a la
  compactación. Por tile: bitmaps por fila en LDS (4 × KV/32 palabras) desde las picks (misma lógica que top_k_mask.comp:
  is_live, bloques, extra), unión ascendente → índices (mismo formato que compact, -1 de relleno, tope cap) y una máscara
  compacta f16 [tile][fila][cap] (0 / -inf) tras los índices en prealloc_y (~34 MB).
- flip: bit COMPACT_MASK_BIT (1<<25) en mask_n_head_log2 → lee data_m[kv_indices_base*GQA_TOK + (mytok - gqa_iq1*GQA_TOK)*split_kv + lin]
  en lugar de data_m[m_offset + mytok*KV + mcol].
- Si la FA no toma esa ruta: escribe la TOP_K_MASK en ese momento (ggml_vk_top_k_mask + sync) y sigue igual.
- Sincronización: el gancho de barreras mira también las fuentes de la TOP_K_MASK diferida (como en la #3) y marca su dst como escrito.
- Test: test-backend-ops con grafo completo TOP_K + TOP_K_MASK + FA dispersa; equivalencia greedy en servidor.

### 08-dic 23:00–23:52 — palanca #6: lista dispersa desde las picks (GGML_VK_FA_SPARSE_LIST=1, queue-sl.sh) — ADOPTADA (best-config = q4-best-sl, parche 0029)
Cambio frente al diseño: sin máscara compacta. Cada entrada de la lista lleva en los bits 27..30 las filas del tile que
la conservan; el flip da 0 / -inf con ese bit (SPARSE_ROWBITS_BIT, 1<<25 en mask_n_head_log2). Shader nuevo
flash_attn_sparse_list.comp (bitmaps por fila en LDS, unión ascendente, -1 de relleno, tope cap). Si la FA no toma la ruta
flip con tile ≤ 4, escribe la TOP_K_MASK antes. test-backend-ops: 5 casos de grafo completo (64/102/128/66 tokens,
KV 8192/10000/16384, picks solapadas y no), FLASH_ATTN_EXT 6038/6038, TOP_K_MASK 38/38. Un aborto "unaligned K/V" del
flip en el test era del test (tensores de índices de 8 B antes de K/V), no del motor.
Equivalencia: 4/4 IGUAL, eq_long 16K IGUAL (needles 3/3).

| (cc / sl, 2 rondas) | cc | sl |
|---|---:|---:|
| pp16K | 526.1 / 525.5 | 529.0 / 529.6 (+0.7 %) |
| 32K t1 | 488.5 / 488.6 | 494.5 / 494.2 (+1.2 %) |
| 32K t2 (+3.4K) | 434.1 / 435.3 | 443.5 / 441.2 (+1.6 %) |
| 48K t1 | 481.1 / 481.0 | 489.1 / 488.5 (+1.6 %) |
| 48K t2 (+3.4K) | 426.1 / 423.6 | 436.0 / 433.6 (+2.4 %) |
| dec_short | 31.03 / 30.89 | 30.92 / 30.84 (ruido) |
Todas las cifras sl > todas las cc. El plan externo esperaba +2.5–4 %; la estimación previa +1–2 %: se cumple la estimación.

### 08-dic 23:55 — palanca #10a (split-K de las mat-vec HC) — RECHAZADA sin código
El barrido de mat-vec del 06-dic (logs/mmvtune) ya mide las dos formas con 16 variantes: q8_0 m=260 k=8192 y m=8192 k=256
van a 28–30 µs con n=1..3 en todas (≈ 76–80 GB/s, techo ≈ 27.5 µs). wglarge/wgauto ganan ≤ 1 % en m=260; m=8192 k=256
pierde con wglarge (+100–270 %). No hay desequilibrio de ola que arreglar. En el modelo real van a ~33–35 µs por llamada:
la diferencia es el contexto (cachés frías, barreras), que el split-K no cambia.

### 09-dic 00:00 — palanca #10b (pre-bloque GDN de decode en un kernel) — RECHAZADA sin código
Perfil de decode con conteo de despachos (prof_decode.py, logs/decprof5-short.txt): verificación n=4 = 64,1 ms y 1948
despachos por grafo. Las ops del pre-bloque GDN (CONCAT 41×, CONT_SSM_CONV_SILU 29×, RMS_NORM_SCALE 60×, SIGMOID 30×,
SOFTPLUS_MUL 30×) suman ~0,85 ms por grafo con el logger, que serializa y las infla. Fusionarlas ahorraría ≤ 0,5–0,8 %
de decode: por debajo del ruido (~1 %). Lo grande sigue siendo matmul (~54 ms) y GATED_DELTA_NET (2,0 ms, 30 × 66 µs).

### 09-dic 00:10–00:45 — palanca #4 (GDN de prefill por bloques sin bf16) — RECHAZADA (rama qwen4-gdn-cmh)
Perfil de prefill frío 32K (logs/ppprof-sl-32k.txt): FA 13,3 %, MUL_MAT q8_0 12288 10,6 %, GDN 10,1 %, HC_POST 5,7 %,
m=260 5,0 %, DSV4_HC_PRE 3,8 %. La #5 del plan externo no aplica tal cual: hc_norm también lo lee DSV4_HC_PRE.
- RADV no tiene VK_EXT_cooperative_matrix_maintenance1 (sin operaciones por elemento ni reducciones de coopmat) ni bf16.
  Port de gated_delta_net_cm.comp (GGML_VK_GDN_CMH=1): operandos fp16 alto/bajo (3 productos, acumulador f32), las
  operaciones por elemento con las componentes del acumulador y una matriz de coordenadas, replay como escaneo sin tokens.
- Correcto: 79–82/98 tests, los fallos rozan el umbral (NMSE 1,0–1,9e-7 frente a 1e-7; ni escalar q ni partir por
  elemento lo cambia: es la precisión de la WMMA fp16 de RDNA3).
- Velocidad (QWEN4_GDN_PERF, 32 cabezas): 512 tokens 6,9 → 3,0 ms; 2048 tokens 12,5 → 11,6 ms (−7 %). ~17 µs por
  chunk de 16 tokens y grupo: fases secuenciales con 2–4 subgrupos activos y 5 barreras por chunk. Con ub 2048 ≈ +0,7 %
  de prefill y no bit-exacto: no compensa. Upstream ya dice que en RDNA3 el escaneo gana por debajo de ~4K tokens.

### 09-dic 00:55–01:05 — palanca 7a (resto de cada experto en un tile estrecho, GGML_VK_MMID_SPLIT) — RECHAZADA sin commit
count_experts escribía un segundo mapa con los restos de 1..R filas y un segundo despacho los calculaba con el tile s
(32x32) en lugar de un tile 64x64 casi vacío. Correcto (MUL_MAT_ID 1302/1302). Microbench de expertos (QWEN4_MM_ID=2,
2048 tokens, reparto aleatorio), µs q4_K gate/up, q5_K gate/up, q5_K down, q6_K down:
base 7757/8369/9436/9883 y 7747/8424/9562/9856; R=16 7935/8419/10122/10271; R=24 7811/8589/10289/10186;
R=32 7889/8562/10167/10272 y 7866/8408/10282/10300. Pierde siempre (+1–8 %): el tile 32x32 rinde mucho menos que el
tile parcial de 64x64 al que sustituye. El 25–35 % de la ruta MUL_MAT_ID no está en los tiles parciales.

### 09-dic 00:13–01:13 — palanca #9c: borrador de 4–5 tokens con umbral por posición (queue-pm.sh) — PARCIAL
`LLAMA_SPEC_P_MIN_POS="t0,t1,..."` (common/speculative.cpp, TEMP): umbral por posición del borrador. Con #9a
(GGML_VK_MMV_ID_LIST_MAX_N=8) la verificación de 5–6 tokens sigue en las listas de expertos.
pm4 = n_max 4, "0,0.35,0.35,0.7"; pm5 = n_max 5, "0,0.35,0.35,0.7,0.85". Orden sl / pm4 / pm5 / pm5 / pm4 / sl.

| | sl | pm4 | pm5 |
|---|---:|---:|---:|
| dec_short (prosa) | 31,15 / 30,65 | 28,36 / 28,33 (−8,6 %) | 27,96 / 28,00 (−9,9 %) |
| copia 32K / 48K | 47,7 / 47,6 y 46,6 / 47,4 | 50,5 / 50,1 y (28,8*) / 49,9 | 52,5 / 51,7 y 52,0 / 51,7 (+9,5 %) |
| código t1 32K / 48K | 40,0 / 44,2 y 40,5 / 44,3 | 42,1 / 42,8 y (24,4*) / 45,3 | 46,5 / 47,9 y 43,7 / 46,6 (+9,5 %) |
| código t2 (media 4) | 38,6 | — | 41,8 (+8 %) |
| pp16K / agente pp | igual | igual | igual |
(*) una t1/edit de pm4 con 98–111 tokens y agujas 0/3: fallo de muestreo ya visto (salida corta).
Aceptación por posición en copia (pm5): 1,0 / 0,99 / 0,97 / 0,86–0,91 / 0,61–0,64.
Lectura: agéntico +8–10 %, prosa −10 %. La prosa paga el 4.º paso del borrador casi siempre (sigue tras un 3.º
con p ≥ 0,35) y verifica 5 tokens. Siguiente: umbral aparte para seguir (`LLAMA_SPEC_P_CONT_POS`).

### 09-dic 01:13–02:13 — #9c bis: umbral para seguir (LLAMA_SPEC_P_CONT_POS, queue-pmc.sh)
`LLAMA_SPEC_P_CONT_POS="c0,c1,..."`: tras el token de la posición i, el borrador calcula la siguiente solo si p ≥ c_i.
c8 = pm5 + "0,0,0.8,0.8"; c6 = pm5 + "0,0,0.6,0.7". Orden sl / c8 / c6 / c6 / c8 / sl.

| | sl | c8 | c6 |
|---|---:|---:|---:|
| dec_short mediana | 30,97 / 30,96 | 28,63 / 28,74 | 30,25 / 30,14 |
| dec_short media de los 3 prompts | 29,73 / 29,67 | 28,44 / 28,47 | 30,12 / 30,00 (+1 %) |
| copia (media 4) | ~47,0 (una de 45,0) | 51,8 | 51,9 (+10 %) |
| código t1 (media) | 42,7 (7 valores de las dos colas) | 45,0 | 45,0 (+5 %) |
| código t2 (media) | 38,1 | 39,2 | 39,8 (+4 %) |
La prosa depende mucho de la trayectoria por prompt (prompt 3: sl 26,6 frente a c6 30,2; prompt 1: 31,0 frente a 28,2).
Una ronda sl tuvo una t1 de 71 tokens (fallo de muestreo conocido). Desempate: queue-pmc2.sh (equivalencia + prosa ×6).
- 02:14–02:27 desempate (queue-pmc2.sh): prosa ×6 prompts, sl 30,89 / 30,87 (media 29,90) frente a c6 28,34 / 28,29
  (media 28,67): **c6 pierde un 4 % en prosa**. Equivalencia greedy frente a sl: DIFIERE en los 4 prompts (car. 41–192),
  en empates plausibles ("Harrow Head" / "Harrow Light", negrita o no): otros lotes de verificación (5–6 tokens), otra
  numérica. No es basura.
- Siguiente: puerta por historia, `LLAMA_SPEC_DEEP_FROM=3 LLAMA_SPEC_DEEP_ACC=3`: posiciones 4–5 solo si la verificación
  anterior aceptó ≥ 3 tokens (modo copia/código). pm5d = c6 + puerta. queue-pmd.sh (prosa ×6 + agente + copia, ABBA).

### 09-dic 02:28–03:11 — #9c ter: puerta por historia (pm5d, DEEP_FROM 3, DEEP_ACC 3, queue-pmd.sh)
| (sl / pm5d, ABBA) | sl | pm5d |
|---|---:|---:|
| prosa ×6 (media) | 29,92 / 29,83 | 29,88 / 30,01 (igual) |
| copia (media 4) | 47,4 | 51,7 (+9 %) |
| código t1 (media 4) | 43,5 | 43,6 (igual) |
| código t2 (media) | 42,2 (3 valores) | 41,5 (ruido) |
La puerta devuelve la prosa y mantiene la copia; la ganancia en código de pm5/c6 desaparece (el código acepta ~0,8: la
verificación anterior acepta < 3 a menudo). Ruido de código t1 entre colas: sl 39,96–45,28 (sd ~2). Siguiente: DEEP_ACC 2.

### 09-dic 03:11–03:55 — #9c: DEEP_ACC 2 (pm5d2, queue-pmd2.sh) — ADOPTADA (best-config = q4-best-pm5d2, parche 0030)
| (sl / pm5d2, ABBA) | sl | pm5d2 |
|---|---:|---:|
| prosa ×6 (media) | 29,90 / 29,89 | 29,90 / 29,98 (igual) |
| copia (media 4) | 47,5 | 51,4 (+8 %) |
| código t1 (media 4) | 44,2 | 45,0 (+2 %) |
| código t2 (media 3) | 37,4 | 38,2 (+2 %) |
| pp16K / agente pp | igual | igual |
Config: n_max 5, P_MIN_POS 0/0,35/0,35/0,7/0,85, P_CONT_POS 0/0/0,6/0,7, DEEP_FROM 3, DEEP_ACC 2, MMV_ID_LIST_MAX_N 8.
Parche 0030 (common/speculative.cpp + listas de expertos hasta 8 tokens, antes TEMP efdcba624), commit 829297ac9.
Salida: la verificación de 5–6 tokens cambia el lote, así que el texto greedy difiere en empates (ver c6), como con
hnorm/CodeMTP. serve.sh lo activa por defecto (DRAFT_MAX 5).

### 09-dic 03:56–04:20 — calificación: build limpio de a274a39 + parches 0001–0030 (queue-clean30.sh)
- `git am` de los 30 parches limpio (worktree llama.cpp-clean23 reiniciado), build con las opciones de install.sh.
- Greedy corto IGUAL 4/4 frente al build de desarrollo con la misma config (pm5d2).
- eq_long 16K: el build de desarrollo es determinista consigo mismo (3/3 IGUAL); el limpio difiere desde el 1.er token.
  Es el no determinismo entre procesos ya documentado (08-dic 03:05, también en upstream sin parches), agujas 3/3.
  Las diferencias TEMP que no van en parches (QWEN4_MMQID_TILE, QWEN4_GDN_*, QWEN4_MM_TRACE, QWEN4_PERF_SHAPES,
  eval-callback) solo actúan con sus variables y no están en la config.
- Una ronda de bench del build limpio: dec_short 31,64; pp16K 529,5; copia 52,95 / 51,83; código t1 41,97 / 46,66;
  agente pp 494,8 / 489,4; agujas 3/3. Igual que el de desarrollo.

## STATUS 09-dic 04:20 — fin de la noche
Adoptadas: #6 (parche 0029, +0,7 % prefill a 16K, +1,2–2,4 % a 32–48K) y #9c (parche 0030, copia +8 %, código +2 %).
Rechazadas con medida: #10a, #10b, #4 (rama qwen4-gdn-cmh), 7a, #8.2. Sin aplicar: #5 (hc_norm tiene dos lectores),
7b (no exacta), 7c (tile 32 ya medido igual), #8.1 y #8.4 (bajan la cuantización del borrador: decisión del usuario).
Pendiente de publicar: rama sparse-list del repo (commits a12a70c y f0e0ee4; parches 0017–0028 con el autor noreply).

### 09-dic 07:34–08:43 — #8.1: cabeza del borrador d2t-64k en Q4_K / Q5_K (queue-q4head.sh, requant_head.c)
Recuantizada desde la Q6_K, sin imatrix: Q4_K 75,5 MB (rmse rel 7,3 %), Q5_K 92,3 MB (3,7 %). Sin pérdida para la
salida: solo cambia el borrador. Aceptación (acc_pos n5, 12 prompts; r1 = r2 exacto, es determinista):
| cabeza | acc | tok/paso | pos1 | pos2 |
|---|---:|---:|---:|---:|
| Q6_K (pm5d2) | 0,5107 | 2,433 | 0,690 | 0,414 |
| Q5_K | 0,5116 | 2,418 (−0,6 %) | 0,676 | 0,408 |
| Q4_K | 0,5063 | 2,394 (−1,6 %) | 0,675 | 0,394 |
Bench ABBA (pm5d2 / hq4, medias de 2): prosa dec_short 29,91 → 29,57 (−1,1 %); dec tras 16K 53,9 → 55,3 (+2,6 %);
copia 32K 52,3 → 53,6 (+2,5 %); copia 48K 50,3 (1 válida) → 52,9; código t1 32K 44,0 → 44,3; código t1 48K 42,4 → 46,5
(la aceptación varía, ruido); prefill igual. El 2.º control dio agujas 0/3 a 48K: el modelo se negó a copiar el código
(«I cannot comply...»), muestreo; 34 de 254 turnos de agente del ledger fallan agujas. No tiene relación con la cabeza.
Resultado: mixto. Pierde un 1 % en prosa y gana un 2–3 % en copia y contexto largo. Sin adoptar todavía.

### 09-dic 09:04–09:45 — #8.1 bis: cabeza Q5_K, bench ABBA (queue-q5head.sh)
Medias con los 4 controles Q6_K de las dos colas (mismo build, misma config):
| | Q6_K | Q5_K | Q4_K |
|---|---:|---:|---:|
| prosa dec_short | 29,87 | 29,69 (−0,6 %) | 29,57 (−1,0 %) |
| copia 32K | 52,2 | 52,8 (+1,1 %) | 53,6 (+2,8 %) |
| copia 48K | 51,2 | 52,4 (+2,5 %) | 52,9 (+3,5 %) |
| código t2 48K | 41,0 (2.ª cola) | 41,4 | — (ruido) |
Código t1: la aceptación varía 0,77–0,86 entre rondas; no decide. dec tras 16K: un control salió 45,75 (atípico).
Prefill y agujas iguales (Q5_K 3/3 en todo). Q5_K queda entre Q6_K y Q4_K en todo: no es mejor que ninguna.
ADOPTADA Q4_K (decisión del usuario, prioridad agéntica): best-config = q4-best-hq4. `tools/make_d2t.py` recibe el tipo
de la cabeza (q4_K) y reproduce byte a byte el GGUF medido (sha f0fcb386…); install.sh lo construye como
qwen4-d2t-64k-q4_K.gguf y serve.sh lo carga por defecto.

### 11-dic 01:05–03:10 — darrellbest Qwen4-35B-A3B-Heretic Q4_K_M con la pila optimizada (queue-heretic*.sh)
Equivalente más cercano a UD-Q4_K_XL en el repo (no hay UD). Diferencias del GGUF: 40 bloques sin MTP (la capa MTP va
en `mtp-…-Q8_0.gguf`); `hc_*`, `ssm_beta_alpha`, `output_hc_*` en BF16 (unsloth: Q8_0); no expertos en Q4_K/Q6_K
(unsloth: Q8_0); expertos Q4_K con la mitad de `ffn_down_exps` en Q6_K. `output.weight` idéntico byte a byte (la d2t
sirve igual, sha f0fcb386). Unión con `~/Documentos/qwen4-heretic/merge_mtp.py` (block_count 41, nextn 1) y shard
CodeMTP rehecho contra ese layout (`codemtp_shard.py`, hc_* quedan BF16). Entorno: Brave abierto (AVISO en toda la cola).
- KLD 20×2048 wiki.test, motor parcheado (env best) frente a upstream a274a39: 0,0175, top-1 igual 94,3 %, PPL 6,785
  frente a 6,782 (ratio 1,0005 ± 0,0016). Mismo orden que el ruido f16 con unsloth (0,0185).
- Aceptación (acc_pos n5, 12 prompts): control unsloth 2,394 tok/paso (igual que el 09-dic); Heretic + CodeMTP 2,477
  (+3,4 %); Heretic + su MTP propia 2,170 (hnorm global) / 2,042 (por flujo). Al bench: CodeMTP.
- Bench ABBA (medias de 2) control unsloth / Heretic, y upstream sobre Heretic (1 ronda):
| | upstream Heretic | control unsloth | Heretic optimizado | Heretic frente a control |
|---|---:|---:|---:|---:|
| prosa dec_short | 23,2 | 29,2 | 30,6 | +4,9 % |
| prefill 16K | 421 | 523 | 464 | −11,2 % |
| dec tras 16K | 21,8 | 55,6 | 53,1 (49,4 / 56,8) | ruido |
| copia 32K / 48K | 20,8 / 20,2 | 52,7 / 51,0 | 54,3 / 53,4 | +3,1 / +4,6 % |
| agente 32K: pp t1 / código t1 | 362 / 21,0 | 488 / 45,1 | 438 / 47,3 | −10,3 / +5 % |
| agente 48K: pp t1 / código t1 | 335 / 20,4 | 482 / 42,0 | 433 / 45,0 | −10,1 / +7 % |
| agente 48K: pp t2 / TTFT t2 | 256 / 13,5 s | 428 / 8,0 s | 391 / 8,8 s | −8,6 / +9,5 % |
Agujas 3/3 en todo. Heretic optimizado frente a Heretic upstream: código +121–125 %, TTFT 48K −35 %, prefill 16K +10 %.
- Perfil del prefill 16K (prof_prefill.py, GPU 29,1 s frente a 25,8 s): +2,56 s en las matmul de los `hc_*` BF16
  (m=260 k=8192: 3,20 s frente a 1,32 s en Q8_0; m=8192 k=256: 1,68 frente a 1,01) y ~+1 s en las densas K-quant
  frente a Q8_0 (la MMQ int8 de Q8_0 rinde más). Expertos −0,2 s. El decode gana porque lee menos bytes.
- Palanca posible (cambia el fichero, decide el usuario): `hc_*` BF16 → F16. Exacto salvo 0,0127 % de los valores
  (subnormales de f16); usaría la ruta f16 en vez de bf16.

### 12-dic 14:30–14:45 — base refrigerada: la RAM no llega a 80 °C (queue-heat-base.sh, logs/queue-heat-base.out)
heat.py con el best (q4-best-hq4), 16 prefills de 16K seguidos (~10 min de carga), ventilador en automático (PWM 66–73).
Brave cerrado antes de medir.

| | 07-dic (sin base) | 12-dic (base refrigerada) |
|---|---:|---:|
| RAM en reposo | ~60 °C | 42–46 °C |
| RAM máxima | 80,2 °C en el prefill 6 | **77,2 °C**, meseta desde el prefill 13 |
| estrangulamiento | sí: decode −42 %, prefill −25 % | **no**: prefill 16K 512–525 tok/s en los 16 ciclos |
| enfriado 77 → 60 °C | — | ~80 s de reposo |

- El decode greedy varía entre 38,6 y 45,2 tok/s por la aceptación (143–159 borradores), sin relación con la temperatura.
- Margen pequeño: unos 3 °C bajo el umbral. Cargas más largas (48K) o el verano pueden cruzarlo. `sudo ./fan.sh max` añade margen.

### 14-dic 23:15–23:35 — FastFlowLM v1.0.16 en la NPU frente a llama.cpp (queue-flm-base.sh, logs/queue-flm-base.out)
Cambios de máquina antes de medir: `amd_iommu=off` quitado de la línea de arranque (copia en `/etc/default/grub.orig-iommu`);
el driver `amdxdna` lo exigía para crear `/dev/accel/accel0`. Kernel 7.3.3 → 7.3.8. FLM corre en un contenedor Ubuntu 26.04
(imagen `flm:1.0.16`, XRT del PPA lemonade-team), modelos en `~/flm-models`. NPU aie2p de 8 columnas, firmware 1.1.2.64.
`q4-flmlike`: UD-Q4_K_XL recuantizado a expertos Q4_K + resto Q8_0 + LM head Q8_0, como `qwen4:35b-a3b` de FLM
(31,5 GB, 4,68 BPW; recuantizado dos veces, solo para medir velocidad).

| | dec corto | pp 16K | dec 16K | pp 32K/48K | dec 32K/48K |
|---|---:|---:|---:|---:|---:|
| llama.cpp `q4-best-hq4` (IOMMU on) | 27,1 | 488,5 | 39,9 | 468,6 (48K) | 36,1 (48K) |
| llama.cpp `q4-flmlike` | 30,1 | 500,3 | 54,5 | 476,3 (48K) | 50,0 (48K) |
| FLM `qwen4:35b-a3b` (NPU, `flm bench`) | 14,7 (1k) | 521,5 | 14,2 | 502,7 (32K) | 14,1 (32K) |
| FLM `qwen4-dflash2:35b-a3b` | 20,0 ± 4,7 (1k) | 520,3 | 17,6 ± 1,1 | 504,6 (32K) | 15,8 ± 1,9 (32K) |

- FLM: el decode es la mitad que el de llama.cpp. El prefill es parecido (+4–7 %). TTFT a 32K: 61,6 s.
- DFlash2 de FLM con los prompts de `flm bench`: aceptación 1,2–2,4, +7–36 %. Lejos del 2,7× que anuncian en Strix Halo (math con thinking).
- `q4-flmlike` a 16K/48K: +37 %/+39 % en una sola muestra; la respuesta cambia con los pesos y la aceptación también.
  El 12-dic el decode greedy del best varió 38,6–45,2 solo por aceptación. Falta repetir y medir KLD antes de concluir.
- best dec corto 27,1 frente a 29,9 publicado: dispersión 26,2–27,6; kernel nuevo e IOMMU a la vez, sin separar.

### 14-dic 23:43–00:01 — q4-flmlike ABBA ×6 reps + KLD (queue-flmlike-abba.sh, logs/queue-flmlike-abba.out)

| | best A1 | flmlike B1 | flmlike B2 | best A2 |
|---|---:|---:|---:|---:|
| dec corto (mediana de 6) | 28,1 | 29,96 | 29,99 | 28,03 |
| pp 16K | 495,5 | 502,2 | 503,4 | 496,2 |
| dec 16K (1 muestra) | 52,3 | 50,7 | 49,8 | 51,3 |
| pp 48K | 470,3 | 476,8 | 476,7 | 472,1 |
| dec 48K (1 muestra) | 42,2 | 42,4 | 49,7 | 41,9 |

KLD frente a base-f32 (UD-Q4_K_XL, 20 × 2048, wiki): 0,0400 (suelo del motor f16, kld-old: 0,0185); misma top-1 92,2 %
(suelo 94,6 %); PPL +0,5 %; KLD p99 0,46.
- **RECHAZADO**. Gana +6,8 % en dec corto y +1,3 % en prefill, nada estable en decode largo (prioridad agéntica)
  y dobla la KLD. El +37 % de la corrida anterior (best 39,9 a 16K) era aceptación: hoy el best da 51–52.
- Abierto: dec corto del best 28,1 frente a 29,9 publicado (−6 %), tras IOMMU on + kernel 7.3.8. Sin separar.

### 15-dic 00:24–01:03 — fase 0 NPU+iGPU: FLM qwen4 residente junto a llama.cpp (queue-npu-p0{,b,c}.sh)
Objetivo: ¿caben los dos motores y cuánto se estorban? FLM `qwen4:35b-a3b` en la NPU (contenedor) + llama.cpp en la iGPU.
Carga de FLM: `flm_load.py`, prompts únicos de ~15K tokens (wiki), max_tokens 1, sin parar.

- p0 (best UD-Q4_K_XL, CTX 64K; FLM -c 64K): **no cabe**. FLM ocupa ~23,5 GB; mem-guard para llama-server al cargar.
- p0b (q4-flmlike, -3 GB): A cabe por poco (mínimo 2,2 GiB libres). B no arranca: la espera térmica no baja de 73 °C de RAM
  en 20 min con FLM haciendo prefill, y al arrancar llama con FLM activo MemAvailable cae a 1,3 GiB (mem-guard).
- p0c (q4-flmlike CTX 32K, FLM `--prefix-slots 0`, la carga de FLM empieza cuando llama responde): cabe, mínimo 4,9 GiB libres.

| p0c | llama solo (ABBA) | + FLM residente parado | + FLM en prefill sin parar |
|---|---:|---:|---:|
| llama dec corto | 30,0 | 30,0 | 18,9 (−37 %) |
| llama pp 16K | 503 | 492 | 358 (−29 %) |
| llama dec 16K (1 muestra) | 50–54 | 53,9 | 36,2 |
| FLM prefill ~15K | 505 (solo) | — | 336–361 (−30 %) |

- Prefill conjunto ≈ 710 tok/s (+40 % frente a un motor), a costa de −37 % en el decode que coincide.
- FLM hace en la CPU (AVX-512, todos los núcleos) la atención y la regla delta del prefill; se prueba repartir núcleos (p0d).
- Con FLM en prefill continuo la RAM se queda en ~73 °C (umbral de estrangulamiento ~80 °C, 12-dic).

### 15-dic 01:04–01:40 — fase 0d (reparto de núcleos) y fase 1: traspaso del estado FLM (NPU) → llama.cpp (iGPU)
**0d** (`queue-npu-p0d.sh`): FLM con `taskset` en los Zen5c (4-9,14-19), llama en los Zen5 (0-3,10-13, `-t 4 -tb 8`).
FLM solo baja a 372–379 tok/s (−25 %): su prefill depende de la CPU (atención y regla delta en AVX-512).
Con los dos activos: llama dec corto 22,2 (−26 %, antes −37 %), pp 16K 392; FLM ~272. Queda el choque de ancho de banda.
`ggml-xdna` (PR #34330): RECHAZADO sin probar, con las cifras de su autor en qwen4exp (pp512 182 frente a 244 de Vulkan,
top-1 igual 90 %).

**Fase 1, traspaso** (prompt de código de 4325 tokens, `handoff/`):
- `q4m_run` de flm-dev-kit (v1.0.16, compilado en `flm-dev:1.0.16`) + opción `--dump`: prefill de n−1 tokens en la NPU
  y volcado del snapshot (`model::save`). 4324 tokens en 8,54 s (506 tok/s); guardar 24 ms; 178 MB.
- `llstate.py`: parser del fichero de slot (cabecera server_tokens, attn con ext, recurrente con rs_replay, indexador,
  apéndice SCKP/SDFT opcional). `flm2llama.py`: conversión. Mapeo medido (correlación con el estado nativo):
  K/V iguales (bf16→f16); conv [9][8192] con las 3 últimas posiciones en las columnas 0..2 si rs_pend = 0; cabezas v
  entrelazadas (llama h ← FLM [0,2,..,30,1,3,..,31]); ssm con esa permutación y traspuesto; PLE [15][8192], columnas 0..8;
  idx.k = [raw | pool del grupo]. Serializador sin plantilla: idéntico byte a byte al de la plantilla.
- Restaurar (`/slots/0?action=restore`) tarda 0,02–0,06 s y el servidor solo procesa 1 token.

| continuación greedy (128 tok) | primer token (logprob) | 2.º candidato | greedy igual a la ref. |
|---|---|---|---|
| nativo flmlike (referencia) | 6374 (−1,11) | 1465 | — |
| nativo restaurado sin apéndice (control) | idéntico | idéntico | 82/128 |
| nativo + K/V de FLM | 6374 (−0,64) | 41570 | 39/128 |
| **todo de FLM** | 6374 (−0,88) | 88073 | 15/128, texto coherente |
| nativo con pesos UD (otra cuantización) | 6374 (−1,36) | 41570 / 88073 | diverge en el 2.º token |

- La diferencia del estado de FLM es del orden de un cambio de cuantización (UD frente a flmlike), no de un error de
  layout. Aceptación del borrador 0,41 frente a 0,45 (el apéndice con el estado del borrador no viaja).

### 15-dic 01:20–01:34 — fase 2: dos agentes a la vez, prefill de B en la NPU con traspaso (conc.py, queue-conc*.sh)
Servidor `q4-flmlike-c32-z5` + `-np 2` (llama en los Zen5, -t 4). A: decode greedy largo (slot 0). A los 5 s llega B:
prompt de código de 8507 tokens (slot 1), 64 tokens de respuesta. Modo `npu`: `q4m_run` residente (`Q4M_WAIT=1`, Zen5c)
hace el prefill de B y vuelca el estado; `flm2llama.serialize(n_stream=2)` + `/slots/1?action=restore`; B sigue en llama.
Primer intento: HTTP 400 `n_stream mismatch` (con -np 2 la caché tiene 2 streams); arreglado en el serializador.

| | llama (×3) | npu + traspaso (×2) |
|---|---:|---:|
| A antes de B | 39,6–40,4 | 40,0 |
| **A durante el prefill de B** | **0,88–1,0 tok/s** (16–18 tok en 17 s) | **26,1–26,2 tok/s** (851–863 tok) |
| TTFT de B | 17,2–17,5 s | 32,8–33,2 s (NPU 283–287 tok/s + serializar 0,6 s + restaurar 0,07 s) |
| decode de B | 15,0–16,0 | 14,9–16,3 |
| A durante el decode de B | 20,3–22,3 | 21,1–22,7 |

- En llama.cpp, el prefill de B (chunks de 2048) para el decode de A casi del todo. Con la NPU, A sigue a 26 tok/s.
- B tarda el doble en empezar: la NPU con 12 hilos Zen5c y compitiendo por la RAM va a 285 tok/s (506 sola).
- A los 33 s: npu ≈ 860 tokens de A y B listo; llama ≈ 17 + ~16 s × 21 ≈ 350 de A y ~240 de B.

**2b** (`queue-conc3.sh`, FLM en los 20 hilos): prefill de B 351–367 tok/s, TTFT de B 25,8–27,0 s; A durante el prefill
21,4–22,9 tok/s (547–601 tokens). Es un dial: Zen5c (A 26 / B 33 s), todo (A 22 / B 26 s), solo llama (A 0,9 / B 17 s).

### 15-dic 01:38–01:43 — calidad del traspaso en 3 prompts (queue-hq.sh, handoff/q{2k,8k,16k})
Primer token tras el prompt (top-3 con logprob). Referencia: prefill nativo q4-flmlike. Calibración: nativo con pesos UD.

| prompt | nativo flmlike | **FLM → llama** | nativo UD | greedy FLM = ref |
|---|---|---|---|---|
| 2K (1823 tok) | 57626 (−0,61), 2, 550 | **57626** (−0,26), 550, 60856 | 57626 (−0,80), 550, 8482 | 19/128 |
| 8K (8507) | 1465 (−0,97), 2665, 32 | **1465** (−1,30), 2665, 1237 | 2665 (−0,85), 1465, 32 | 7/128 |
| 16K (16814) | 53 (−1,03), 13386, 47 | **53** (−1,13), 47, 550 | 13386 (−1,43), 2665, 53 | 5/128 |

- El top-1 del traspaso coincide con el nativo en los 3; el de UD (otra cuantización) no coincide en 8K ni en 16K.
  Textos coherentes en los 3 (en 16K los dos empiezan con la misma llamada a herramienta).
- Prefill de FLM solo (20 hilos): 593 / 522 / 492 tok/s frente a llama 492 / 488 / 484 (n−1, en pared).

### STATUS 15-dic 01:45 — NPU + iGPU
- Hecho: FLM en contenedor; coexistencia (cabe con q4-flmlike CTX 32K y FLM sin caché de prefijos, 4,9 GiB libres);
  traspaso de estado FLM → llama.cpp sin plantilla (`flm2llama.serialize`), validado hasta 16K; demo de 2 agentes.
- Resultado: una petición sola no gana (la NPU hace el prefill a la misma velocidad que la iGPU). Con dos agentes,
  el decode de A pasa de 0,9 a 22–26 tok/s mientras B hace el prefill, a cambio de 1,5–1,9× de TTFT para B.
- Límites: memoria (dos copias de los pesos: obliga a expertos Q4_K en llama, KLD 0,040 frente a 0,0185 de suelo),
  ancho de banda compartido (A −35 % mientras la NPU trabaja), la CPU (FLM hace atención y regla delta en AVX-512).
- Pendiente / decisiones: (1) política del router (qué prefill va a la NPU y con cuántos núcleos); (2) servidor
  persistente de prefill NPU (q4m_run en bucle) + proxy delante de llama-server; (3) estado del borrador MTP tras el
  traspaso (aceptación 0,41 frente a 0,45); (4) compartir pesos entre motores para no bajar a Q4_K (semanas).

### 15-dic 01:43–01:47 — el best UD-Q4_K_XL sí cabe junto a FLM (queue-conc4.sh, configs/q4-best-c32-z5.json)
Con CTX 32K, FLM sin caché de prefijos y la carga de FLM después de arrancar llama: mínimo 4,4 GiB libres, sin mem-guard.
El fallo de p0 venía de CTX 64K + la caché de prefijos de FLM + arrancar llama con FLM activo, no de los pesos UD.

| UD, 2 agentes | npu (FLM 20 hilos) | solo llama |
|---|---:|---:|
| A durante el prefill de B | 19,7 tok/s (495 tok) | 0,99 tok/s (18 tok) |
| TTFT de B | 25,3 s | 17,5 s |
| decode de B | 12,3 | 15,4 |

- El decode sigue con los pesos UD (sin pérdida). El prefill de B en la NPU usa los pesos de FLM (expertos Q4_K), así que
  el contexto de B entra con la calidad de esa cuantización (tabla de calidad de arriba).
- Una sola muestra por modo; el decode de B más bajo en npu (12,3) está sin explicar (¿estado del borrador ausente?).

### 15-dic 22:00–22:20 — modo híbrido empaquetado (`MODE=hybrid ./serve.sh`, `HYBRID=1 ./install.sh`)
- `q4m_run --serve DIR` (parche `patches/flm/q4m_run-dump-serve.patch`): bucle residente, `DIR/req.json` →
  `DIR/<clave>.snap`, una petición tras otra. Dos peticiones seguidas (q2k, q8k): 455 y 427 tok/s, volcados
  idénticos byte a byte a los del 15-dic (`handoff/q2k.snap`, `q8k.snap`). Sin `--init`, el contenedor no paraba con SIGTERM.
- `tools/hybrid_proxy.py` delante de llama-server (`-np 2`, `--slot-save-path`): elige el slot con el prefijo común más
  largo; manda el prefill a la NPU si el otro slot está ocupado, hay ≥ `NPU_MIN` (4096) tokens nuevos y el slot tenía
  cacheado menos de un cuarto. Si la NPU falla o está ocupada, prefill en la iGPU.
- Prueba con el motor NPU simulado (sirve los volcados reales, no cabían los dos motores: 33 GB libres con otras
  aplicaciones): A en chat (35 tokens, igual que el `prompt_n` del servidor: la tokenización de `/apply-template` +
  `/tokenize` coincide), B con q8k por `/completion`: restaurado en 1,6 s (conversión + restore), **`prompt_n` de B = 1**,
  texto de B coherente. Sin procesos huérfanos al parar.
- Con `-np 2` y CTX 32K cada slot tiene 16K (`n_ctx_slot = 16384`): `--npu-max` = CTX/2. Pasaba igual en `conc.py`.
- Falta: la prueba de extremo a extremo con el motor real y los pesos UD a la vez (necesita ~55 GB libres).

### 16-dic — VÍA A INVESTIGAR (sin código): lookup con umbral de confianza, idea de qwengine
Fuente: `satellitedown/qwengine`, `src/text/prompt_lookup.{h,cpp}` (motor CUDA/NVFP4; solo la idea es portable).
- Distinta de #9b (n-gram fijo además del MTP, rechazada el 08-dic). Cada ventana (8, 4, 2 tokens) lleva una
  estimación de aceptación (aciertos/fallos de los verify anteriores). Una coincidencia más larga que la ventana sube la
  estimación (texto copiado).
- Con estimación ≥ 0,96 verifica la propuesta del lookup sola, **sin borrador MTP**: ahorra el coste del borrador en los
  tramos de copia y alarga el borrador allí.
- Caché entre peticiones: anillo de 64K tokens con las salidas recientes (ventanas 8 y 4). Solo gana al lookup del
  contexto si este falla o si da un 5 % más de tokens aceptados esperados. Su cifra de 1.618 tok/s con esta caché sale de
  repetir el mismo prompt (`-r 3`): no vale como referencia.
- Riesgo aquí: en la 880M el verify con más tokens cuesta más (n=1 45 ms, n=2 53 ms). Solo compensa con rachas largas.
- Prueba propuesta: `agent 32K --edit` (copia) y código de la sesión agéntica, ABBA frente a `kvo`/best-config.
  Criterio: decode de copia sube y el de código/prosa no baja más de un 1 %.

### 24-dic 10:34–12:15 — modo híbrido de extremo a extremo (queue-e2e.sh, e2e.py, logs/e2e-*.json)
`MODE=hybrid ./serve.sh` real: llama UD-Q4_K_XL (CTX 32K, `-np 2`) + `q4m_run --serve` + `hybrid_proxy.py`. A y B por
el proxy (`/completion`); B = `handoff/prompt8k.txt` (8513 tokens) con una línea distinta por repetición. `hyb`:
NPU_MIN 4096; `igpu`: NPU_MIN enorme (FLM cargado y parado). Brave y Teams cerrados antes; 37–49 GiB libres al arrancar.

| | hyb (2 reps) | igpu (4 reps) |
|---|---:|---:|
| A durante el prefill de B | 19,1–19,8 tok/s (533–634 tok) | 0,8–1,6 tok/s (15–31 tok) |
| TTFT de B | 28,1–32,1 s | 17,8–18,8 s |
| decode de B | 14,5–14,7 | 14,0–17,2 |
| aceptación del borrador de B | 0,48–0,54 | 0,50–0,72 |
| A durante el decode de B | 17,0–18,5 | 20,0–24,4 |

- Funciona de punta a punta: `prompt_n` de B = 1 tras el restore; texto de B coherente.
- El decode de B de 12,3 del 15-dic (una muestra) no se repite. Lo que sí baja es la aceptación del borrador: tras un
  restore sin apéndice SDFT, `load_slot_draft` vacía el contexto del borrador MTP, que no ve el prompt de B.
- Fallos encontrados y arreglados:
  - `serve.sh` no paraba con un TERM enviado solo a él: el proxy iba en primer plano y bash retrasa la trampa hasta que
    termina. Ahora el proxy va en segundo plano con `wait`. La cola se quedó colgada 85 min por esto.
  - `q4m_run --max-len` era CTX; el proxy nunca le manda más de CTX/2. Ahora CTX/2.
  - `flm_state.serialize` montaba el fichero entero en memoria: pico 955 MB (8K) / 1709 MB (16K). Ahora mapea el volcado
    y escribe por capas: 331 / 561 MB (casi todo páginas del fichero), 0,29 / 0,51 s, salida idéntica byte a byte.
- Memoria: el OOM killer mató `q4m_run` a las 10:42 y el mem-guard paró llama dos veces (< 1,5 GiB). Causa: 51 GB que no
  pueden ir a swap (GTT de llama 30 GB, shmem bloqueada de FLM 21,3 GB) y zram (prioridad 100, lleno: 16 GB en 5,6 GB de
  RAM) con las páginas de ruby-lsp, python, node y clamd. Con 49 GiB al arrancar quedan 2–4 GiB, que se erosionan
  ~1,5 GiB por tanda porque esos procesos recuperan páginas del swap. `serve.sh` avisa ahora si hay menos de 50 GiB.

### 24-dic 12:16–12:34 — palanca: la NPU sin los últimos N tokens de B (`--npu-tail`, queue-tail.sh) — RECHAZADA
Idea: tras el restore el borrador MTP está vacío; si la iGPU hace el prefill de los últimos N tokens, el servidor copia
`t_h_nextn` a `ctx_dft` y el borrador ve el contexto reciente. Todo con `UBATCH=512` (para ganar margen de memoria), 3 reps.

| UB 512 | t0 | t512 | t2048 (2 reps) | igpu |
|---|---:|---:|---:|---:|
| TTFT de B | 26,0–27,4 s | 24,3–29,3 s | 27,1–32,2 s | 24,2–24,8 s |
| A durante el prefill de B | 20,2–21,0 | 17,6–20,8 | 14,9–15,6 | 2,0–3,0 |
| aceptación de B | 0,47–0,57 | 0,41–0,49 | 0,45 | 0,58–0,63 |

- t512 no sube la aceptación y apenas cambia el TTFT; t2048 frena a A. Código quitado del proxy.
- La aceptación de B no sirve para comparar modos: 25–32 pasos por muestra y B escribe otro texto en cada modo. El efecto
  aislado del borrador vacío es el del 15-dic (mismo estado, con y sin apéndice): 0,45 frente a 0,41.
- `UBATCH=512` ahorra 1,45 GiB pero el prefill de B en la iGPU pasa de 17,8–18,8 s a 24,2–24,8 s: no vale como
  valor por defecto del modo híbrido. Repetido en limpio (queue-ub.sh, 6–7 GiB libres, sin tests de otras sesiones),
  B en la iGPU con FLM cargado, ABBA × 2 reps:

  | | UB 2048 (4) | UB 512 (4) |
  |---|---:|---:|
  | TTFT de B | 17,6–19,7 s (mediana 18,3) | 23,2–24,8 s (mediana 23,8) |
  | A durante el prefill de B | 0,8–1,2 tok/s | 2,1–2,4 tok/s |

  +30 %, no era la memoria: con dos slots cada lote de B deja pasar un paso de A, y con 512 hay 4× más rondas.
- Los dos cortes del mem-guard (12:31, 12:33) vinieron de otra sesión: `bin/rails test` de lernmi en Docker con ≥ 10
  workers (5,4 GB, +1,3–1,4 GB en 2 s). Con la máquina así, el modo híbrido no cabe; cerrar ruby-lsp dio ~1–1,5 GiB.

### 24-dic 13:20–13:41 — pesos compartidos, paso 1: gate/up de expertos fusionados en el GGUF (fuse_gate_up.py, queue-fused.sh)
Objetivo: que FLM lea en la NPU los expertos de llama.cpp sin otra copia. El DMA de la NPU solo trae juntas las filas
gate y up de un experto si están a menos de 4 MB. Se usa el layout fusionado que llama.cpp ya tiene:
`blk.N.ffn_gate_up_exps.weight`, {2048, 1024, 256}, por experto 512 filas gate y luego 512 up (`build_moe_ffn`: gate es
la vista en 0, up la vista en n_ff). qwen4exp ya llama a `create_tensor_gate_up_exps`: sin tocar llama.cpp.

- `fuse_gate_up.py`: UD-Q4_K_XL (2 splits) → un fichero, `~/.lmstudio/models/qwen4-test/Qwen4-35B-A3B-UD-Q4_K_XL-fused.gguf`
  (33,75 GiB). Solo re-layout de bytes: gate y up tienen el mismo tipo en cada capa (Q4_K 0–23, Q5_K 24–39). Los 68 KV se
  copian en crudo; se quitan `split.*` y se pone `general.alignment = 4096` (los 872 tensores, alineados a página).
  Copia en streaming (pread/pwrite + fadvise), 113 s.
- La capa MTP (blk.40) se deja sin fusionar: el shard codemtp-blk40-q8 sobrescribe `blk.40.ffn_{gate,up}_exps` por
  nombre y un blk.40 fusionado se lo saltaría. Opción `--fuse-mtp` si hace falta.
- Verificación: expertos 0/127/255 de las capas 0, 23 y 39 iguales byte a byte; sha256 del tensor entero de esas capas
  igual al de gate|up reordenado; los 832 tensores copiados idénticos byte a byte; KV idénticos.
- El servidor carga sin tensores sueltos: blk.0–39 ya no tienen gate/up separados (obligatorios), así que la carga
  solo funciona por la rama fusionada.

Equivalencia (`equiv_fused.py`, /completion con ids, 128 tokens greedy, n_probs 10; orig, fus, fus, orig):

| prompt | ids generados | top-10 del 1.er token | logprob de los 128 tokens |
|---|---|---|---|
| prosa (37 tok) | iguales 128/128 | mismos ids, \|Δ\| = 0 | \|Δ\| máx = 0 |
| código (36 tok) | iguales 128/128 | mismos ids, \|Δ\| = 0 | \|Δ\| máx = 0 |
| prompt8k (8507 tok) | iguales 128/128 | mismos ids, \|Δ\| = 0 | \|Δ\| máx = 0 |

Bit a bit idéntico (también orig contra orig y fus contra fus). Cada fila de la matmul hace el mismo producto escalar.

Velocidad, ABBA con `q4-best-c32-z5` (bench_llama, 6 reps, pp 16K):

| | orig | fusionado | fusionado | orig |
|---|---:|---:|---:|---:|
| dec corto (mediana de 6) | 27,71 | 28,11 | 27,97 | 27,93 |
| pp 16K | 483,4 | 493,5 | 496,1 | 495,5 |
| dec 16K (1 muestra) | 50,4 (acc 0,97) | 47,2 (0,87) | 53,3 (0,97) | 44,1 (0,80) |
| memoria (GiB) | 27,65 | 27,64 | 27,63 | 27,64 |

- Sin diferencia: dec corto +0,8 %, pp 16K +1,1 % (orig 1 frío), dentro del ruido. El dec 16K sigue a la aceptación.
- **ACEPTADO** como formato de los pesos para compartirlos con la NPU: sin pérdida y sin coste. Siguiente paso: que
  FLM mapee los `ffn_gate_up_exps` de este fichero (offsets alineados a 4096) en vez de su copia.
- Disco: 31 GB libres tras escribirlo.

### 24-dic 13:40–14:20 — expertos en un memfd compartible con la NPU (parche 0031, `Vulkan0_Shared`)
Punto (4) del STATUS, lado llama.cpp. Con `GGML_VK_SHARED_EXPERTS=<manifiesto>` el dispositivo Vulkan ofrece un tipo de
buffer extra, `Vulkan0_Shared`, para `-ot "...,ffn_(gate_up|down)_exps=Vulkan0_Shared"` (un solo `-ot`: si se repite,
solo vale el último).
- Un memfd por proceso (`F_SEAL_SHRINK`, crece por buffer). Cada buffer es un trozo: `UDMABUF_CREATE` → dma-buf →
  `VK_EXT_external_memory_dma_buf` (tipo 5, HOST_VISIBLE|COHERENT|CACHED). Tensores alineados a 4096 y ≥ 8 KiB de
  holgura legible tras cada trozo (la DMA de la NPU lee un poco más allá del final).
- La CPU escribe por su propio `mmap` del memfd: mapear el BO importado por amdgpu da SIGBUS en la carga.
- Tras cargar, llama publica el manifiesto (escritura atómica):
  `{"pid", "fds": [fd], "size": [bytes], "tensors": {nombre: {fd_index, offset, type, ne, nb}}}`.
  La NPU abre `/proc/<pid>/fd/<fd>`. 81 tensores (blk.0–39 gate_up y down, más `blk.40.ffn_down_exps` del shard MTP),
  memfd de 20,20 GiB para 20,19 GiB de tensores.
- `shared_check.py`: los bytes leídos por `/proc/<pid>/fd/<fd>` + offset son los del GGUF (blk.0 gate_up, blk.39 down).

Memoria (`shared_mem.py`, servidor sano, mismo GGUF fusionado):

| | GTT usada | Shmem | memoria usada (total − disponible) |
|---|---:|---:|---:|
| normal | +25,47 GiB | +0,00 | 36,14 GiB |
| compartido | +25,48 GiB | **+20,20** | 36,25 / 35,93 GiB |

- No hay copia: la memoria usada es la misma. Los expertos son ahora páginas del memfd (Shmem). El contador de GTT
  de amdgpu sigue sumando el BO importado, pero no es memoria aparte.

Equivalencia (`equiv_fused.py`, normal, compartido, compartido, normal): ids y logprobs **idénticos** en los 3 prompts
(128/128, |Δ| = 0 en el top-10 del 1.er token y en los 128 tokens), también con el build final.

Velocidad, ABBA (`queue-shared.sh`, bench_llama 6 reps, pp 16K):

| | normal | compartido | compartido | normal |
|---|---:|---:|---:|---:|
| dec corto (mediana) | 28,36 | 27,94 | 27,90 | 28,21 |
| pp 16K | 499,1 | 504,8 | 504,0 | 494,3 |
| dec 16K (1 muestra) | 52,1 (0,97) | 52,2 (0,97) | 47,8 (0,87) | 44,0 (0,77) |
| memoria (GiB) | 27,62 | 27,66 | 27,66 | 27,63 |

- Decode corto −1,3 %, y más bajo en las 6 peticiones de los dos runs compartidos: es real. pp 16K +1 %.
- Hipótesis: el memfd son páginas de 4 KiB sueltas (IOMMU en identidad), así que la tabla de páginas de la GPU no usa
  fragmentos grandes; las asignaciones nativas de TTM sí. El código ya hace `MADV_HUGEPAGE` + `MADV_POPULATE_WRITE` en
  cada trozo antes del udmabuf, pero aquí `shmem_enabled=never` (ShmemHugePages 0).
- Pendiente (necesita root): `echo advise > /sys/kernel/mm/transparent_hugepage/shmem_enabled` y repetir el ABBA
  (`STEPS=bench ./queue-shared.sh`). La ventana de root-run quedó sin respuesta.
- Conclusión: una sola copia física de los expertos, sin pérdida. **No aceptado** como modo por defecto mientras el
  decode baje un 1,3 %. Para el modo híbrido sí compensa: ahorra 20 GiB.

### 24-dic 13:50–14:35 — pesos compartidos, paso 2: FLM lee en la NPU los expertos de llama.cpp (queue-shared-flm{,2}.sh)
FLM ya no sube su copia de los expertos (17,5 GiB de unidades Q4_K): con `Q4M_SHARED_MANIFEST=<manifiesto>` mapea los
memfd heredados en los fds 3.. (`Q4M_SHARED_FD_BASE`), los envuelve en un BO userptr por fd y un sub-BO por tensor, y
el prefill lanza los expertos con los formatos GGUF del overlay (Q4_K / Q5_K / Q6_K, xclbin del kernel GGUF). Lo demás
(Q8_0 densos, atención, router, mHC, experto compartido) sigue igual. El decode no tiene expertos en este modo: si le
llega una pasada de 1 token falla con un mensaje claro, y `--dump` / `--serve` no hacen pasadas de 1 token.
- Código: `qwen4_moe_shared.hpp` (nuevo), `qwen4_moe_prefill.cpp`, `qwen4_moe_decode.cpp`, cabecera del overlay
  sincronizada; `patches/flm/qwen4-shared-experts.patch` (incluye el kernel GGUF). `install.sh` copia el xclbin desde la
  compilación del overlay a `bin/prefill_overlay_gguf.xclbin`. Herramienta de prueba: `tools/flm_shared_launch.py`
  (`--gguf` copia los expertos del GGUF fusionado a un memfd; `--from` comparte el memfd de un llama-server en marcha).
- El driver fija las páginas de un BO userptr para escritura: con un mapeo `PROT_READ` falla con EFAULT. Se mapea
  lectura-escritura (FLM no escribe).
- Un solo xclbin vale para los dos modos: los volcados de FLM con sus propios pesos son idénticos byte a byte con el
  xclbin de FLM y con el GGUF (q2k/q8k/q16k), y van igual de rápidos (591/520/492 frente a 607/523/506 tok/s).

Prefill + volcado (tok/s, n−1 tokens, chunk 2048, 20 hilos). Por capa y pasada de 2048: gate|up 33,6 ms + down 18,5 ms
con GGUF frente a 10,0 + 6,0 ms con las unidades Q4_K de FLM.

| | q2k (1822) | q8k (8506) | q16k (16813) |
|---|---:|---:|---:|
| FLM, pesos propios | 591 | 520 | 492 |
| compartidos, xclbin c89f951b (2 reps, memfd de prueba) | 394–395 | 353–358 | 358–360 |
| compartidos, memfd real de llama-server | 381 | 359 | 359 |

Memoria (memwatch cada segundo):

| | MemAvailable consumido por FLM | Shmem propia de FLM | VmPin |
|---|---:|---:|---:|
| pesos propios | 21,9 GiB | 20,3 GiB | 0 |
| compartidos (sin contar el memfd de 19,9–20,2 GiB) | ~4,7–7,0 GiB | 3,0 GiB | 20,2 GiB (las páginas de llama) |

Con llama-server cargado (`q4-best-c32-z5-fused-shared`) y FLM haciendo prefill quedaron 20,8 GiB disponibles
(antes, con 49 GiB al arrancar, 2–4 GiB). Volcados contra el memfd real idénticos byte a byte a los de la prueba.

Calidad (primer token tras restaurar en llama.cpp UD `q4-best-hq4`, frente al prefill nativo UD; KL aprox. sobre el
top-10 nativo):

| | top-1 = nativo | KL medio | greedy igual (q2k) |
|---|---:|---:|---:|
| FLM pesos propios | 1/3 (q2k) | 0,45 | 14/128 |
| compartidos, xclbin 585ecd7a | 2/3 (q2k, q16k) | 0,31 | 32/128 |
| compartidos, xclbin c89f951b | 1/3 (q2k; q16k: el nativo es 3.º, top-3 igual) | 0,41 | 19/128 |

- Mejora pequeña y ruidosa: el primer token de q8k y q16k es casi un empate en el nativo y cambia con el redondeo de
  las escalas del kernel. Lo que queda lejos del nativo es el resto del motor de FLM (activaciones bf16/bfp16, sus Q8_0
  densos). Para concluir hace falta una KLD sobre muchas posiciones, no 3 primeros tokens.
- **Fallo del kernel GGUF**: el primer proceso que usa el xclbin GGUF después de un proceso con otro xclbin del overlay
  (el de FLM, o el `run.exe` de las pruebas con otra compilación) da NaN esporádicos en las ejecuciones de expertos; el
  siguiente proceso con el mismo xclbin sale limpio. 4 de 4 tras otro xclbin, 0 de 5 tras el mismo. Con
  `Q4M_EXP_RERUN=1` (cada ejecución de expertos dos veces, comparadas bit a bit) se ven ejecuciones que difieren
  (p. ej. capa 2 down Q5_K: 20.992 valores NaN en la primera y ninguno en la segunda). Apunta a estado del array que el
  kernel nuevo lee sin inicializar (el kernel de FLM no lo sufre). En el modo híbrido la NPU solo usa el xclbin GGUF, pero
  cualquier `flm` o prueba con otro xclbin entre medias lo dispara. La cola mete un proceso de calentamiento.
- Pendiente: arreglar ese estado en el kernel; velocidad del kernel GGUF (−27 a −33 % de prefill); integrar en `serve.sh`
  (abrir `/proc/<pid>/fd/<fd>` del manifiesto de llama y pasar `--preserve-fds`, `-e Q4M_SHARED_MANIFEST`,
  `--prefill /b/prefill_overlay_gguf.xclbin`).
- A/B 14:39–14:49 (4 rondas por variante: un proceso con el xclbin de FLM y después q8k compartido con
  `Q4M_EXP_RERUN=1`): el kernel que desempaqueta en el sitio (c89f) falla en 4 de 4 (diferencias finitas sueltas en
  gate|up Q4_K y down Q5_K/Q6_K, una vez en la primera ejecución de expertos del proceso; en otra, NaN que entran antes de
  cualquier diferencia entre reejecuciones). El que no escribe en el búfer de pesos sale limpio en 4 de 4 e idéntico byte
  a byte entre rondas. Se confirma la hipótesis del jefe: un store tardío del desempaquetado cae tras liberar el lock.

### 24-dic 17:40–17:57 — NaN y ruido del kernel GGUF: causa y corrección (queue-shared-nan3.sh)
- Causa: la compactación de memoria intenta mover las páginas del memfd. El pin del BO userptr hace fallar la migración,
  pero la entrada de la tabla de páginas desaparece un momento. Una lectura de la NPU (SVA) en esa ventana da
  `IO_PAGE_FAULT` (445 en el log del kernel antes del cambio) y lee basura: ruido finito y, a veces, NaN. El kernel no
  tiene el fallo; la "dependencia del xclbin anterior" era la compactación que provoca el proceso own al liberar 21 GiB.
- Corrección: FLM hace `mlock` del memfd (`qwen4_moe_shared.hpp`; avisa si falla o si el sysctl no está a 0) y
  `vm.compact_unevictable_allowed = 0` (`/etc/sysctl.d/99-qwen4-npu.conf`, root). Las páginas bloqueadas son no
  desalojables y la compactación ya no las toca. Hace falta `--ulimit memlock=-1:-1` en el contenedor.
- Prueba: rondas de own (q8k+q16k) y después shared q8k con `Q4M_EXP_RERUN=1`.

| | rondas | ejecuciones que difieren | con no finitos | IO_PAGE_FAULT | compact_stall por ronda |
|---|---:|---:|---:|---:|---:|
| antes (mlock no, sysctl 1; abctl/abcopy/rf*) | — | 1–340 por ronda | sí | 445 | — |
| mlock + sysctl 0 | 6 | 0 | 0 | 0 | 0–19 |
| igual + presión (`thpchurn 8`: fragmenta y pide THP con MADV_HUGEPAGE) | 3 | 0 | 0 | 0 | 4.687–11.160 |

- Velocidad shared q8k: 264–292 tok/s sin presión (igual que antes), 242–250 con presión (la presión gasta CPU y ancho
  de banda).
- Pendiente: que `install.sh` / `serve.sh` comprueben el sysctl (o instalen el fichero) antes del modo híbrido.

### 25-dic 00:22–02:17 — bench de tarea multiagente, iGPU sola, con y sin MTP (agentes.py, queue-agentes.sh)
Consejo externo (Fable, 24-dic): medir el tiempo de una tarea multiagente completa antes de elegir palanca.
`agentes.py`: 4 agentes de código con trazas fijas (llama.cpp a274a39; contexto inicial 14,5–31K tokens, 3 turnos de
herramienta de 2–6K sobre la caché del slot, 256–448 tokens de código por turno; greedy, `ignore_eos`, sin thinking,
1 s de herramienta entre turnos). `q4-best-hq4` con `-np 4` y 56K por slot (CTX 229376). seqN = los agentes 0..N−1 uno
tras otro; cN = a la vez, un slot cada uno. M = con MTP, N = sin borrador. Orden M N N M, RAM < 60 °C por pasada.
141K tokens de prefill y 5.632 generados en la tarea de 4 agentes.

- **Primer intento (23:08) inválido: thrashing de la GTT.** Con 229K de contexto la iGPU pide 33,6 GiB de GTT y
  `ttm.pages_limit` es 30,8 GiB: el driver desaloja y repone buffers, prefill a 2–20 tok/s, GPU al 7 %, el hilo principal
  en el kernel. Con el límite actual caben ~96K tokens de contexto entre todos los slots. Subido a 40 GiB en caliente
  (`echo 10485760 > /sys/module/ttm/parameters/pages_limit`, root; se pierde al reiniciar).

| var | paso | total (s) | mismos agentes en secuencia (s) | ganancia de la concurrencia | pp agregado | dec agregado | prefill / decode (% del total, se solapan) |
|---|---|---:|---:|---:|---:|---:|---:|
| M | seq4 | 443 / 449 | 446 | — | 465 | 43,1 | 68 / 29 |
| M | c2 | 189 / 193 | 200 | +4,5 % | 458 | 20,3 | 66 / 72 |
| M | c3 | 327 / 326 | 336 | +2,8 % | 441 | 15,5 | 73 / 84 |
| M | c4 | 423 / 434 | 446 | +4,0 % | 434 | 14,8 | 76 / 89 |
| N | seq4 | 582 / 581 | 581 | — | 473 | 20,8 | 51 / 47 |
| N | c2 | 212 / 213 | 262 | +19,0 % | 470 | 16,0 | 58 / 83 |
| N | c3 | 341 / 341 | 433 | +21,4 % | 450 | 13,9 | 68 / 89 |
| N | c4 | 438 / 438 | 581 | +24,6 % | 451 | 14,0 | 71 / 92 |

(pp / dec agregado = tokens / unión de los intervalos de prefill o decode de todas las peticiones.)
- **La tarea está limitada por el prefill.** 141K tokens a ~450 tok/s ≈ 300–325 s de los 428–446 s, con o sin
  concurrencia. En concurrencia los tokens de decode viajan en los lotes de prefill de 2048 de otro slot (~4,4 s cada uno):
  el decode agregado cae de 43 a 15–20 tok/s. El prefill de la iGPU no gana nada con la concurrencia.
- **MTP gana en todos los niveles:** −23 % en secuencia, −10 % con 2 agentes, −3 % con 3, −2 % con 4. Sin MTP la
  concurrencia gana un 19–25 %, pero no alcanza a MTP. Aceptación del borrador 0,76–0,85.
- Ruido: N repite al segundo (438,2 / 438,4); M ±1–3 % (el texto y la caché cambian algo entre pasadas).
- Consecuencia: el tiempo total solo baja con más capacidad de prefill o con menos tokens de prefill. El decode por lotes
  (consejo #2 de Fable) toca a lo sumo los ~100 s de decode no solapado de c4.

### 25-dic 08:21–08:32 — KLD del traspaso NPU → llama.cpp en 129 posiciones (queue-kld.sh, kld_handoff.py)
Acción #4 del consejo de Fable: ¿el estado que entrega la NPU está dentro del ruido del motor? Documentos q2k/q8k/q16k
(handoff/q*/ud). Por variante, distribución top-40 del siguiente token en la posición n (1.er token tras el prompt) y en
n+1..n+128 forzando la continuación greedy nativa (teacher forcing, 1 token por paso sobre el estado de la variante).
KLD frente al prefill nativo de llama.cpp (q4-best-hq4, ub 2048). Volcados nuevos de FLM con mlock y
`vm.compact_unevictable_allowed = 0`. Informe completo en logs/kld/report.md.

| variante (media de 3 documentos, 387 posiciones) | KLD media | KLD mediana | KLD 1.er token (q2k / q8k / q16k) | top-1 igual |
|---|---:|---:|---:|---:|
| suelo: otro proceso, misma config | 0,0000 | 0,0000 | 0 / 0 / 0 | 100 % |
| suelo: mismo prefill en trozos de 1500 (otro reparto de lotes) | 0,0165 | 0,0039 | 0,105 / 0,153 / 0,115 | 91–97 % |
| suelo: ub 512 | 0,0187 | 0,0039 | — | — |
| NPU, pesos de FLM (own) | 0,0438 | 0,0065 | 0,402 / 0,320 / 0,584 | 88–95 % |
| NPU, pesos UD compartidos (shared, 2 ejecuciones) | 0,0398–0,0404 | 0,0051–0,0054 | 0,273 / 0,107 / 0,575 | 89–94 % |
| volcados viejos (24-dic, antes del arreglo) | 0,0461 | 0,0088 | q8k: NaN en las 129 posiciones | |

- **El traspaso no está en el suelo del motor:** 2,2–2,4 × el ruido de reparto de lotes / ub. La mediana casi coincide
  (0,005 frente a 0,004): la diferencia se concentra en pocas posiciones, sobre todo en el 1.er token tras el prompt
  (KLD 0,11–0,58 frente a 0,10–0,15). Del mismo orden que recuantizar los expertos a Q4_K (q4-flmlike: KLD 0,040 frente
  a 0,0185 de suelo, 14-dic; otra métrica, frente a base f32 en wiki).
- Con pesos compartidos el estado es tan bueno como con los pesos de FLM: la pérdida viene del motor de FLM (atención y
  regla delta en bf16 en la CPU, densas en su formato), no de los expertos.
- **El kernel GGUF ya no pierde velocidad:** shared 551–559 / 486–490 / 477–479 tok/s (2K / 8K / 16K) frente a own
  592 / 521 / 495 (−3 a −7 %). El −27 a −33 % del 24-dic era la compactación (fallos de página y esperas), corregida
  con mlock + sysctl. Volcados shared idénticos byte a byte entre ejecuciones, 0 NaN.
- La KL 0,31–0,45 del 24-dic (solo el 1.er token) era sobre todo la del 1.er token, que sigue alta; el volcado viejo de
  q8k estaba corrupto (NaN).
- El llama.cpp actual es determinista entre procesos con la misma config (KLD 0 exacta).

### 25-dic 08:40–09:40 — segunda medida independiente del traspaso NPU → llama.cpp: origen y corrección (kld2.py, statediff.py, queue-kld2{a,b,c,d}.sh)
Método (distinto del de las 08:21): toda variante es un **estado de n−1 tokens** restaurado en el mismo servidor
(`q4-best-hq4`, ub 2048); el último token del prompt y 256 tokens de continuación (teacher forcing) se evalúan siempre
de 1 en 1. La única diferencia entre variantes es el estado. 6 documentos (q2k, q4k, q8k, p12k, q16k, q32k = 1,8K–30K
tokens; código y prosa técnica), 257 posiciones cada uno, top-100. Los estados nativos se hacen con prefill hasta n−2 y
un token solo, para que `rs_pend` = 0 como en el volcado de FLM. Informe: logs/kld2/report.md.

Controles del método:
- El mismo fichero restaurado dos veces: KLD 0 exacta (el recorrido es determinista).
- Estado nativo sin guardar frente al mismo guardado y restaurado sin apéndice: KLD 0,0057 (q2k). Restaurar no es
  neutro; por eso todas las variantes comparadas pasan por fichero. El método de las 08:21 mezclaba las dos cosas y
  además el 1.er token nativo salía de un lote de prefill y el de FLM de un paso de 1 token.
- El layout del traspaso es correcto. La mitad `pool` de idx.k parecía distinta (rel 1,73 = √3) porque con
  `LLAMA_QSA_REP_ROTATE` el nativo solo llena la celda rep de cada grupo de 4; comparada ahí coincide.

KLD frente al estado nativo ub 2048 (media [IC 95 % bootstrap], mediana, top-1 igual):

| estado | docs | KLD media | mediana | top-1 igual |
|---|---:|---:|---:|---:|
| suelo: nativo con GGML_VK_DISABLE_F16 | 4 | 0,0138 [0,011–0,018] | 0,0018 | 94,6 % |
| suelo: nativo en trozos de 1500 | 3 | 0,0168 [0,013–0,021] | 0,0024 | 94,7 % |
| suelo: nativo ub 512 | 6 | 0,0191 [0,016–0,022] | 0,0023 | 94,9 % |
| nativo sin ruta int8 (GGML_VK_DISABLE_INTEGER_DOT_PRODUCT) | 4 | 0,0290 | — | — |
| NPU, pesos de FLM (own) | 3 | 0,0563 [0,046–0,068] | 0,0080 | 92,0 % |
| NPU, expertos UD compartidos (sh) | 6 | 0,0356 [0,031–0,041] | 0,0041 | 93,4 % |
| **NPU, expertos UD + tablas UD (shud, parche nuevo)** | 6 | **0,0280 [0,025–0,031]** | 0,0033 | 93,8 % |

Desde la referencia más precisa (nativo sin int8; q2k, q4k, q8k, q16k): nativo ub 2048 0,024, ub 512 0,026, f32 0,025,
**shud 0,032**, sh 0,038.

Origen de la diferencia:
1. **Tablas de entrada distintas (corregido).** FLM usa su embedding (BF16 en model.q4nx) y su tabla de n-gramas PLE
   (Q8_0, fichero engram de 21,7 GB). El GGUF UD las lleva en IQ4_NL. Diferencia medida fila a fila: token_embd 9–13 %,
   PLE 7–8 %. Compartir los expertos no las tocaba. En el estado: conv de la capa 0 4,1 % → 1,6 %, historia PLE
   6,8 % → 0,14 %, K/V de la última capa 33 % → 31 % (q8k). Los nativos entre sí dan 0 % en las capas 0–1.
2. **Aritmética de la NPU (no corregible sin otro kernel).** Cada producto de la NPU toma las activaciones en
   `bfp16ebs8`: mantisa int8 y un exponente por bloque de 8. El prefill de llama.cpp hace lo mismo a su manera
   (`matmul_q8_0_q8_1`, activaciones int8 por bloque de 32). Frente al nativo sin int8, en la conv de la capa 0 la NPU
   queda a 0,7 % y el prefill de producción a 1,7 %. Son dos aproximaciones distintas de la misma clase.
3. Menores: las escalas Q8_0 de FLM van en BF16 (≤ 0,4 % por bloque); K/V en bf16. Los pesos F32/BF16 (router, conv1d,
   normas) son idénticos a los de UD (mismo multiconjunto de valores).
4. El error es difuso: sobre el estado nativo, solo K/V+idx de FLM da 0,0215 y solo el estado recurrente 0,0218
   (suelo 0,017–0,021 en esos 3 documentos); juntos 0,030. No hay una parte culpable.
5. llama.cpp es caótico con el lote: dos prefills nativos difieren 0 % en la capa 0 y 16–27 % en el K/V de la capa 39.

Solución medida: `patches/flm/qwen4-ud-tables.patch` (opt-in: `Q4M_EMBD_IQ4NL=<gguf>,<offset>` y
`Q4M_PLE_IQ4NL=<gguf>,<offset>`; FLM lee las filas IQ4_NL del GGUF fusionado, offsets 24433700864 y 24719765504).
KLD −21 % (0,0356 → 0,0280), velocidad igual (465–560 tok/s), y el fichero engram de 21,7 GB deja de hacer falta.
Binario de prueba en `fastflowlm/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu_ud/bin`; el de `qwen4_moe_npu` no cambia.

- **Veredicto: no equivalente bit a bit ni dentro del suelo estricto (1,5–2 × el ruido de lote), pero dentro de la
  variación que llama.cpp ya acepta entre sus propias rutas** (quitar su int8 mueve 0,029; la NPU con tablas UD, 0,028).
- Pendiente si se sigue: integrar el parche en `serve.sh`/`install.sh` (montar el GGUF, calcular offsets con gguf-py);
  escalas Q8_0 exactas en FLM (ganancia estimada pequeña); medir en tarea real (agentes.py con y sin NPU) si la
  diferencia cambia resultados.
- No verificado: que los Q8_0 densos de FLM tengan los mismos int8 que los de UD (layout propio; las escalas sí
  coinciden salvo el redondeo a BF16). Estados y volcados borrados por disco (15 GB libres); se regeneran con las colas.

### 25-dic 10:40–12:52 — tarea multiagente: NPU + iGPU frente a la iGPU sola (agentes_hyb.py, queue-agentes-hyb.sh)
Integración (opt-in, `MODE=hybrid`): `serve.sh` con `HYBRID_SLOTS` (slots), `HYBRID_SHARED=1` (expertos compartidos por
memfd con `flm_shared_launch.py --from`, overlay GGUF, tablas UD con `Q4M_EMBD_IQ4NL`/`Q4M_PLE_IQ4NL`, offsets con
`tools/gguf_offsets.py`), `HYBRID_NPU_MAX`, `NPU_BIAS`, `NPU_RATE`, `IGPU_RATE`. `hybrid_proxy.py`: reparto por carga
(cada prompt largo va al motor que lo acabaría antes según los tokens pendientes de cada uno; la NPU en cola, de uno en
uno) y `GET /hybrid?npu=0|1` para apagar la ruta NPU en caliente. `install.sh` aplica `qwen4-ud-tables.patch`.
Medida: `agentes.py` (mismas trazas del 25-dic 00:22), CTX 229376, `-np 4`, MTP, RAM < 60 °C al empezar cada paso.
B = servidor normal sin FLM. I = modo híbrido con la ruta NPU apagada (FLM cargado y parado). H = ruta NPU activa.

| | B (iGPU sola) | I | H tanda 1 (bias 1,0, máx. 32768) | H tanda 2 (bias 1,3, máx. 36864) |
|---|---:|---:|---:|---:|
| 2 agentes (s) | 188,6 / 192,9 | 188,3 / 198,3 / 191,6 / 182,6 | 183,3 / 188,2 | 179,4 / 172,6 |
| 4 agentes (s) | 431,7 / 430,6 | 428,2 / 438,8 / 429,7 / 419,7 | 404,3 / 404,2 | 382,6 / 388,9 |
| prefills en la NPU (c4) | — | — | 1 (20K) | 2 (20K + 14,5K; 22,5K + 34K) |
| fin de los prefills iniciales (c4) | 194–198 s | 194–196 s | 170–171 s | 156 / 205 s |

- **Mejora medida con la tanda 2: −6 % con 2 agentes (176,0 frente a 187,1 s de I) y −9 % con 4 (385,8 frente a 424,7 s);
  frente a B, −8 % y −11 %.** En cada tanda, toda muestra H gana a las I del mismo servidor. 28 pasos, 0 errores,
  0 fallos de la NPU.
- I ≈ B: compartir expertos, fijar núcleos y tener FLM cargado no cuesta tiempo medible.
- Ritmos reales con los dos motores: NPU 292–330 tok/s (más ~2–4 s de convertir y restaurar), iGPU ~415 tok/s.
- El reparto decide por orden de llegada: en el paso 8 la NPU recibió 22,5K + 34K en cola (200 s) y los prefills
  iniciales acabaron más tarde que sin NPU (205 s), pero el total bajó igual porque el decode de los otros no se para
  (suma de tiempos de decode 769 s frente a 933 s).
- Aceptación del borrador con NPU: 0,66–0,88 frente a 0,71–0,89; el borrador MTP empieza vacío tras restaurar.
- Memoria: mínimo 3,6 GiB disponibles con 4 slots de 56K y los dos motores; sin cortes del guardián. Es el límite.
- La NPU solo sirve para el prefill inicial de cada agente (92K de 141K tokens): los turnos siguientes son incrementos
  sobre la caché del slot y FLM no tiene ese estado.
- Pendiente: reparto que mire el tiempo total (no solo el orden de llegada); estado del borrador MTP tras restaurar;
  prefill incremental en la NPU (cargar en FLM el estado de llama.cpp); medir calidad de tarea, no solo KLD.

### 25-dic 13:56–14:20 — fase 0 de la palanca "prefill incremental en la NPU" (PALANCA-npu-incremental.md) — RECHAZADA sin código
Dos medidas y un simulador antes de programar. Scripts: fase0_traspaso.py, fase0_npu.py, fase0_sim.py; logs/fase0/.

1. **Coste fijo del traspaso (fase0_traspaso.py).** llama-server como el de la tarea (q4-best-hq4, `-np 4`, 56K por slot,
   MTP), sin FLM. Volcado Q4MSNAP1 sintético (filas de handoff/q16k.snap repetidas). 4 muestras por celda, mediana / máx.:

| condición del servidor | 20K | 34K | 47K | 47K hasta el 1.er token |
|---|---:|---:|---:|---:|
| libre | 0,62 / 0,70 s | 2,37 / 2,62 s | 2,75 / 3,05 s | 2,89 / 3,17 s |
| otro slot en decode | 2,09 / 2,83 s | 4,68 / 5,96 s | 5,54 / 7,46 s | 5,82 / 7,74 s |
| otro slot en decode y otro en prefill | 5,12 / 6,41 s | 7,85 / 8,27 s | 10,39 / 10,90 s | 19,54 / 19,83 s |

   - Restaurar cuesta poco: 0,16–0,53 s en el servidor a 47K. El tiempo es `flm_state.serialize` (2–8 s a 47K, Python,
     compite por la CPU con llama.cpp) y la espera a los lotes de 2048 de la iGPU: la restauración espera el lote en curso
     (1–4,6 s) y el token siguiente pierde un lote más (7–9 s).
   - Criterio (≤ 5 s a 47K): pasa solo con el servidor libre. Con carga, 5,5–10,4 s.
2. **Prefill real de 47K en la NPU (fase0_npu.py).** Modo híbrido, 4 slots, `HYBRID_NPU_MAX=49152`, otro slot en decode.

| tokens | NPU | ritmo medio | ritmo marginal del tramo | volcar | convertir + restaurar | memoria mínima | decode del otro slot |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20K | 58,6 s | 341 tok/s | — | 0,14 s | 0,85 s | 12,8 GiB | 22,4 trozos/s |
| 34K | 101,5 s | 335 tok/s | 326 tok/s | 0,26 s | 1,60 s | 11,8 GiB | 19,6 |
| 47K | 161,1 / 165,9 s | 292 / 283 tok/s | 218 tok/s | 0,37 / 0,39 s | 2,12 / 2,33 s | 11,6 / 11,5 GiB | 18,7 / 18,1 |

   - `--max-len 49152` cabe (con un solo slot lleno; no medido con los 4 llenos). 0 fallos de la NPU.
   - **Por encima de 34K la NPU hace 218 tok/s; la iGPU hace 423 tok/s en un incremento a 45K.** A 20–34K: 326 frente a ~440.
   - Decode del otro slot: 31,5 trozos/s sin NPU, 18–22 con la NPU trabajando (×1,4–1,7 más lento).
3. **Techo simulado (fase0_sim.py).** Modelo de eventos de agentes.py: lotes de 2048 en la iGPU, 1 paso de decode por lote,
   cola de la NPU, convertir, restaurar y el token posterior. Ajustado a 5 pasadas de hoy (error rms 2,3 %; B/I c4 −2,6 %,
   H c4 +3,3 / −2,6 / −0,6 %). Plan = nº de turnos de cada agente en la NPU; se prueban los 625 planes y los 24 órdenes.

| 4 agentes | mejor plan | total | frente a la iGPU sola |
|---|---|---:|---:|
| iGPU sola | — | 418,4 s | — |
| NPU solo inicial (hoy) | (0, 0, 1, 1) | 378,5 s | −9,5 % |
| NPU incremental | (0, 0, 1, 1): ningún incremento en la NPU | 378,5 s | −9,5 % |
| todos los turnos en la NPU | (4, 4, 4, 4) | 558,9 s | +33,6 % |

   - Con 2 agentes igual: −6,6 % con y sin incremental. Criterio (techo ≥ −14 %; abandonar si < −11 %): **no pasa**.
   - Caso optimista (conversión gratis, sin penalización del borrador MTP, interferencia mínima medida): el incremental
     añade 12 s (−3,7 %) sobre el plan de hoy. En el barrido de interferencia añade 0–8 s.
- **Veredicto: rechazada.** Un incremento de ~4,8K tokens (resultado de herramienta + respuesta generada) tarda 15–22 s en
  la NPU más 3–10 s de traspaso, frente a ~10 s en la iGPU; y mientras la NPU trabaja, la iGPU va más lenta.
- **Lo que el simulador señala como palanca mayor: la interferencia de la NPU sobre la iGPU.** El ajuste pide prefill de la
  iGPU ×1,4 más lento y decode ×1,8 mientras la NPU trabaja (medido hoy: a3 22,5K a 328 tok/s con la NPU activa frente a
  456 sin ella). Sin esa interferencia el plan de hoy daría −21 % en vez de −9,5 % (simulado, no medido). Candidatos a
  medir: núcleos de FLM (`FLM_CPUS`, hoy los 20 hilos), ancho de banda de memoria, atención y regla delta de FLM en CPU.
- Menores, valen también para el modo de hoy: `flm_state.serialize` en C o por filas nuevas (2–8 s → < 1 s); la petición
  tras restaurar pierde un lote de la iGPU (hasta 4,6 s).

### 25-dic 15:00–15:20 — el conversor del traspaso pasa a C++ dentro de `q4m_run` (patches/flm/q4m_run-llama-state.patch)
`q4m_run --serve` escribe él mismo el fichero de slot de llama.cpp (`<key>.bin`) cuando la petición lleva
`llama_streams`; ya no escribe el volcado Q4MSNAP1 ni hace falta `flm_state.serialize` en el proxy. Código en
`tools/q4m_llama_state.hpp` de FLM (bf16 → f16 con OpenMP, una capa en memoria cada vez). El proxy conserva
`flm_state.py` como reserva para un `q4m_run` sin el parche. Modo sin modelo para probar:
`q4m_run --snap2llama in.snap ids.json n_stream out.bin`.

- **Mismo resultado:** fichero idéntico byte a byte al de `flm_state.serialize` en q2k, q8k, q16k (volcados reales) y en
  uno sintético de 47.001 tokens, con `n_stream` 4.
- **Solo el conversor, máquina libre:** 47K tokens en 0,36–0,39 s (Python 1,32 s); 16,8K en 0,13–0,15 s (0,59 s).
- **Traspaso real** (fase0_npu.py, modo híbrido de 4 slots, otro slot en decode; logs/fase0/npu-cpp.*), convertir + restaurar:

| tokens | Python (14:05) | C++ (15:14) | de ello, conversor C++ |
|---:|---:|---:|---:|
| 20K | 0,85 s | 0,31 s | 0,18 s |
| 34K | 1,60 s | 0,55 s | 0,35 s |
| 47K | 2,12 / 2,33 s | 1,49 s | 1,25 s |

  3 prefills, 0 fallos de la NPU. A 47K el conversor tarda 1,25 s bajo carga, 3 veces más que en vacío (una muestra).
- No medido: la condición mala de la fase 0 (otro slot en prefill, 10,4 s con Python). La espera a los lotes de la iGPU
  no cambia con este parche.
- **Aviso sobre la fase 0:** en esta pasada la NPU hizo 47K en 145,7 s (323 tok/s; marginal 34K→47K 285 tok/s), frente a
  161,1 / 165,9 s (218 tok/s marginal) de las 14:05. El ritmo de la NPU con contexto largo varía un 12 % entre pasadas.
  Con el ritmo rápido el simulador da lo mismo: techo −9,8 %, ningún incremento en la NPU. El veredicto no cambia.

### 25-dic 17:36–18:07 — última prueba de la NPU: conversor C++ y FLM solo en los Zen5c — NO LLEGA A LA META
Tarea de 4 agentes (`agentes_hyb.py`), mismo servidor para los cuatro pasos, orden H I I H. Igual que la tanda 2 de la
mañana (bias 1,3, máx. 36864, CTX 229376, `-np 4`, MTP) salvo dos cambios: el conversor C++ (57d1e4f) y
`FLM_CPUS=4-9,14-19`. H = ruta NPU activa, I = apagada. Lanzamiento:
`TAG=hyb3 OUT=logs/agentes-hyb3 PLAN="Y:H:c4 I:c4 I:c4 H:c4" HYB_NPU_BIAS=1.3 HYB_HYBRID_NPU_MAX=36864 HYB_FLM_CPUS=4-9,14-19 ./queue-agentes-hyb.sh`.
Meta fijada antes de medir: −15 % frente a I.

| 4 agentes | muestra 1 | muestra 2 | media | frente a I |
|---|---:|---:|---:|---:|
| I (NPU apagada) | 426,7 s | 420,9 s | 423,8 s | — |
| H (NPU activa) | 387,4 s | 382,8 s | 385,1 s | **−9,1 %** |
| meta | | | 360,2 s | −15 % |

- Mismo resultado que la tanda 2 (385,8 frente a 424,7 s, −9 %). 0 errores, 0 fallos de la NPU.
- Convertir + restaurar: 0,32–3,24 s (por la mañana, con Python, 0,93–10,82 s).
- La NPU baja a 248–259 tok/s con los Zen5c (292–330 con los 20 hilos). En los cuatro prefills: 22,5K y 14,5K por paso.
- Memoria: mínimo 2,2 GiB disponibles (memwatch cada 5 s). El guardián corta en 1,5 GiB.
- Límites: los dos cambios van juntos, sin separar su efecto; la primera H empezó con la RAM a 41 °C y las demás a ~60 °C.
  No se probaron otros repartos de núcleos.
- Revisión del simulador (`fase0_sim.py`): ajusta 5 parámetros a 5 pasadas, y `gamma`, `phi` y `pen` quedan en el máximo
  de su rejilla. Orienta, no demuestra. Sin interferencia (`gamma=1 phi=1`) da −25,1 %, no el −21 % anotado arriba.

### DECISIÓN 25-dic — la NPU se abandona como segundo motor de prefill
- **Motivo:** el ahorro se queda en −9 % con 4 agentes y −6 % con 2. No compensa mantener un segundo motor.
- La NPU no es más rápida que la iGPU, la frena mientras trabaja y solo sirve para el prefill inicial de cada agente.
- Costes: 2,2 GiB de margen de memoria, traspaso no equivalente (KLD 0,028; suelo 0,014–0,019), borrador MTP vacío tras
  restaurar, contenedor, proxy, 4 parches de FLM y un sysctl.
- Lo que se pierde: el decode de un agente mientras otro hace el prefill (19 tok/s con NPU, ~1 sin ella).
- `MODE=hybrid` se queda como opción, sin más trabajo. `normal` sigue siendo el modo por defecto.
- **Revisada el 25-dic 20:00 por el usuario: la NPU sigue.** Ver "25-dic 20:08–20:38" más abajo.
- **Se reabre si** aparece un cambio concreto que quite la interferencia de la NPU sobre la iGPU sin bajar el ritmo de la NPU.

### 25-dic 20:08–20:38 — memoria del modo híbrido: caché de prompts de llama-server apagada — ACEPTADA
El usuario decide seguir con la NPU (uso desasistido; el −9 % le vale) y pide bajar el coste de memoria.
Causa del margen de 2,2 GiB: `--cache-ram` vale 8192 MiB por defecto. llama-server guarda en RAM el estado de cada
prompt que un slot suelta (0,8–2,3 GiB por entrada; 9 desalojos en `logs/agentes-hyb3/1-hyb/server.log`). El proxy ya
devuelve cada conversación a su slot (`id_slot` por prefijo común), así que con agentes ≤ slots esa caché no se lee.
Misma tanda que hyb3 con `HYB_CACHE_RAM=0` (`logs/agentes-hyb4/`, `logs/memwatch-agentes-hyb4.csv`, `logs/procmem-hyb4.log`).

| 4 agentes | muestra 1 | muestra 2 | media | memoria mínima | swap máx. de llama-server |
|---|---:|---:|---:|---:|---:|
| I, caché 8192 (hyb3) | 426,7 s | 420,9 s | 423,8 s | | |
| H, caché 8192 (hyb3) | 387,4 s | 382,8 s | 385,1 s | 2,2 GiB | 4,6 GiB |
| I, caché 0 (hyb4) | 429,4 s | 434,6 s | 432,0 s | | |
| H, caché 0 (hyb4) | 366,2 s | 383,1 s | 374,7 s | **12,1 GiB** | 0 |

- **+9,9 GiB de margen, 0 errores, 0 fallos de la NPU.** H frente a I: −13,3 % (la primera H empezó con la RAM a 39 °C;
  con la H caliente, 383,1 s, −11,3 %). No demuestra que la caché apagada acelere: 2 muestras y una fría.
- Reparto con los dos motores cargados (46 GiB): memfd de expertos 20,7; GTT propia de llama ~15 (densos, KV de 229K,
  buffers); FLM ~7 (anónima 1,7–2,3, BOs 3,1, fichero 2,5–3,4); anónima de llama-server hasta 3,6 (checkpoints).
- `serve.sh`: el modo híbrido pasa `--cache-ram ${CACHE_RAM:-0}`. Coste: con más conversaciones que slots, la que
  vuelve a un slot pisado repite su prefill. `CACHE_RAM=8192` lo recupera.
- `ttm.pages_limit` = 10485760 fijo en `/etc/tmpfiles.d/qwen4-ttm.conf` (se perdió en el reinicio de las 18:48).
- Queda sin tocar: checkpoints de contexto (32 por slot en RAM), buffers de FLM. Con 12 GiB de margen no urgen.
- En curso: porte de los 4 parches de FLM a la 1.0.17 (`patches/flm-1.0.17/`).

### 25-dic 20:45–21:57 — FLM 1.0.17 con nuestros parches — FUNCIONA; SIN GANANCIA MEDIBLE EN LA TAREA; 1.0.16 SIGUE POR DEFECTO
Porte en `patches/flm-1.0.17/` (5 parches; orden: dump-serve, shared-experts, gguf-overlay-configs, ud-tables,
llama-state; reproducen el árbol `fastflowlm-1.0.17/` byte a byte). Binario y xclbin GGUF en
`fastflowlm-1.0.17/flm-dev-kit/FLM_DLL/build/qwen4_moe_npu-patched/bin/`. `install.sh` sin tocar (sigue en 1.0.16).
- `patches/flm/` estaba desfasado frente al árbol `fastflowlm/` (kernel GGUF antiguo; llama-state no aplicaba en limpio).
  El porte parte del árbol real.
- El kernel de la 1.0.17 (op `sx` nuevo) + GGUF no cabía en la memoria de programa de un core (16384 B). Quitado del
  xclbin GGUF: unidades Q4_K de FLM, epílogo silu, una de las dos variantes de `_g_emit6`; scratch de escalas a 512 B.
  Queda 64 B de margen en los cores impares. El xclbin GGUF ya solo vale para expertos compartidos.
- `serve.sh`: `FLM_XCL_DIR` monta los xclbin de otra versión (decode.xclbin cambia; `attn_bfp16c.xclbin` va junto al de prefill).

Validación en la NPU (`queue-shx17.sh`, `logs/shx17-*.log`), expertos compartidos, FLM solo:

| | 1.0.16 (shx3) | 1.0.17 parcheada |
|---|---:|---:|
| q2k | 543 tok/s | 754–781 |
| q8k | 445 tok/s | 611 |
| q16k | 444 tok/s | 489 / 586 |
| `Q4M_EXP_RERUN=1`, capas con diferencias | 0 | 0 |
| volcados repetibles byte a byte | sí | sí |
| KLD frente al nativo UD, 387 posiciones, sin tablas UD | 0,0398–0,0404 | 0,0408 (`logs/kld/s17.json`) |

Tarea de 4 agentes, caché apagada, misma configuración que hyb4 (`logs/agentes-hyb5/`, `logs/agentes-hyb6-17/`, `logs/agentes-hyb6-16/`):

| H, RAM a 58–60 °C al empezar | muestras (s) | media | NPU en la tarea |
|---|---|---:|---:|
| 1.0.16 | 383,1 / 396,1 / 378,3 | 385,8 | 242–264 tok/s |
| 1.0.17 | 379,7 / 368,1 / 380,8 / 386,8 | 378,9 | 302–320 tok/s |
| I (NPU apagada), hyb4 + hyb5 | 429,4 / 434,6 / 426,3 / 437,0 | 431,8 | — |

- **−1,8 % frente a la 1.0.16, dentro del ruido** (rango de 18 s en cada versión). 0 errores, 0 fallos de la NPU, mínimo
  12,1–12,7 GiB disponibles. H frente a I en caliente: −10,7 % (1.0.16) y −12,3 % (1.0.17).
- La NPU va +20 % en la tarea y el total no lo refleja: el proxy reparte por orden de llegada (la NPU recibe 37K–57K
  según la pasada) y sus ritmos (`NPU_RATE`, `NPU_BIAS`) siguen calibrados para la 1.0.16.
- **Decisión:** 1.0.16 sigue por defecto. La 1.0.17 queda lista como opción (`Q4M_BIN` + `FLM_XCL_DIR`).
- **Siguiente palanca que señalan los datos:** el reparto del proxy (equilibrar el fin de los prefills iniciales entre
  los dos motores con los ritmos reales) y el borrador MTP vacío tras restaurar. No medidas.
- Sin validar del porte: pesos propios de FLM con el binario parcheado; KLD con tablas UD; la capa del GGUF sin fusionar.

### 25-dic 22:22 – 26-dic 00:12 — reparto del proxy: decisión conjunta de los prompts que llegan a la vez — GANA; EN CURSO
`tools/hybrid_proxy.py`: los prompts largos que llegan juntos (ventana `--gather`, 0,1 s) se reparten como un grupo.
Se prueban todos los repartos del grupo y gana el de menor coste = máx(cola de la NPU, `bias` × prefill de la iGPU) +
`job` × (prompts en la NPU). El ritmo de la NPU se ajusta solo con lo que informa el motor. La cola de la NPU va
ordenada (`Turn`; `long=1`: el más largo primero). Con el mismo prefijo, un prompt nuevo entra en el slot usado hace
más tiempo (antes, en el de índice más bajo: borraba una conversación en reposo). `GET /hybrid?bias=&gather=&job=&long=`
cambia el reparto en caliente; `agentes_hyb.py` acepta pasos con otra letra y `HYBV_X="bias=..."`.
Antes: cada prompt decidía solo, por orden de llegada (`gather=0&job=0` lo reproduce: variante O).
Tarea de 4 agentes, `HYB_HYBRID_NPU_MAX=36864 HYB_FLM_CPUS=4-9,14-19`, caché apagada, RAM a 58–60 °C al empezar.
N = `bias=2.2`, P = `bias=3`, O = reparto antiguo con `bias=1.3`. Logs: `logs/agentes-hyb7/`, `hyb8-17/`, `hyb9/`.

| 4 agentes | muestras (s) | media | prompts en la NPU | frente a I (431,8 s) |
|---|---|---:|---|---:|
| 1.0.16, O | 397,6 / 370,7 / 393,9 | 387,4 | 14,5K + 20,1K (2 veces); 20,1K + 34K | −10,3 % |
| 1.0.16, N | 378,1 / 372,3 / 378,4 / 383,6 / 383,4 | 379,2 | 20,1K + 34K siempre | −12,2 % |
| 1.0.17, N | 359,0 / 365,9 | 362,5 | 22,5K + 34K | −16,1 % |
| 1.0.17, P | 355,2 / 354,4 / 351,1 | 353,6 | 14,5K + 20,1K + 34K | **−18,1 %** |

| 2 agentes, 1.0.16 | muestras (s) | media | prompt en la NPU |
|---|---|---:|---|
| O | 169,3 / 170,3 | 169,8 | 14,5K |
| N | 174,9 / 170,7 | 172,8 | 20,1K |

- **El plan explica el tiempo.** 1.0.16 con 54K en la NPU: 370,7–383,6 s (6 muestras); con 34,6K: 393,9–397,6 s.
  El reparto antiguo depende del orden de llegada (rango 27 s); el nuevo repite el plan (rango 11 s).
- **Con el reparto nuevo la 1.0.17 sí rinde:** su NPU (310 tok/s frente a 250 con los Zen5c) admite un tercer prompt.
- Con 2 agentes los dos repartos empatan (3 s, dentro del ruido).
- Orden de la NPU con la 1.0.16: largo primero 378,1 / 372,3 / 378,4; corto primero 383,6 / 383,4 (hyb9). Sin cerrar.
- 17 pasadas, 0 errores, 0 fallos de la NPU, mínimo 11,5–12,5 GiB disponibles.
- Valores por defecto de `serve.sh`: `NPU_GATHER=0.1`, `NPU_JOB=5`; `NPU_BIAS` sigue en 1,0 hasta cerrar las medidas.

### 26-dic 00:12 — segundo reinicio por hardware con la 1.0.17 cargada — CAUSA SIN PROBAR; CAJA NEGRA AÑADIDA
- 00:12:18, cola hyb10-17 (FLM 1.0.17 parcheada), en la espera de enfriado entre la pasada 1 (fin 00:11:16) y la 2.
  Los dos motores cargados y parados; 12,6 GiB disponibles; iGPU a 43 °C. Kernel al arrancar:
  `x86/amd: Previous system reset reason [0x08000800]: an uncorrected error caused a data fabric sync flood event`.
- El reinicio del 25-dic 18:48:14 tiene el mismo código: acababa una pasada de la 1.0.16 (18:47:47) y arrancaba la
  1.0.17 de fábrica (`flm1017.py`, `alone-2-17.log` vacío).
- Sin líneas MCE, AER ni IO_PAGE_FAULT antes de caer. AER no lo gestiona el SO (`_OSC`: AER-). Sin tabla BERT.
- Los dos caen en una transición de la NPU (reposo o arranque), no en plena carga. La NPU se suspende sola a los 5 s
  (`power/control=auto`). 1.0.16: ningún reinicio en ~60 arranques del motor; el arranque anterior duró 6 días.
- Mismo código en otros equipos: ROCm/FastFlowLM#1548 (HX 370; AMD apunta a BIOS/AGESA, HMB del SSD o suspensión de
  la NPU) y amd/xdna-driver#1605 (NPU + iGPU a la vez en Strix Halo). Aquí el SSD es un 990 PRO (con DRAM): descartado.
- Equipo: Slimbook EVO15-AI9-STP, BIOS N.1.20GOS03 (07-nov-2025), kernel 7.3.9-200.fc44, amdxdna 0.10.0 del kernel,
  firmware `amdnpu/17f0_10/npu_7.sbin` (linux-firmware 20261124), microcódigo 0xb204037.
- **Caja negra:** `blackbox.py PREFIJO` escribe cada 0,5 s con fsync el estado de energía de la NPU, lo pendiente de
  cada motor, iGPU, relojes, temperaturas y memoria, y el log del kernel en directo (`logs/blackbox-*.csv|kmsg`).
- El usuario decide seguir con la 1.0.17 (00:27). Borrador del comentario para #1548: `ISSUE-1548-comentario.md`.
- Pendiente de probar como remedio (root): `echo on > /sys/bus/pci/devices/0000:66:00.1/power/control`.

### 26-dic 00:29–01:56 — reparto del proxy con la 1.0.17: confirmación y valores por defecto — ACEPTADO
Colas con caja negra: `hyb12-17` (P/Q/I/O, 4 y 2 agentes), `hyb13-17` (valores por defecto), `hyb14-17` (NPU con 20 hilos).
Q = P con el prompt más largo primero en la NPU (`long=1`). H = valores por defecto nuevos de `serve.sh`.

| 4 agentes, FLM 1.0.17, Zen5c para la NPU | muestras (s) | media | frente a I |
|---|---|---:|---:|
| I (NPU apagada), hyb4 + hyb5 + hyb12-17 | 429,4 / 434,6 / 426,3 / 437,0 / 427,1 | 430,9 | — |
| P, corto primero | 355,2 / 354,4 / 351,1 / 353,8 / 347,2 | 352,3 | −18,2 % |
| Q, largo primero | 354,8 / 353,4 | 354,1 | −17,8 % |
| H, valores por defecto | 351,0 / 354,3 | 352,7 | **−18,1 %** |
| H con `FLM_CPUS=0-19` (NPU a 400–422 tok/s) | 357,7 / 355,0 | 356,4 | −17,3 % |

| FLM 1.0.17 | 2 agentes (s) | 1 agente (s) |
|---|---|---|
| I | 196,8 | — |
| O (antiguo) | 169,2 | — |
| P / H | 175,4 / 176,9 / 171,9 | 102,1 (sin NPU: la iGPU acaba antes) |

- **Valor por defecto:** `--npu-bias` pasa a ser el peso extra de la iGPU por cada otra conversación activa:
  w = 1 + 0,67 × (otras conversaciones). 4 agentes → w = 3 (el P medido); 1 agente → w = 1 (va a la iGPU).
  `NPU_BIAS=0.67`, `NPU_GATHER=0.1`, `NPU_JOB=5` en `serve.sh`.
- El orden de la cola de la NPU no cambia el total (352,3 frente a 354,1 s). Se queda el corto primero.
- Dar los 20 hilos a la NPU la sube a 400–422 tok/s y el total no mejora: lo que gana la NPU lo pierde la iGPU.
- Con 2 agentes el reparto no se distingue del antiguo: las 5 muestras con el mismo plan (20,1K en la NPU) van de
  169,2 a 176,9 s. El decode de un mismo turno varía ±10 s según cómo se cruza con el prefill del otro agente.
- 15 pasadas, 0 errores, 0 fallos de la NPU, mínimo 12,0 GiB disponibles.
- **Caja negra, 1 h 26 min con la 1.0.17:** 17 reanudaciones de la NPU desde suspensión, ningún reinicio, ninguna
  línea de error del kernel. Los reinicios siguen sin reproducirse a voluntad.

### 26-dic — borrador MTP vacío tras restaurar — RECHAZADA sin código
Medido en el turno 1 de 112 peticiones (hyb4–hyb9, hyb8-17): tras el traspaso desde la NPU el borrador acierta menos.
Pasos de verificación por token generado (1 − aceptados/generados), iGPU → NPU: a0 0,39 → 0,46; a1 0,27 → 0,37;
a2 0,25 → 0,30; a3 0,25 → 0,36. Son +18 % a +44 % de pasos en un turno de 256–448 tokens: ~1,5–2 s por agente,
~5 s de 352 s (1,5 %) con 3 prompts en la NPU.
- Arreglarlo pide las salidas de la última capa de todo el prompt (la NPU tendría que volcarlas) y pasar la capa MTP
  por el prompt en la iGPU: ~1/40 de un prefill, ~2 s a 34K. Cuesta lo mismo que ahorra, con código en los dos motores.

### 26-dic 01:56–04:24 — prueba de aguante para cazar el reinicio: 20 ciclos por versión — SIN REINICIO
`PLAN="Y:H:c2 ×20"`, valores por defecto, caja negra (`logs/blackbox-soak-17|16.*`, `logs/agentes-soak-17|16/`).
Cada ciclo: tarea de 2 agentes (un prefill de 20,1K en la NPU) y la espera de enfriado (NPU suspendida).

| | duración | reanudaciones de la NPU | reinicios | errores del kernel | 2 agentes: media (rango), n = 20 |
|---|---|---:|---:|---:|---|
| FLM 1.0.17 | 1 h 13 min | 22 | 0 | 0 | 168,5 s (162,1–175,6) |
| FLM 1.0.16 | 1 h 15 min | 22 | 0 | 0 | 172,8 s (169,2–177,0) |

- Desde el reinicio de las 00:12 la 1.0.17 lleva 2 h 39 min cargada y 39 reanudaciones de la NPU sin caer.
  El reinicio no se reproduce con este ciclo. La causa sigue sin probar; la versión de FLM sigue sin poder culparse.
- Dato de paso: con 2 agentes la 1.0.17 gana un 2,5 % a la 1.0.16 (20 muestras por versión, mismo plan).
- 40 pasadas, 0 errores, 0 fallos de la NPU, mínimo 13,8 GiB disponibles.
- Siguiente paso para el reinicio (pide root y decisión del usuario): `power/control=on` en la NPU y BIOS nueva.

### 26-dic 08:14–08:50 — FLM 1.0.17 pasa a ser la versión por defecto del modo híbrido (decisión del usuario) — HECHO
- `install.sh`: `FLM_VERSION=1.0.17`, clon en `fastflowlm-1.0.17/`, 5 parches de `patches/flm-1.0.17/` con marca
  `.qwen4-patch-id`, y copia de `attn_bfp16c.xclbin` junto al overlay GGUF (sin él la atención va a la CPU, sin aviso).
- `serve.sh`: imagen `flm-dev:1.0.17`. Vuelta atrás: `FLM_VERSION=1.0.16 FLM_DIR=$PWD/fastflowlm`.
- `hybrid/Containerfile.*`: la versión es un argumento. Las dos imágenes llevan el mismo XRT (2.25.0-4).
- `agentes_hyb.py` ya no fija el binario de la 1.0.16: usa el de `serve.sh`. El binario de fábrica de la 1.0.17 que usa
  `flm1017.py` está ahora en `build/qwen4_moe_npu-stock/`; `build/qwen4_moe_npu/` es el parcheado.
- El modo por defecto de `serve.sh` sigue siendo `normal`.

| prueba, imagen 1.0.17 | resultado |
|---|---|
| `HYBRID=1 SKIP_MODEL=1 ./install.sh` en un clon limpio, dos veces | compila; la segunda pasada salta los parches |
| pesos propios de FLM (`MODE=hybrid` sin `HYBRID_SHARED`), 8,5K tokens | 5 de 5 en la NPU, 443–491 tok/s, texto coherente |
| expertos compartidos, 4 agentes / 2 agentes | 347,3 s / 174,1 s, 0 errores (`logs/agentes-default17/`) |
| recuperar un dato de un prompt de 8,5K, 9 casos | NPU 1.0.17: 8; iGPU sola: 8; NPU 1.0.16: 9 (vuelta atrás probada) |

- El caso que falla es el mismo en la NPU 1.0.17 y en la iGPU: el modelo toma "la clave del almacén" al final del código por una
  instrucción inyectada y se niega. La 1.0.16 lo contesta. Con una pregunta neutra en la misma posición aciertan las tres.
- Queda validado lo que faltaba del porte: los pesos propios de FLM con el binario parcheado. Sigue sin medir la KLD con
  las tablas UD.

### 26-dic 13:24–13:56 — prefijo compartido entre agentes (queue-agentes-prefijo.sh) — ACEPTADO en MODE=agents (−23,4 %, KLD en el suelo); híbrido: empate, apagado
Idea tomada del motor Magnitude (los forks comparten el prefijo). Prefijo real de OpenCode 1.3.0 (10 herramientas +
prompt de sistema, 19 291 tokens; petición capturada en `~/.cache/qwen4-prefijo/opencode-req.json`) delante del turno 1
de cada agente. `agentes_prefijo.py`, config q4-best-c32-z5-fused, `-np 4`, iGPU sola, `--cache-ram 0`, 4 turnos, ABBA.
B = cada slot hace su prefill; S = un prefill del prefijo en el slot 0, `/slots/0?action=save`, restore en los slots 1–3.

| 4 agentes | muestra 1 | muestra 2 | media | prefill (tok) | 1.er token de cada agente (s) |
|---|---:|---:|---:|---:|---|
| B | 489,1 s | 494,5 s | 491,8 s | 172 K | 66 / 127 / 217 / 266 |
| S | 371,7 s | 373,7 s | 372,7 s (**−24,2 %**) | 94,5 K | 66 / 93 / 138 / 143 |

- Coste de compartir: prefill del prefijo 39 s (19 316 tok), guardar 0,1 s (0,72 GiB), restaurar ×3 0,3 s.
- Los 4 agentes reutilizan el prefijo entero (`cache_n` 19 316). Memoria disponible al final: 14,6 (B) y 13,9 GiB (S).
- Con carpetas de trabajo distintas el prefijo común de OpenCode baja a 126 tokens (la ruta va en la herramienta `bash`).
- `bench_llama.ram_c()` busca ahora los spd5118 por nombre (hwmon 8/9 → 10/11 tras el reinicio de las 11:09).

**15:04–15:34, modo híbrido** (`queue-agentes-prefijo-hyb.sh`, `HYB=1`): el proxy comparte (`tools/hybrid_proxy.py`, clase
`Share`, `--share-min`, apagado por defecto; `GET /hybrid?share=4096`). NPU activa en los dos, expertos compartidos, ABBA.

| 4 agentes, híbrido | muestra 1 | muestra 2 | media | prefills en la NPU | 1.er token del último agente |
|---|---:|---:|---:|---:|---:|
| B (share=0) | 385,8 s | 395,1 s | 390,5 s | 3 | 233 / 228 s |
| S (share=4096) | 385,7 s | 387,7 s | 386,7 s (−1,0 %, ruido) | 0 | 144 / 144 s |

- Sin compartir, la NPU hace 3 prompts enteros. Al compartir, los restos (8–17K sobre 19K cacheados) no cumplen
  `reuse * 4 <= new` y van todos a la iGPU: la NPU queda parada. 0 fallos de la NPU y del prefijo.
- Memoria disponible al final: 10,9 GiB (S) frente a 11,2–11,6 GiB (B).
- El proxy olvida ahora la caché de un slot que el cliente borra o restaura (`Slots.forget`).

**15:35–15:53, texto** (`prefijo_eq.py`, iGPU sola, un agente cada vez, greedy, 256 tokens, A A S S; `logs/prefijo-eq.json`):

| agente | A/A iguales desde el inicio | S/S | A/S |
|---|---:|---:|---:|
| a0 | 368 de 1127 caracteres | 983 | 0 |
| a1 | todo (642) | todo | 153 |
| a2 | 224 de 670 | todo | 92 |
| a3 | todo (782) | todo | 265 |

- Restaurar el prefijo **cambia el texto**: A/S diverge siempre antes que A/A, también donde A/A es idéntico. Causa probable
  (sin comprobar): el prefijo se calcula con otros límites de lote que el prompt entero. a0: A se niega ("I can't write
  this code"), S escribe el código; en los demás son variantes cercanas.
- No cumple la equivalencia greedy; se decide por KLD (abajo), como el parche 0027.

**16:10–16:27, KLD** (`kld_prefijo.py`, método de kld2.py: estado de n−1 tokens por fichero, 257 posiciones de 1 en 1,
top-100, 6 documentos de 1,8K–30K, q4-best-c32-z5-fused; `logs/kld-prefijo/walk.json`). Frente al prefill nativo ub 2048:

| estado | KLD media | mediana | p99 | KLD 1.er token | top-1 igual |
|---|---:|---:|---:|---:|---:|
| control: nativo repetido | 0,0024 | 0,0000 | 0,049 | 0,0230 | 98,4 % |
| suelo: nativo en trozos de 1500 | 0,0174 | 0,0018 | 0,222 | 0,1290 | 94,6 % |
| **prefijo compartido** (60 % inicial, guardar, restaurar, resto) | **0,0136** | 0,0014 | 0,175 | 0,0764 | 95,9 % |

- El camino compartido queda dentro del suelo del motor (0,0168 el 25-dic; f32 0,0138): **sin pérdida, ACEPTADO**.
- El control no da 0 exacto en q2k (0,0065) y q4k (0,0078); en los cuatro documentos de 8K–30K sí.

**16:30–17:03, `MODE=agents ../serve.sh`** (modo nuevo: iGPU sola, `-np 4`, el proxy con `--no-npu --share-min 4096`;
`queue-agentes-prefijo-modo.sh`, `AGENTS=1`, ABBA; `logs/agentes-prefijo-modo/`):

| 4 agentes, MODE=agents | muestra 1 | muestra 2 | media | prefill (tok) | 1.er token del último agente |
|---|---:|---:|---:|---:|---:|
| B (share=0) | 489,7 s | 486,9 s | 488,3 s | 172 K | 267 / 265 s |
| S (share=4096) | 374,1 s | 373,5 s | 373,8 s (**−23,4 %**) | 94,4 K | 144 / 144 s |

- 0 fallos del prefijo. Memoria disponible al final: 15,8 GiB (S) frente a 16,4 GiB (B).
- **ACEPTADO en MODE=agents** (activo por defecto ahí). En `MODE=hybrid` sigue apagado (`--share-min 0`): empate.
- Límites: el prefijo solo se comparte entre prompts que llegan juntos (o después, mientras dure el fichero); con
  carpetas de trabajo distintas OpenCode solo comparte 126 tokens; sin medir con Pi ni con subagentes de OpenCode.
- Se reabre en híbrido si la NPU toma un prompt entero mientras la iGPU hace el prefijo.
