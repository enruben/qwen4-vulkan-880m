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
