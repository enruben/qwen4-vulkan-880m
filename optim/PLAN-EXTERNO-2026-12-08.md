# Plan de optimización *lossless* — Qwen4-35B-A3B (Vulkan, Radeon 880M)

Basado en el análisis del repo `enruben/qwen4-vulkan-880m` (parches `0001–0025`, `optim/PLAN.md`, `optim/THEORY.md` y perfiles reales `optim/logs/decprof4-32k.txt`, `ppprof-shapes-16k.txt`, `ppprof-shapes-48k.txt`, `sptime-best.txt`).

**Restricción estricta:** 100 % *lossless* en calidad de salida (mismos pesos y cuantización del modelo objetivo; cualquier cambio en el borrador queda verificado por el objetivo con muestreo exacto; cambios en shaders del objetivo validados frente a CPU en `test-backend-ops` y equivalencia greedy en `equiv_q4.py`).

---

## Diagnóstico: por qué aún hay margen real frente al "límite teórico"

* **Dónde sí estáis cerca del techo:** en la verificación de decode (`n=4`), las GEMV densas grandes (`attn_qkv_gate`, LM head) ya van a **80–83 GB/s** sobre el techo medido de **~82 GB/s** de DDR5-5600, y las microfusiones sueltas de ops de 2–3 µs ya están en meseta.
* **Dónde NO estáis cerca del techo:**
  1. **Prefill (~445–493 tok/s ≈ 3,3 TFLOPS efectivos vs 7,0 TFLOPS en `int8` WMMA y 17,8 TFLOPS de pico FP16 WMMA):** en los perfiles hay trabajo completamente muerto en `graph_mtp`, un **10,2 % del prefill** corriendo en escaneo secuencial a **0,52 TFLOPS** (`GATED_DELTA_NET`), **~10 GB/ubatch** de viajes inútiles F32→`q8_1`, una máscara densa de **168–256 MB** que se escribe y se reescanea en atención dispersa, **256 MB** de `IM2COL` para una conv1d de kernel 4 y desperdicio por padding en tiles `BN=64` de `MUL_MAT_ID` y en el 5.º tile de `m=260`.
  2. **Decode (~40 tok/s código / ~30 tok/s prosa):** no hace falta vencer a los 82 GB/s; hay dos escapatorias *lossless*:
     * Recortar a la mitad el **impuesto del MTP** (`draft` 10,2 ms + `catch-up` 3,6 ms = **13,8 ms/paso ≈ 17,5 % del decode**).
     * Subir los **tokens aceptados por paso** por encima de ~3,0 en programación agéntica sin pagar 3,4 ms/token de borrador (extendiendo el parche 0020 más allá de 4 columnas + borrador híbrido *suffix/n-gram* + CodeMTP).

> Nota: este plan **excluye deliberadamente** todas las palancas ya probadas y rechazadas en `optim/PLAN.md` (`--backend-sampling`, `MAX_NODES_PER_SUBMIT`, `FUSE_SYNC` sin recorte de FFN/FA, `d2t` 32K, muestreo probabilístico, DFlash2, `blk.40` entero en Q5_K sin imatrix, barrido global `RM_STDQ`/`WG`/`BN`/`BK_STEP`, `gate_up` `m=1024`, `hc_gate+HC_PRE` en epílogo WMMA, SwiGLU en `quantize_q8_1`, carga condicional de escala `q8_0`, indexer vec por LDS, ajustes al escaneo secuencial de GDN).

---

## Resumen ejecutivo y orden de ejecución

| Fase | Palanca | Objetivo | Ganancia estimada | Esfuerzo | Riesgo numérico |
|---:|---|---|---:|---|---|
| **1** | **#1 MTP KV-only (`n_outputs == 0`)** | Prefill + Decode | **+3,5–4,8 % PP / +3,0–3,7 % DEC** | Muy bajo | Bit-exacto |
| **2** | **#8 Impuesto del borrador (`d2t` Q4_K/Q3_K + muestreo 64K + `index_share`)** | Decode | **+3,5–5,5 % DEC** | Bajo | 100 % lossless (solo borrador) |
| **3** | **#2 Conv1D directa (`ple_conv1d`) + #3 `CONCAT` en `SSM_CONV`** | Prefill + GTT | **+2,6 % PP / −256 MiB GTT** | Bajo | Bit-exacto |
| **4** | **#9 Parche 0020 a 8 cols + Híbrido Suffix/N-gram + `p_min` escalonado** | Decode agéntico | **+15–30 % DEC código** | Medio | 100 % lossless (verificado por objetivo) |
| **5** | **#5 `HC_POST_GATE_RMS_NORM_MUL` → `q8_1` directo + caché `q8_1`** | Prefill | **+3,5–4,5 % PP** | Medio | Bit-exacto |
| **6** | **#6 Sparse FA directa desde `TOP_K` (matar `TOP_K_MASK`)** | Prefill inc. 32–64K | **+2,5–4,0 % PP inc. / −256 MiB GTT** | Medio | Bit-exacto |
| **7** | **#4 GDN por bloques (WY) con FP16 coopmat escalado o FP32 tiled** | Prefill | **+7,5–8,5 % PP** | Medio-Alto | Validar vs CPU + greedy |
| **8** | **#7 MoE `BN` en cubos + tile `bf16/f32` + `m=260` + #10 HC GEMV split-K** | Prefill + Decode | **+3,5–5,0 % PP / +1,5 % DEC** | Medio-Alto | Bit-exacto |

**Impacto acumulado realista (fases 1–7, sin pérdida):**
* **Prefill:** de ~445–493 tok/s → **~560–610 tok/s** (TTFT incremental 32K–48K de ~8,6 s → **~6,5–7,0 s**).
* **Decode código agéntico:** de ~40 tok/s → **~50–60+ tok/s**.
* **Decode prosa libre:** de ~30 tok/s → **~33–35 tok/s** (más si se añade mini-árbol #9.4).

---

## Bloque 1 — Quick wins estructurales (bajo esfuerzo, bit-exactos)

### #1. Salida temprana "solo KV" en `graph_mtp` cuando `n_outputs == 0`
* **Impacto:** **+3,5–4,8 % prefill** (crece con el contexto) **y +3,0–3,7 % decode**.
* **Evidencia en perfiles (`decprof4-32k.txt`, `sptime-best.txt`, `rejected-mtp-catchup-merge.diff`):**
  * Tanto en el prefill del MTP (`mtp n=2048`: **169,4 ms/grafo** a 16–32K, **204,25 ms/grafo** a 32K) como en el *catch-up* de decode (`mtp n=16`: **2,79 ms GPU / ~3,6–4,0 ms pared**), `common_speculative_process()` mete todos los tokens con `logits = false` (`ubatch.n_outputs == 0`).
  * `blk.40` es la última y única capa del grafo MTP. Cuando `n_outputs == 0`, nadie lee ni `res->t_logits` ni `res->t_embd`: lo único que sobrevive son `cache_k_l40`, `cache_v_l40` y `cache_idx_k_l40` (`kpool_cache.scatter_pooled`).
  * Sin embargo hoy se ejecutan y se descartan: `attn_q` (9,5 ms PP / 0,22 ms CU), `LIGHTNING_INDEXER` (8,8 ms / 0,10 ms), `TOP_K` + `TOP_K_MASK` (12–15 ms / 0,04 ms), **`FLASH_ATTN_EXT` (57–81 ms / 0,26 ms)**, `attn_output` (4,9 ms / 0,11 ms), `HC_POST_GATE`, `HC_FFN` y todo el **MoE de 256 expertos** (~25 ms PP / **1,34 ms = 48 % del catch-up**).
* **Implementación (`src/models/qwen4exp.cpp`, `graph_mtp`):**
  1. Ejecutar `eh_proj` → `hc_attn_pre` → proyecciones `K`, `V`, `indexer_k` → `ROPE(K)` + `SET_ROWS(K, V)` + `kpool_cache.scatter_pooled(...)` (asegurando que todos los nodos de escritura en caché queden en `ggml_build_forward_expand(gf, ...)`).
  2. Si `ubatch.n_outputs == 0` (y no se piden embeddings de salida), **terminar el grafo ahí (`return`)**.
  3. **Extensión limpia:** si `0 < n_outputs < n_tokens`, recortar `cur` y `res_hc` con `ggml_get_rows(..., inp_out_ids)` **antes** de `Q`, `indexer`, `FA`, `wo` y `FFN`. Con eso, la fusión `catch-up + 1.er paso de draft` (que antes no ganaba porque recalculaba atención+FFN de los tokens de catch-up) sí ahorra una lectura completa de `eh_proj` + `hc_attn` (~0,35 ms extra).
  4. Como el *catch-up* pasa de ~2,8 ms GPU a **~0,45 ms GPU**, además se solapa por completo con el ~1,1 ms de CPU (`post`/muestreo).
* **Verificación:** `equiv_q4.py` 4/4 bit-exacto; `acc_pos.py` idéntico; `bench_llama.py` A/B 2 rondas intercaladas (RAM < 60 °C).

### #2. Conv1D depthwise directa para `ple_conv1d` (eliminar `IM2COL` + `MUL_MAT f16 m=1 k=4`)
* **Impacto:** **+1,3 % prefill**, **+0,25 % decode**, **−256 MiB de GTT pico**.
* **Evidencia (`decprof4-32k.txt`):** `IM2COL f32[4,2048,8192]` (**33,4 ms/ubatch**, 1,0 %) + `MUL_MAT f16 m=1 n=2048 k=4 batch=8192` (**14,6 ms**, 0,4 %) = **48,0 ms/ubatch (1,4 % del prefill)** y **0,20 ms/paso** en decode.
* **Problema:** infla un tensor de 64 MB a **256 MB** (`IM2COL`) solo para aplicar un filtro depthwise de 4 coeficientes y luego leer esos 256 MB en una `MUL_MAT` diminuta.
* **Implementación:** shader directo `conv_1d_dw` en Vulkan (o fusión `IM2COL + MUL_MAT` cuando `k=4, m=1`), leyendo los 64 MB una vez y escribiendo 64 MB una vez (576 MB → 128 MB de tráfico DRAM, ~48 ms → ~1,6 ms).
* **Verificación:** `test-backend-ops`, `equiv_q4.py` bit-exacto, `bench_llama.py` A/B.

### #3. Fusionar `CONCAT` del estado conv dentro de `CONT_SSM_CONV_SILU`
* **Impacto:** **+1,3 % prefill**, **+0,4 % decode**.
* **Evidencia (`decprof4-32k.txt`):** `CONCAT` son **46,6 ms/ubatch (1,3 % del prefill)** y **0,33 ms/paso** en decode. En las 30 capas DeltaNet se copian los 64 MB de `qkv` solo para anteponer 3 tokens (96 KB) de `conv_state`.
* **Implementación:** añadir un binding opcional `conv_state` a `ssm_conv.comp` (patrón `CONCAT + CONT + SSM_CONV + SILU`) de modo que `t < d_conv - 1` lea de `conv_state` y `t >= d_conv - 1` lea directo de `qkv` con el stride `nb00` ya soportado por el parche 0011. Elimina 3,84 GB/ubatch de DRAM.
* **Verificación:** `test-backend-ops` (`SSM_CONV`), `equiv_q4.py` bit-exacto (cuidando la rama de replay con caché).

---

## Bloque 2 — Grandes palancas de Prefill

### #4. Gated DeltaNet por bloques (representación WY) SIN `bf16` coopmat
* **Impacto:** **+7,5–8,5 % prefill** (la mayor palanca sin tocar de todo el repo).
* **Evidencia (`decprof4-32k.txt`, `PLAN.md` 08-dic 00:20):** `GDN_CACHE_CPY` consume **354,7 ms/ubatch (10,2 % del prefill)** corriendo el escaneo secuencial a **0,52 TFLOPS FP32** porque la versión por bloques de upstream exige `bf16` coopmat y RADV en la 880M reporta `bf16: 0`.
* **Implementación (dos opciones, ambas más precisas que BF16):**
  * **Opción A (recomendada): WY chunked ($C = 32$ o $64$) con FP16 CoopMat dinámicamente escalado + acumulador FP32.**
    * $q$ y $k$ ya están L2-normalizados (`RMS_NORM_SCALE`, $\|q\|_2 = \|k\|_2 = 1$), así que no tienen riesgo de rango en FP16.
    * Para $S$ ($128 \times 128$) y $U$ ($C \times 128$), calcular un escalar por bloque-cabeza `s = max(max_abs, 1e-12) / 16384.0` (1 reducción en LDS), dividir al cargar a FP16 para `coopMatMulAdd(..., f32_acc)` y multiplicar el acumulador FP32 por `s`.
    * Ventajas: **10 bits de mantisa (8× más preciso que BF16)**, cero overflow/underflow y corre sobre los **17,8 TFLOPS FP16 WMMA** de la 880M.
  * **Opción B (alternativa sin FP16): WY chunked en FP32 puro con GEMM en teselas.**
    * RDNA 3.5 tiene 4,45–8,9 TFLOPS FP32; incluso a 3,0–3,5 TFLOPS es **6× más rápido** que los 0,52 TFLOPS del escaneo secuencial y estrictamente más preciso que BF16.
  * En ambas opciones: el bloque triangular intra-chunk $(I + \text{strict\_lower}(\text{diag}(\beta) \Gamma \odot K K^T))^{-1}$ de tamaño $C \times C$ se resuelve en LDS en FP32 (1 wave por cabeza-bloque, coste despreciable).
* **Ganancia esperada:** 30 capas GDN de 355 ms → ~60–90 ms/ubatch (**−265 a −295 ms/ubatch**).
* **Verificación:** `test-backend-ops` (`GATED_DELTA_NET`) contra referencia CPU con tolerancia estricta en longitudes 64..2048 + `equiv_q4.py` + `bench_llama.py` A/B (16K, 32K, 48K, agujas 3/3).

### #5. Fusionar `quantize_q8_1` dentro de `HC_POST_GATE_RMS_NORM_MUL` + caché de `q8_1`
* **Impacto:** **+3,5–4,5 % prefill**.
* **Evidencia (`decprof4-32k.txt`):** `HC_POST_GATE_RMS_NORM_MUL` son **189,9 ms/ubatch (5,4 % del prefill)** (78 despachos × 2,43 ms). Escribe 64 MB de `norm_out` en F32 que **solo** consume `MUL_MAT q8_0 m=260 k=8192`, la cual los vuelve a leer enteros para cuantizarlos a `q8_1` (34 MB) — **128 MB desperdiciados × 78 = 10 GB/ubatch**.
* **Por qué sí rinde (al contrario que la fusión rechazada `hc_gate + DSV4_HC_PRE`):** no toca el shader WMMA. Dentro del kernel de norma (que ya tiene la fila normalizada en registros y es 100 % memory-bound), cada **wave32 equivale exactamente a 1 bloque `QK8_1` de 32 floats**: `subgroupMax` en registros sin barreras extra y escritura directa en `q8_1`. En `ggml_vk_mul_mat`, si el tensor de entrada tiene ya su versión `q8_1` pre-escrita (buffer asociado en `ctx`), se salta `quantize_q8_1`.
* **Complemento:** cachear el buffer `q8_1` de `src1` dentro de un grafo cuando varias `MUL_MAT`/`MUL_MAT_ID` comparten exactamente la misma entrada (`ffn_norm` se cuantiza hoy hasta 4 veces por capa para `gate_exps`, `up_exps`, `gate_shexp` y `up_shexp`; `attn_norm` 3 veces para `q`, `k`, `v`).
* **Verificación:** `test-backend-ops`, `equiv_q4.py` **bit-exacto** (el `q8_1` generado es idéntico bit a bit al de `quantize_q8_1`), `bench_llama.py` A/B.

### #6. Atención dispersa directa desde los índices `TOP_K` (eliminar `TOP_K_MASK` y la máscara densa)
* **Impacto:** **+2,5–4,0 % prefill incremental a 32K–64K**, **+0,4 % decode a 48K–64K**, **−256 MiB GTT**.
* **Evidencia (`ppprof-shapes-48k.txt`, `patches/0018`, `0021`):**
  * `TOP_K` produce `i32[512, 2048]` (**4 MB**).
  * `TOP_K_MASK` los expande a `f16[KV, 2048]` (**168 MB** a 40K, **256 MB** a 64K; **104 ms** en incremental 48K).
  * `flash_attn_sparse_compact` vuelve a escanear esos 168–256 MB enteros para extraer otra vez las posiciones activas.
  * `flash_attn_cm1_flip` vuelve a leer posiciones dispersas de esa máscara de 168–256 MB dentro del bucle interno, contaminando la L2.
* **Implementación:**
  1. Pasar `indexer_top_k` (`i32[512, T]`) directamente a un shader de unión de pools por tile de 4 tokens (`4 × 512 × 4 B = 8 KB` en LDS — **48× menos tráfico** y $O(\text{top\_k})$ en vez de $O(\text{KV})$).
  2. Emitir una lista compacta a granularidad de pool (4× más corta que por token): `uint32_t entry = (pool_id << 4) | tok_mask_4bit`.
  3. En `flash_attn_cm1_flip`, expandir cada pool a sus 4 posiciones KV contiguas y evaluar la máscara de 4 bits + causalidad `pos <= tok_pos` directamente en registros. **Cero `TOP_K_MASK`, cero buffer denso de 256 MB, cero lecturas de máscara a DRAM en FA.**
* **Verificación:** `test-backend-ops` (`FLASH_ATTN_EXT`), `equiv_q4.py`, `bench_llama.py` A/B a 32K/48K/64K.

### #7. Limpieza estructural de MatMuls de prefill
* **Impacto combinado:** **+3,5–5,0 % prefill**.
* **7a. `MUL_MAT_ID` con `BN` en cubos + caché de `count_experts` (`+2,5–3,5 % PP`):**
  * Con `ub=2048`, 256 expertos y 8 usados, la media son **64 tokens/experto** con distribución sesgada. Un `BN=64` fijo desperdicia ~25–35 % del cómputo en tiles parciales (y `BN=32` global perdió en `PLAN.md` porque perjudicaba a los expertos con ≥64 tokens).
  * Usar el mismo patrón de despacho indirecto del parche 0020: enviar bloques completos de 64 al tile `64×64` y las colas restantes (1..63 tokens) a tiles `64×32` (17..63) y `64×16` (1..16).
  * Cachear `expert_count_buf` y `row_ids` entre `gate`, `up` y `down` (hoy se recalculan 3 veces sobre los mismos `ids`).
* **7b. Extender el tile medio 64×64 (parche 0022) y ruta FP16 coopmat a `MUL_MAT bf16` y `f32` (`+1,0–1,5 % PP`):**
  * `decprof4-32k.txt`: `MUL_MAT bf16` (**46,8 ms = 1,3 % PP**, corriendo a solo 2,5–3,0 TFLOPS en `ple_key` e `indexer.q_proj`) + `MUL_MAT f32` (**30,9 ms = 0,9 % PP**, router `ffn_gate_inp`).
  * Parche 0022 solo cambió `tc_mmq_cm1_int_dense` (`int8`), dejando `mul_mm` `bf16`/`f32` en el tile grande 128×128 o ruta escalar. Todo BF16 normal en `[6,1e-5, 65504]` es **bit-exacto en FP16** (10 bits de mantisa > 7): verificar rango de `ple_key`/`ple_value`/`indexer.*` y activar carga BF16→FP16 en LDS + tile 64×64 en RDNA3 ≤16 CU.
* **7c. Evitar el 5.º tile vacío en `hc_*_down_inject` (`m=260, k=8192`, `+0,7–0,9 % PP`):**
  * `260 = 4×64 + 4`: el 5.º tile de 64 filas hace todo el bucle `k=8192` leyendo `B` entero para tirar 60 de 64 filas (**~33 ms/ubatch desperdiciados**). Separar las 4 filas de `inject` a un kernel ligero de 4 filas (o leerlas junto al último tile sin relanzar `64×64`).

---

## Bloque 3 — Romper la meseta en Decode

### #8. Recortar el impuesto del borrador MTP (10,2 ms → ~5,5–6,5 ms/paso)
* **Impacto:** **+3,5–5,5 % decode** en todos los casos (adicional al +3,0–3,7 % del punto #1). **100 % lossless** (solo toca el borrador; el objetivo verifica cada token).
* **Evidencia (`decprof4-32k.txt`, `sptime-best.txt`):** el borrador cuesta **10,2 ms/paso** (3 × 3,4 ms).
* **Subpalancas (medir cada una con `acc_pos.py` + `bench_llama.py`):**
  1. **Cuantizar SOLO la cabeza LM `d2t-64k` del borrador (`Q6_K` → `Q4_K`, `IQ4_XS` o `Q3_K`):** hoy cuesta `1,31 ms × 3 = 3,93 ms/paso` (41 % del draft). `Q4_K` (75 MB) ahorra ~1,25 ms/paso; `Q3_K` (57 MB, ya usada con éxito por sybil-solutions en Qwen4) ahorra ~1,85 ms/paso.
  2. **Muestreo directo sobre los 64K logits del borrador:** hoy se pagan `FILL 248K` (17 µs) + `SET_ROWS` (19 µs) + `PAD 248K` (49 µs) + `TOP_K 248K` (70 µs) + lectura CPU de 1 MB × 3 pasos. Muestrear los 64K logits (256 KB) directamente y mapear solo el ID ganador por `d2t[idx]` en CPU ahorra **~0,5–0,7 ms/paso** (tokens idénticos).
  3. **Reutilizar la selección del indexer en los pasos 2 y 3 del borrador (`index_share_for_mtp_iteration` de vLLM):** los pasos 2 y 3 del borrador reutilizan los top-512 pools del paso 1 (+ el nuevo token recién propuesto). Ahorra **~0,35–0,60 ms/paso** a 32K–64K.
  4. **Cuantizar SOLO los 805M de expertos de `blk.40` (CodeMTP) a `Q4_K`/`Q5_K` CON `imatrix`**, manteniendo atención, HC y `eh_proj` (54M) en `Q8_0` (el rechazo previo en `PLAN.md` cuantizó toda la capa sin `imatrix`). Ahorra ~0,4 ms/paso.

### #9. Subir tokens aceptados por paso a coste de borrador ~0 (rompe el techo algorítmicamente)
* **Impacto:** **+15–30 % decode en código agéntico** (y +10–15 % en prosa con 9d). **100 % lossless.**
* **9a. Extender el parche 0020 (`mmv_id_compact`) de 4 a 8–12 tokens:**
  * En `PLAN.md` (08-dic 08:55), `n_max = 4` perdió −22 % porque con 5 tokens la verificación salía del parche 0020 (`MMV_ID_LIST_MAX_COLS = 4`) y volvía a leer cada experto 5 veces.
  * **Solución sencilla:** en `mmv_id_compact.comp`, si un experto aparece en `c > 4` huecos, emitir entradas troceadas de hasta 4 columnas (p. ej. 6 → una entrada de 4 + una de 2) — o añadir pipelines de `NUM_COLS = 6, 8` para expertos muy repetidos — soportando hasta 8–12 tokens en verificación sin caer del parche 0020.
* **9b. Borrador híbrido Suffix-Automaton / N-gram Prompt-Lookup + CodeMTP (`common/speculative.cpp`):**
  * En sesiones agénticas con 32K–48K de código (`read_file`, ediciones, firmas C++, llamadas JSON a herramientas), tramos largos aparecen literalmente en el contexto o en los últimos tokens generados.
  * Un índice de sufijos / n-gramas en CPU cuesta **< 50 µs (0 ms de GPU)** frente a 10,2 ms de 3 pasos MTP. Cuando encuentra un match fuerte (≥4 tokens), propone **6–8 tokens** de golpe a coste cero; cuando no hay match, delega en CodeMTP (o prolonga con sufijo los tokens propuestos por CodeMTP).
  * Verificar 8 tokens solo lee los 2,42 GB densos una vez (~68–72 ms total, **0 ms de draft** en aciertos → ráfagas de 80–110 tok/s).
* **9c. Umbrales `p_min` escalonados por posición con `n_max = 5..6`:**
  * Una vez resuelto 9a, sustituir el `p_min = 0,35` plano por un umbral creciente por posición (p. ej. `[0.0, 0.35, 0.45, 0.65, 0.78]`). Así en prosa no se paga nunca un 4.º/5.º paso, y en código predecible se capturan 4–6 tokens/paso.
* **9d. Mini-árbol de especulación (2 ramas en posición 1 o top-2 en la hoja):**
  * *Top-2 en la última posición* no exige ramificar el estado de Gated DeltaNet.
  * *2 ramas en posición 1* (6 nodos totales: cadena principal de 3 + 2.º candidato en pos 1 + 1 continuación) solo necesita 1 copia extra del estado GDN de 2 MB/capa (60 MB) y sube la aceptación de pos 1 en prosa de ~70 % a ~85 %.

### #10. Cerrar los últimos ~3 ms de verificación + ajustes de sistema
* **10a. Ajuste por forma (no global) de `MUL_MAT_VEC` en las dos matrices HC lentas (`+1,5 % DEC`):**
  * `decprof4-32k.txt`: `m=260, k=8192` va a **65,5 GB/s** (`2,81 ms`) por desequilibrio de ola en 12 CUs (~65 WGs = `5×12 + 5`, 7 CUs ociosas en la última ola) → **split-K (×2 o ×4)** cuando `m <= 512 && k >= 4096`.
  * `m=8192, k=256` va a **67,8 GB/s** (`2,67 ms`) porque solo tiene 8 bloques `q8_0` por fila → WG de 32 hilos / más filas por WG solo para `k <= 512`.
* **10b. Pre-bloque DeltaNet consolidado en decode (`+1,5–2,0 % DEC`):**
  * Fusionar `CONCAT + SSM_CONV + SILU` + `RMS_NORM_SCALE` (q/k) + `SIGMOID/SOFTPLUS_MUL` (beta/g) en un único kernel `gdn_pre` por capa elimina ~360–400 despachos pequeños por paso (~1,2–1,5 ms/paso).
* **10c. Sistema (requiere root, ya identificado en `PLAN.md`):**
  * `fan.sh max` / base refrigerada: evita el recorte térmico de DDR5 a 80 °C (**−40 %** sostenido).
  * Subir `ttm.pages_limit` (30,8 → 48 GiB) + los ~512 MiB de GTT ahorrados por #2 y #6 → desbloquea `-ub 4096` (**+2–3 % prefill**).
  * Tensor contiguo de claves agrupadas QSA (nota final de parche 0025): −0,2 ms/paso a 32K–48K.

---

## Reglas de validación por fase (para ejecutar con Claude)

Para cada fase, antes de aceptarla en `best-config.json`:
1. **Microbench + corrección:** `test-backend-ops` en modo test (frente a CPU) y perf para todo shader nuevo o modificado.
2. **Equivalencia lossless:**
   * Cambios en shaders/grafo objetivo: `equiv_q4.py` 4/4 idéntico (y mismo proceso sin checkpoints si se prueba en 16K).
   * Cambios en borrador/especulativa: `acc_pos.py` (12 prompts × 512) + verificación de agujas 3/3.
3. **A/B extremo a extremo:** `bench_llama.py` con 2 rondas intercaladas (control-candidato-control), `COOL_PHASE_C=60` (RAM < 60 °C antes de cada fase larga, sin `clamscan-weekly.service` activo), midiendo `dec_short`, `pp16K`, `agent_32768` (t1/t2/TTFT/código) y `agent_49152`.
4. **Conmutador de control:** cada parche nuevo con variable de entorno para poder hacer A/B limpio sobre el mismo binario.
