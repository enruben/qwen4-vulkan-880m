# PLAN — reentrenar la cabeza MTP de Qwen4 para encadenar (estilo FastMTP), en este portátil

Fecha: 2026-12-06. Estado: plan, sin empezar. Registro de resultados: `PLAN.md`.

## 06-dic 13:00 — antes de entrenar: ya hay borradores publicados (prioridad sobre este plan)
1. **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`, 395 M, 5 capas): borrador por bloques, propone hasta 7 tokens en una
   sola pasada. AL a temp 1,0 (8 verificados): GSM8K 5,5; HumanEval 4,5; MT-Bench 2,8. GGUF Q8_0 de 411 MB
   (`foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`, `--spec-type draft-dflash2 -md`). En una Intel Arc B70 con Vulkan:
   +35–80 % en código y mates con n_max 2–4; en prosa, empate. Nuestro pin a274a39 ya trae el soporte (incluye 59b7165).
2. **CodeMTP** (`beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP`): la cabeza MTP reentrenada con autodestilación (= este plan,
   hecho con 4,8 M tokens de código en una Blackwell). Aceptación offline 0,84 / 0,49 / 0,18 / 0,05 → 0,83 / 0,65 / 0,51 /
   0,38; +17 % multilingüe en llama.cpp. GGUF de borrador BF16 (3,76 GB): `-md ... --spec-type draft-mtp`. Entrenada con la
   semántica de vLLM: usar `LLAMA_MTP_HNORM_GLOBAL=1`. Pipeline: github.com/beanscrack/qwen4-35b-a3b-codemtp.
- Coste local del plan propio: el cuello es generar el corpus (4,8 M tokens a ~29 tok/s ≈ 46 h), no entrenar.
- Orden: probar 1 y 2 con `acc_pos.py` + bench. Solo si ninguno gana, volver a este plan (reutilizando el pipeline de beanscrack).

## Objetivo
Subir la aceptación del borrador MTP, sobre todo en las posiciones 2 y 3, para que mtp2/mtp3 ganen también en prosa.
Es sin pérdida: el objetivo verifica cada token, así que la salida conserva su distribución. Solo cambia la velocidad.

## Punto de partida (06-dic, `logs/acc_pos.jsonl`, muestreo temp 1,0, hnorm global)
- Aceptación condicionada por posición: 0,707 / 0,484 / 0,306. Tokens por paso con n_max 3: 2,15 (vLLM publica 2,25).
- Velocidad en prosa: mtp1 29,1 tok/s; mtp2 28,4; mtp3 ~24. En texto predecible, mtp2 35 frente a 31.
- El módulo MTP está entrenado para 1 paso desde el estado del tronco. Encadenado recibe su propia salida y falla más.
- Referencia FastMTP (Red Hat, Qwen3-Next): 0,897 / 0,719 / 0,476 → 0,912 / 0,776 / 0,616; hasta 1,25× de velocidad.

## Ganancia esperada (estimación)
| supuesto tras entrenar (cond. 1 / 2 / 3) | mtp1 | mtp2 | mtp3 |
|---|---|---|---|
| hoy 0,71 / 0,48 / 0,31 | 29,1 | 28,4 | ~24 |
| 0,75 / 0,60 / 0,45 | ~29,8 | **~30,5** | ~29,4 |

- En prosa, +3–6 % (mtp2). En texto predecible y en turnos de agente, +15–20 %.
- Más si el corpus propio (castellano, código) sube también la 1.ª posición. El techo práctico sigue en ~37 tok/s.

## Qué se entrena
- Módulo MTP: 859 M parámetros en el GGUF (`blk.40.*`). Expertos: 805 M (256 × 3 × 2048 × 512).
- **Fase A (base):** se entrena todo menos los expertos: fc_embedding/fc_hidden (eh_proj), normas, atención QSA
  (q, k, v, o, normas, indexer), hyper-connections (hc_attn, hc_ffn, hc_head), router y experto compartido. Unos 54 M.
  Los expertos, el embedding y la LM head quedan congelados. La LM head debe ser `output.weight`, porque d2t copia sus filas.
- **Fase B (solo si A se estanca):** LoRA r=16 en los expertos.
- Punto de partida: pesos BF16 originales del módulo `mtp.*`. Son 31 tensores en los shards 31–33 de `Qwen/Qwen4-35B-A3B`.
  Se leen por rango HTTP (~1,7 GB), sin bajar los shards enteros.

## Datos (autodestilación)
1. **Prompts:** varios miles y variados (código, castellano, inglés técnico, razonamiento). Fuente por decidir (abajo).
   Los 12 prompts de `acc_pos.py` quedan fuera del entrenamiento: son el conjunto de validación.
2. **Generación:** el propio Qwen4 Q4 responde con `llama-server -np 4`, MTP activo y el muestreo recomendado
   (temp 1,0, top-p 0,95, top-k 20; thinking low y none). Una noche: ~1–1,5 M tokens. Primero medimos 10 min el ritmo real.
3. **Volcado de rasgos:** se repasa cada conversación con prefill (~400 tok/s, ~1 h por millón) y se guarda por posición:
   - h del tronco antes del mezclador final, 4 × 2048 en BF16 (16 KB por token);
   - la distribución del objetivo tras top-k 20 y top-p 0,95: ids y probabilidades de los 20 candidatos.
     Con top-k 20 esto es la distribución exacta que verifica el servidor, no una aproximación.
   - Los logits del MTP de llama.cpp en una muestra pequeña, para la prueba de paridad.
   Herramienta nueva en C++ (`llama_get_embeddings_nextn_ith` + logits). Disco: ~20 GB por 1,2 M tokens.
   Ventaja: h sale del tronco Q4 real, el mismo que verá el borrador en uso.

## Modelo de entrenamiento (PyTorch)
- Piezas de `transformers/models/qwen4_exp/modeling_qwen4_exp.py`: capa de decodificador (atención QSA, MoE,
  GatedResidual). HF no trae el MTP (`_keys_to_ignore_on_load_unexpected = mtp.*`); el ensamblado sigue el de vLLM
  (`vllm/models/qwen4_exp/nvidia/mtp.py`): norma global de h sobre hc·n_embd, fc_hidden por flujo + fc_embedding
  con peso 1, la capa, y el mezclador final (multi-flujo para el paso siguiente, un flujo para la LM head).
- Secuencias de ≤ 2048 tokens. Con presupuesto del indexer de 2048 tokens, la atención QSA selecciona todo y equivale a
  atención causal densa. Lo comprobamos con un test antes de usarlo.
- **Encadenado exacto, como en la inferencia:** el paso k de una cadena que empieza en t atiende a las claves base
  (entradas con h del tronco, posiciones ≤ t) y a las claves de su propia cadena en los pasos 2..k. Es lo que hace
  llama.cpp con la KV del borrador (seq_rm tras verificar). Se implementa con una máscara de bloques [L × 3L].
- Pérdida: entropía cruzada blanda contra la distribución top-20 del objetivo, en 3 pasos, con pesos 0,51 / 0,31 / 0,18
  (FastMTP, beta 0,6). Logits del borrador sobre el vocabulario d2t de 64K, el mismo que se usa en inferencia.
- Coste: ~1 GFLOP por token y paso (MTP activo ~60 M + LM head 64K) → ~3 GFLOP por token.
  - iGPU con ROCm (gfx1150): ~1000 tok/s → ~20 min por época de 1,2 M tokens.
  - CPU (Zen 5, AVX-512 BF16) si ROCm falla: ~130 tok/s → ~2,5 h por época. Sigue cabiendo en el finde.
- Memoria: expertos congelados 1,6 GB + LM head 256 MB + activaciones. No convive con llama-server (37 GB): fases en serie.

## Exportación
- Nuevos tensores a Q5_K, el mismo tipo que hoy, con `ggml_quantize_chunk` de libggml vía ctypes.
- Copia del shard 1 con `blk.40.*` cambiados; el resto se copia byte a byte. Los shards originales no se tocan.
  Son 20 GB más en disco.
- Paridad tras exportar: logits del MTP de llama.cpp con el GGUF nuevo frente al modelo torch.

## Puertas (si una falla, se para o se cambia de camino)
| puerta | criterio | si falla |
|---|---|---|
| G1 PyTorch en la 880M | matmul BF16 correcto y > 2 TFLOPS | entrenar en CPU |
| G2 paridad inicial | torch frente al MTP de llama.cpp con los mismos h: argmax igual > 99 %, KL < 1e-3 | corregir el modelo; no entrenar |
| G3 aceptación offline inicial | E[p_obj(argmax q)] en validación ≈ aceptación medida del servidor (±0,02) | revisar el encadenado y la máscara |
| G4 tras 1.ª época | +3 puntos en la posición 2 (validación) | parar o pasar a la fase B |
| G5 en el servidor | `acc_pos.py` mejora; bench prosa ≥ +2 % sobre 29,1 y dec16K no baja | descartar; el GGUF original sigue |

## Calendario (finde, el portátil libre)
| fase | duración | GPU |
|---|---|---|
| F0 entorno: venv con PyTorch ROCm, pesos BF16 de `mtp.*`, G1 | 1–2 h | no (prueba corta) |
| F1 herramienta de volcado + modelo torch + G2/G3 sobre 2 conversaciones | 3–4 h | poco |
| F2 generación del corpus | noche, ~8 h | sí |
| F3 volcado de rasgos | ~1,5 h | sí |
| F4 entrenamiento, 2–3 épocas, validación cada N pasos | 1–8 h (GPU/CPU) | sí o no |
| F5 exportación, paridad, `acc_pos.py`, bench A/B mtp1/2/3, calificación 48K | ~1,5 h | sí |

## Riesgos
- ROCm en gfx1150: soporte justo. Plan B: CPU, más lento pero viable.
- Reimplementación: el riesgo principal. Lo cubren G2 y G3 antes de gastar horas de entrenamiento.
- Sobreajuste a mi corpus: validación con prompts que no se entrenan. La salida nunca cambia; solo la velocidad.
- Disco: quedan 70 GB. Rasgos ~20 GB + shard nuevo 20 GB + PyTorch ~5 GB. Al terminar, borrar los rasgos.
- La cuantización Q5_K puede comerse parte de la ganancia: G5 lo mide sobre el GGUF real.

## Decisiones pendientes del usuario
1. Fuente de prompts: datasets públicos de instrucciones (descarga de HF), prompts propios locales, o una mezcla.
2. PyTorch: venv con la rueda ROCm de pytorch.org (sin root, ~4 GB), o `python3-torch` de Fedora (dnf, con root).
3. Volumen: 1,2 M tokens de corpus (~20 GB de rasgos) o menos si prefieres guardar disco.
