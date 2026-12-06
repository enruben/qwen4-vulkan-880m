# THEORY — techos de Qwen4-35B-A3B (UD-Q4_K_XL) en la 880M

Hardware: igual que `../optim/THEORY.md`. GEMV medido 82 GB/s (q8_0); MoE GEMM n=512 2,5 TFLOPS práctico.
Tamaños: `logs/ceiling-tensors.txt` (cabeceras GGUF; el script cuenta el shard 1 dos veces, aquí dividido entre 2).

Arquitectura (GGUF): 40 capas + 1 capa MTP (nextn). 30 Gated DeltaNet + 10 Qwen Sparse Attention (16 Q / 2 KV, d 256,
indexer top-k 2048). MoE 256 expertos, 8 enrutados + 1 compartido, FFN 512. Hidden 2048. Hyper-connections (`hc_*`).
Tabla engram `per_layer_token_embd` 11,52 GB IQ4_NL (shard 2): solo get_rows de 128 valores por token y capa.

## Bytes por token (decode c1, 40 capas, sin MTP)

| Componente | GB/token |
|---|---:|
| Expertos enrutados: 21,41 GB × 8/256 (Q4_K/Q5_K gate-up, Q5_K/Q6_K down) | 0,669 |
| Experto compartido + router (F32) | 0,217 |
| DeltaNet: `attn_qkv_gate` Q8_0 0,802 + `ssm_out` 0,268 + resto | 1,078 |
| Atención dispersa (q, out, k, v, indexer) | 0,310 |
| Hyper-connections (`hc_*`, Q8_0/Q5_K) | 0,356 |
| PLE (`ple_key/value`) | 0,042 |
| LM head (Q6_K, vocab grande) | 0,417 |
| **Pesos** | **3,09** |
| Estado DeltaNet f32: 30 × 32 cabezas × 128² × 4 B, lectura + escritura | 0,126 |
| KV atención dispersa: 10 capas × top-k 2048 × 2 KiB + claves del indexer (≈2,5 KiB × ctx) | 0,04 + 0,0026 × ctx/1K |

Los densos pesan más que los expertos: Q8_0 en DeltaNet y en las hyper-connections. Es el primer sitio a mirar.

## Techos

| Contexto | GB/token | Decode c1 techo (82 GB/s) | Prefill práctico (2,45 TFLOPS) |
|---:|---:|---:|---:|
| 512 | 3,26 | **25,2 tok/s** | ~360 |
| 16K | 3,30 | **24,8** | ~340 |
| 48K | 3,38 | **24,3** | ~310 |

- Decode casi plano con el contexto: la atención dispersa lee como máximo 2048 posiciones. Inkling cae de 19,4 a 12,7.
- Prefill: ≈3,4 B parámetros activos (contando LM head) → ≈6,8 GFLOP/token lineales, más atención. Estimación gruesa.
- Frente a Inkling (4,12 GB/token, techo 19,4): techo de decode +30 %, no el doble que estimé antes de ver los tensores.
- MTP (1 capa, en el GGUF): techo con aceptación media A ≈ 25,2 × (1+A) / (1 + coste del borrador). Sin medir.

## Corrección 06-dic 21:30
- La columna "prefill práctico" (50 % del pico medido) era pesimista: el best da 403 (16K) y 334 (48K), por encima.
  Techo duro: ~7,2 GFLOP/token a 4,9 TFLOPS (mejor GEMM medido) ≈ 680 tok/s a 16K, ~620 a 48K. Realista, con los expertos a
  2,5 TFLOPS (MoE GEMM medido) y el resto a 4,9: ≈ 560 tok/s.
- Decode con MTP: techo = tok/paso ÷ (GB/paso ÷ 82 GB/s). Paso de 3 tokens ≈ densos 2,42 GB + expertos únicos ~1,2–1,3 GB +
  borrador ~0,26 GB + estado/KV ~0,17 GB ≈ 4,05–4,25 GB → 49–52 ms. Prosa (~1,9 tok/paso) ≈ 39 tok/s; 16K/48K (~2,9) ≈ 55–57.
- A 48K, FA lee todo el contexto con máscara: el término de KV real es mayor que el de la tabla (top-k 2048) hasta arreglarlo.

