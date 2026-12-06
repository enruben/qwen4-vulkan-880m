# Qwen4-35B-A3B en la Radeon 880M: notas de trabajo

Notas internas del hill-climb (en castellano). La versión pública, con instalación y resultados, está en el
[`README.md`](../README.md) de la raíz; los parches publicados están en [`patches/`](../patches/).

Optimización de inferencia de `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_XL) con llama.cpp Vulkan en este portátil.
Proyecto separado de Inkling (`~/Documentos/inkling`). Comparte con él el clon de llama.cpp y el lock de GPU.

## Progreso
Prefill y decode en tok/s, de la base a `best-config.json` (media de las corridas A/B de `optim/ledger.jsonl`).

| Paso | prefill 16K | dec corto | dec 16K | dec 48K |
|---|---|---|---|---|
| **Base** (llama.cpp a274a39 sin parches) | 415 | 21,2 | 20,1 | 18,9 |
| Activar MTP (predice 1 token extra) | 370 | 26,5 | 27,3 | 26,1 |
| Parche eh_proj 2D | 386 | 26,6 | 27,6 | 26,2 |
| Tabla d2t 64K | 385 | 27,1 | 29,0 | 27,7 |
| 2 fusiones de ops pequeñas | 387 | 27,9 | 29,9 | 28,1 |
| 4 fusiones más | 393 | 28,1 | 29,9 | 28,5 |
| Leer cada experto una vez al verificar | 397 | 29,0 | 30,9 | — |
| Fusiones finales (fuse9) | 406 | 29,1 | 30,7 | 29,0 |
| **Best**: cabeza MTP CodeMTP injertada, 2.º token si p ≥ 0,35 | **406** | **29,8** | **37,5** | **35,9** |
| Total vs base | −2 % | +40 % | +87 % | +90 % |
| Perfil de poca memoria: best + `--lazy-mode on` (−10,7 GiB) | 404 | 29,6 | 36,9 | 35,6 |
| **Best actual**: poca memoria + sin dedup de 3 tokens en expertos down (dd3k) | 403 | 29,9 | 37,0 | — |
| **Publicado**: `install.sh` en checkout limpio (2 rondas A/B frente a la base, 06-dic 21:31) | 404 | 29,9 | 37,0 | 29,4–36,2 |

- La celda «—» indica que ese paso no tiene medida a 48K.
- Fila «Publicado»: el dec 48K mide 30 tokens y depende de la aceptación de esa respuesta (1,0 y 0,71 en las dos rondas).
  Base en la misma cola: 414,7 / 21,2 / 20,1 / 19,0. Equivalencia greedy con dd3k: IGUAL 4/4. Memoria 29,0 frente a 37,9 GiB.
- Con τ 0,35 la respuesta corta a 48K acepta el 2.º token casi siempre (con τ 0,5: 29,4).
- Perfil de poca memoria: la PLE (10,7 GiB, en la CPU) se lee con mmap perezoso. Usa 28,9 GiB frente a 39,7 GiB; la salida es idéntica.
- CodeMTP: cabeza MTP reentrenada por beanscrack (autodestilación), injertada en Q8_0 con `optim/codemtp_shard.py`.
- Las corridas A/B a 16K varían ±0,4 tok/s.
- El MTP baja el prefill un 11 %. Las fusiones recuperan casi todo.
- El best usa 1,8 GiB más de memoria que la base.

- Prioridad desde el 06-dic: velocidad para programación agéntica (contexto largo). Plan y techos en `PLAN.md` (STATUS 21:30).

## Estructura
- `optim/`: registro y arnés.
  - `PLAN.md`: registro con fecha de cada experimento, cifras y veredicto.
  - `THEORY.md`: techos.
  - `best-config.json`: configuración ganadora.
  - `ledger.jsonl`: una línea por run.
  - `configs/`, scripts `queue-*.sh`, `bench_llama.py`, `prof_*.py`, `equiv_q4.py`, `acc_es.py`, `make_d2t.py`.
  - `acc_pos.py`: aceptación del borrador por posición. `codemtp_shard.py`: shard que sustituye `blk.40` por CodeMTP.
  - `PLAN-FASTMTP.md`: plan de reentrenar la cabeza MTP (aparcado: CodeMTP ya lo hace).
  - `patches-*.diff`: parches del motor (el último, `patches-qwen4-cmtp.diff`, incluye todos).
  - `tools-moe-overlap.diff`: casos temporales de test-backend-ops y llama-eval-callback (solape de expertos).
  - `d2t/`: GGUF extra con el vocabulario recortado del borrador MTP. No va en git; se regenera con `make_d2t.py`.
- `llama.cpp/`: worktree en la rama `qwen4-opt` (base a274a39 + `patches-qwen4-cmtp.diff`: d00febd más los conmutadores hnorm, p_min_from y override de shard, sin commit). Es el motor de `best-config`.
- `llama.cpp-fuse2/`: worktree de referencia para los A/B (rama `qwen4-fuse2-ref`, ahora en eac40ba).
- `llama.cpp-ref/`: a274a39 + `patches-qwen4-mtp.diff` (eh_proj y d2t, sin fusiones). Referencia de equivalencia.
- `llama.cpp-master/`: origin/master 4066b9d sin parches (comparación de motor del 05-dic, rechazada).

## Uso
```bash
cd optim
python3 bench_llama.py run configs/q4-clean.json --long 49152   # la build publicada (serve.sh de un checkout limpio)
```
Medir solo en el modo de medida: `throughput-performance` + EC 3, Brave cerrado, enchufado. Las colas toman
`/tmp/inkling-hillclimb.lock`: una sola tarea de GPU a la vez, también frente a las colas de Inkling.

## Recompilar el motor
```bash
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON
cmake --build build --target llama-server -j 12
```
