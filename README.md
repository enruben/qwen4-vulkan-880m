# Qwen4-35B-A3B en la Radeon 880M

Optimización de inferencia de `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_XL) con llama.cpp Vulkan en este portátil.
Proyecto separado de Inkling (`~/Documentos/inkling`). Comparte con él el clon de llama.cpp y el lock de GPU.

## Estructura
- `optim/`: registro y arnés.
  - `PLAN.md`: registro con fecha de cada experimento, cifras y veredicto.
  - `THEORY.md`: techos.
  - `best-config.json`: configuración ganadora.
  - `ledger.jsonl`: una línea por run.
  - `configs/`, scripts `queue-*.sh`, `bench_llama.py`, `prof_*.py`, `equiv_q4.py`, `acc_es.py`, `make_d2t.py`.
  - `patches-*.diff`: parches del motor (el último, `patches-qwen4-fuse.diff`, incluye todos).
  - `d2t/`: GGUF extra con el vocabulario recortado del borrador MTP. No va en git; se regenera con `make_d2t.py`.
- `llama.cpp/`: worktree en la rama `qwen4-opt` (base a274a39 + `patches-qwen4-fuse.diff`). Es el motor de `best-config`.
- `llama.cpp-ref/`: a274a39 + `patches-qwen4-mtp.diff` (eh_proj y d2t, sin fusiones). Referencia de equivalencia.
- `llama.cpp-master/`: origin/master 4066b9d sin parches (comparación de motor del 05-dic, rechazada).

## Uso
```bash
cd optim
python3 bench_llama.py run configs/q4-mtp1-fuse.json --long 49152   # la mejor configuración
```
Medir solo en el modo de medida: `throughput-performance` + EC 3, Brave cerrado, enchufado. Las colas toman
`/tmp/inkling-hillclimb.lock`: una sola tarea de GPU a la vez, también frente a las colas de Inkling.

## Recompilar el motor
```bash
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON
cmake --build build --target llama-server -j 12
```
