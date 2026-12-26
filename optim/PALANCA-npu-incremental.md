# Siguiente palanca: prefill incremental en la NPU

> **Estado: RECHAZADA en la fase 0 (25-dic 14:20), sin código.** Números completos en `optim/PLAN.md`,
> entrada "25-dic 13:56–14:20". Scripts: `fase0_traspaso.py`, `fase0_npu.py`, `fase0_sim.py`. Logs: `optim/logs/fase0/`.
>
> | criterio de la fase 0 | umbral | medido | resultado |
> |---|---|---|---|
> | traspaso a 47K tokens | ≤ 5 s (abandonar si > 8 s) | 2,8 s libre; 5,5 s con decode; 10,4 s con prefill | pasa solo con el servidor libre |
> | techo simulado, 4 agentes | ≥ −14 % (abandonar si < −11 %) | −9,5 %, igual que el modo de hoy | no pasa |
>
> - El mejor reparto simulado no manda ningún incremento a la NPU. Con 2 agentes ocurre lo mismo (−6,6 %).
> - Causa: por encima de 34K tokens la NPU hace 218 tok/s y la iGPU 423 tok/s. Un incremento de ~4,8K tokens tarda
>   15–22 s en la NPU más el traspaso, frente a ~10 s en la iGPU.
> - `--max-len 49152` cabe en memoria (mínimo 11,5 GiB con un slot lleno). Restaurar cuesta 0,2–0,5 s; el tiempo del
>   traspaso es `flm_state.serialize` (2–8 s) y la espera a los lotes de la iGPU.
> - Siguiente palanca que señalan los datos: la interferencia de la NPU sobre la iGPU (decode del otro slot de 31,5 a
>   18–22 trozos/s, medido; prefill de la iGPU ×1,4 más lento, ajustado). Sin ella el modo de hoy daría −21 % (simulado).
>
> - 25-dic 18:07: la NPU se abandona como segundo motor (`optim/PLAN.md`, "DECISIÓN 25-dic").
>
> El plan original sigue debajo, sin cambios.

Fecha: 25-dic-2026. Rama de partida: `master` (f0abf70). Historial: `optim/PLAN.md`, secciones del 25-dic.

## Objetivo

Bajar el tiempo de la tarea multiagente (`agentes.py`) más allá del −6 % / −9 % medido hoy.
Meta: **−15 % con 4 agentes** frente a la iGPU sola (≤ 366 s; hoy 386 s con NPU, 425–431 s sin ella).

## Por qué esta palanca

- Hoy la NPU solo hace el prefill inicial de cada agente: 92K de los 141K tokens de la tarea.
- Los turnos 2–4 (49K tokens, incrementos de 2–6K) van siempre a la iGPU, porque FLM no tiene el estado de ese agente.
- Mientras la iGPU hace un prefill, el decode de los demás agentes se para (~1 tok/s). Con la NPU sigue a ~20 tok/s.
- FLM ya tiene la pieza clave: `model::load(snapshot)` continúa una secuencia desde un volcado (`qwen4_moe_host.hpp`).

## Idea

FLM guarda en disco su volcado de cada agente. En el turno siguiente lo carga, hace el prefill de lo nuevo
(respuesta generada + resultado de herramienta, 2,3–6,5K tokens) y entrega el estado completo a llama.cpp.

```
turno k del agente A, slot s:
  proxy  → q4m_run: {base: s.snap, ids: prompt completo}
  q4m_run: load(s.snap) → forward(tokens nuevos) → save → s.snap
  proxy  : flm_state.serialize(s.snap) → POST /slots/s?action=restore → llama.cpp procesa 1 token
```

Solo vale si el turno anterior de ese agente también pasó por la NPU (el volcado existe y su prefijo coincide).
Si no, el turno va a la iGPU como hoy.

## Fase 0: comprobar antes de programar (medio día)

Dos medidas baratas que deciden si se sigue.

1. **Coste fijo de un traspaso largo.** Medir convertir + restaurar un estado de 47K tokens con las herramientas
   actuales (`flm_state.serialize`, `/slots/N?action=restore`). Hoy: 1,9–3,9 s con 14–20K tokens.
   Criterio: ≤ 5 s a 47K. Si pasa de 8 s, el incremento medio (4K tokens ≈ 10 s en la iGPU) no compensa.
2. **Techo con los ritmos reales.** Un script que simule la tarea con los ritmos medidos (NPU 292–330 tok/s,
   iGPU ~415, decode parado durante los prefills de la iGPU) y el coste fijo del punto 1.
   Criterio: el techo simulado da al menos −14 % con 4 agentes. Si da menos de −11 %, se abandona la palanca.

## Fase 1: implementación (2–3 días)

1. **`q4m_run --serve`**: aceptar `base` en `req.json`. Leer el volcado `Q4MSNAP1` del disco, `model::load`,
   comprobar que los tokens del volcado son prefijo del prompt, hacer el prefill del resto y volcar.
   Con expertos compartidos no hay pasadas de 1 token: reutilizar la regla de `dump_state`.
2. **Proxy (`hybrid_proxy.py`)**: guardar por slot el volcado y sus tokens. Nueva condición de ruta:
   el prefijo del volcado cubre el prompt menos el incremento. Borrar el volcado si el slot cambia de agente.
3. **Reparto**: cargar a la NPU solo los tokens nuevos más el coste fijo. Mantener la cola de uno en uno.
4. **Disco**: un volcado ocupa ~31 KB por token (47K tokens ≈ 1,5 GB). Con 4 agentes, ~5 GB en `STATE_DIR`.
   Hay 15 GB libres: comprobar el espacio al arrancar y fallar con un mensaje claro.

No se toca llama.cpp. No cambia el modo normal. Todo sigue siendo opt-in.

## Fase 2: medida (medio día)

- **Tiempo**: `queue-agentes-hyb.sh`, 2 y 4 agentes, tres modos en el mismo servidor: NPU apagada,
  NPU solo inicial (lo de hoy) e incremental. Orden ABBA, dos muestras por celda, RAM < 60 °C al empezar.
- **Calidad**: `kld2.py` sobre un estado construido en dos pasos (inicial + incremento) frente al nativo.
  Hoy un paso da KLD 0,028 con suelo 0,014–0,019.
- **Memoria**: `memwatch` durante los pasos de 4 agentes. Hoy el mínimo es 3,6 GiB.

Criterios de aceptación:

| criterio | umbral |
|---|---|
| tiempo, 4 agentes | incremental gana a "solo inicial" en las dos muestras y da ≤ 366 s de media |
| tiempo, 2 agentes | no empeora frente a "solo inicial" |
| calidad | KLD del estado en dos pasos ≤ 0,035 |
| memoria | mínimo ≥ 3 GiB disponibles, sin cortes del guardián |
| robustez | 0 errores y 0 fallos de la NPU en todos los pasos |

Si falla el tiempo o la calidad: se rechaza y se anota en `PLAN.md` con los números.

## Riesgos

- **Coste fijo por turno.** Cada turno reescribe y restaura el estado entero (1,4 GB a 47K). Es el riesgo principal;
  la fase 0 lo mide antes de escribir código.
- **Calidad acumulada.** El estado del agente pasa a ser siempre el de FLM, también para los tokens que generó
  llama.cpp. Puede subir la KLD respecto a un solo traspaso.
- **Borrador MTP.** Cada restauración vacía el contexto del borrador. Hoy baja la aceptación en el turno 1;
  con esta palanca bajaría en todos los turnos. Puede comerse la ganancia: mirar la aceptación por turno.
- **Memoria.** El margen es de 3,6 GiB. Los volcados van a disco, no a RAM; la caché de página puede competir.
- **Agentes que empezaron en la iGPU.** No tienen volcado y no entran en la palanca. Cubrirlos exige convertir
  el estado de llama.cpp al formato de FLM (inverso de `flm_state.serialize`, con `rs_pend` = 0). Queda fuera
  de este plan; se valora solo si la fase 2 sale bien.

## Coste total y decisión

- Fase 0: medio día. Fase 1: 2–3 días. Fase 2: medio día.
- Ganancia esperada (estimación, sin medir): pasar de −9 % a entre −12 % y −16 % con 4 agentes.
- Recomendación: hacer la fase 0. Es barata y decide con datos si los 3 días siguientes merecen la pena.

## Fuera de este plan

- Reparto que minimice el tiempo total en vez de decidir por orden de llegada (ganancia estimada pequeña).
- Reconstruir el contexto del borrador MTP tras restaurar.
- Activaciones de 16 bits en el kernel de la NPU (semanas, pierde velocidad).
