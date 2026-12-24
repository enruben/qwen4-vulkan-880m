# FLM (NPU) para el traspaso de prefill

Lo que usa el modo híbrido está fuera de `optim/` desde el 15-dic: `hybrid/Containerfile.{runtime,dev}`,
`patches/flm/q4m_run-dump-serve.patch` (volcado + bucle `--serve`), `tools/flm_state.py` y `tools/hybrid_proxy.py`.
`HYBRID=1 ./install.sh` construye las imágenes, clona FastFlowLM v1.0.16 en `fastflowlm/`, aplica el parche y compila
`q4m_run`. `flm-q4m_run-dump.diff` es el parche de los experimentos (solo `--dump` y `Q4M_WAIT=1`).

- La NPU necesita la IOMMU encendida (quitado `amd_iommu=off` el 14-dic; copia en `/etc/default/grub.orig-iommu`).
- Pesos de FLM en `~/flm-models` (`flm pull qwen4:35b-a3b`); los scripts de `optim/` los montan desde ahí.
