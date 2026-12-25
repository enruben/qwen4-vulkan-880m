| fuente | variante | doc | KLD media | KLD mediana | KLD p99 | KLD 1.er token | top-1 igual | Δ logprob de S (media abs.) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| main | split | q2k | 0.0168 | 0.0042 | 0.110 | 0.1050 | 97 % | 0.062 |
| main | own | q2k | 0.0408 | 0.0088 | 0.402 | 0.4022 | 95 % | 0.087 |
| main | shared1 | q2k | 0.0515 | 0.0090 | 0.427 | 0.2734 | 89 % | 0.121 |
| main | shared2 | q2k | 0.0497 | 0.0085 | 0.369 | 0.2695 | 89 % | 0.111 |
| main | oldshared | q2k | 0.0485 | 0.0090 | 0.342 | 0.2695 | 89 % | 0.109 |
| main | split | q8k | 0.0114 | 0.0005 | 0.084 | 0.1530 | 96 % | 0.035 |
| main | own | q8k | 0.0460 | 0.0023 | 0.544 | 0.3203 | 91 % | 0.100 |
| main | shared1 | q8k | 0.0259 | 0.0015 | 0.266 | 0.1065 | 94 % | 0.072 |
| main | shared2 | q8k | 0.0259 | 0.0015 | 0.266 | 0.1065 | 94 % | 0.072 |
| main | oldshared | q8k | — | — | — | — | 0 % | — | 129 posiciones no finitas (todas)
| main | split | q16k | 0.0213 | 0.0082 | 0.115 | 0.1154 | 91 % | 0.069 |
| main | own | q16k | 0.0447 | 0.0087 | 0.338 | 0.5843 | 88 % | 0.112 |
| main | shared1 | q16k | 0.0437 | 0.0086 | 0.377 | 0.5753 | 89 % | 0.118 |
| main | shared2 | q16k | 0.0437 | 0.0086 | 0.377 | 0.5753 | 89 % | 0.118 |
| main | oldshared | q16k | 0.0437 | 0.0086 | 0.377 | 0.5753 | 89 % | 0.118 |
| proc2 | native | q2k | 0.0000 | 0.0000 | 0.000 | 0.0000 | 100 % | 0.000 |
| proc2 | native | q8k | 0.0000 | 0.0000 | 0.000 | 0.0000 | 100 % | 0.000 |
| proc2 | native | q16k | 0.0000 | 0.0000 | 0.000 | 0.0000 | 100 % | 0.000 |
| ub512 | native | q2k | 0.0178 | 0.0054 | 0.116 | 0.0614 | 96 % | 0.057 |
| ub512 | native | q8k | 0.0195 | 0.0007 | 0.249 | 0.4370 | 95 % | 0.059 |
| ub512 | native | q16k | 0.0189 | 0.0052 | 0.135 | 0.1350 | 95 % | 0.064 |

Media de los 3 documentos:
  main:split: KLD media 0.0165, mediana 0.0039 (387 posiciones)
  main:own: KLD media 0.0438, mediana 0.0065 (387 posiciones)
  main:shared1: KLD media 0.0404, mediana 0.0054 (387 posiciones)
  main:shared2: KLD media 0.0398, mediana 0.0051 (387 posiciones)
  main:oldshared: KLD media 0.0461, mediana 0.0088 (258 posiciones, 129 no finitas)
  proc2:native: KLD media 0.0000, mediana 0.0000 (387 posiciones)
  ub512:native: KLD media 0.0187, mediana 0.0039 (387 posiciones)
