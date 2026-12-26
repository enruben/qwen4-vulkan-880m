<!-- Borrador para https://github.com/ROCm/FastFlowLM/issues/1548. NO publicado. Revisar antes de enviar. -->

Same reset signature here on a different Strix Point laptop, so one more data point. Two resets in about six hours,
both with `0x08000800`:

```
x86/amd: Previous system reset reason [0x08000800]: an uncorrected error caused a data fabric sync flood event
```

**Machine**

| | |
|---|---|
| Laptop | Slimbook EVO 15 (EVO15-AI9-STP), Ryzen AI 9 365, 64 GB DDR5 |
| BIOS | N.1.20GOS03 (2025-11-07) |
| OS / kernel | Fedora 44, 7.3.9-200.fc44 |
| NPU driver / firmware | in-tree amdxdna 0.10.0, `amdnpu/17f0_10/npu_7.sbin` from linux-firmware 20261124 |
| CPU microcode | 0xb204037 |
| SSD | Samsung 990 PRO 1TB (has DRAM, no Host Memory Buffer) |
| NPU runtime PM | `power/control=auto`, `autosuspend_delay_ms=5000` |

**Caveat first: this is not a stock FLM setup.** I run a prefill-only runner built from `flm-dev-kit` (not `flm serve`)
next to llama.cpp on the iGPU (Vulkan), in a container with `--network none`. The second reset happened with a locally
patched 1.0.17 build. The first one happened while an unpatched 1.0.17 dev-kit runner was starting. So I can't offer a
stock reproducer yet, and I'm not claiming FLM is the cause.

**What I saw**

| | Reset 1 | Reset 2 |
|---|---|---|
| When | 18:48:14 | 00:12:18 |
| NPU engine | 1.0.16 run had ended 27 s earlier; a 1.0.17 runner was starting | 1.0.17 loaded, idle |
| iGPU | idle | idle (llama.cpp loaded, 43 °C, 4 W) |
| Time since the last NPU job | 27 s | 62 s |
| Memory available | not logged | 12.6 GiB, flat |

- Both resets came **while the NPU was idle or changing state**, not during a prefill. With a 5 s autosuspend delay the
  NPU was in, or just leaving, runtime suspend both times. That fits lead 2 in your list (NPU runtime suspend) and the
  note in amd/xdna-driver#1605 about the first NPU request after an idle period.
- No `mce`, `AER`, `Deferred error` or `AMD-Vi: IO_PAGE_FAULT` lines before either reset. The firmware keeps AER
  (`_OSC: ... AER- DPC-`), and there is no BERT table, so nothing else survives the reset.
- The same machine did about 60 engine starts and several hours of NPU prefill (up to 34K tokens per prompt, with the
  iGPU prefilling at the same time) on 1.0.16 over six days with no reset. Both resets fall in the ~10 engine starts
  made with 1.0.17 loaded. Two events are too few to blame the version.
- Lead 4 (SSD Host Memory Buffer) doesn't apply here: the 990 PRO has its own DRAM.

**After the second reset** I ran the same machine for 4 more hours with a logger that writes one fsync'ed line every
0.5 s (NPU `runtime_status` and D-state, runtime PM counters, pending work on each engine, iGPU load and power, memory
clocks, temperatures) plus `journalctl -kf` to disk: 2 h 39 min with 1.0.17 loaded (39 NPU runtime resumes) and
1 h 15 min with 1.0.16 (22 resumes). No reset, and no error line in the kernel log. So I can't reproduce it on demand.

**What I'm doing next**

- The logger stays on for every run. If it resets again I'll post the last seconds.
- Then one change at a time: `power/control=on` for the NPU first, then asking the vendor for a newer AGESA.

Happy to run a debug driver or firmware, or a stock `flm serve` soak with a given model and prompt, if that helps.
