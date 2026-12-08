# ECG runtime benchmark — 2026-10-22

KIT_PSE84_AI, CM55 400 MHz, GCC ARM 14.2.1, Release. 512 balanced ECG windows, 8 warmups.

| Variant | Mean / p95 inference (ms) | CM55 peak RAM bound (KiB) | Flash load (KiB) | Accuracy | F1 | Status |
|---|---:|---:|---:|---:|---:|---|
| Baseline TFLM | 64.209 / 65.255 | 522.50 | 612.61 | 99.609% | 0.996078 | measured on MCU |
| DeepGate Engine | — | — | — | — | — | No Cortex-M55 compiler artifact. SDK graph export failed; int8 TFLite candidate prepared. |
| DEEPCRAFT Studio native C | 45.361 / 45.531 | 44.20 | 319.93 | 99.609% | 0.996078 | measured on MCU |

KiB = 1024 bytes. Timing is MCU IMO-clocked SysTick elapsed time, excluding preprocessing, IPC and UART.
RAM is a conservative CM55 firmware bound: allocated static sections + observed newlib heap-break highwater + painted stack highwater. It includes RAM code/vectors and allocator overhead; other cores are excluded.
Flash is the sum of file-backed CM55 ELF load segments in external flash, including the 1 KiB image header. The same profiling harness is included in both measured builds.

Best **measured** choice: **DEEPCRAFT Studio native C**. The DeepGate engine is not ranked without a compiled target artifact.

Studio native C is 1.42× as fast on this model/input set.
Baseline allocates 512 KiB for its arena but reports 34.8125 KiB used. Most RAM reduction reflects this existing oversized allocation; it is not solely a compiler memory-planning improvement.
Studio 5.14 generates standalone CPU C here. Ethos-U55 acceleration was NOT used. The new DEEPCRAFT Model Converter dcmc is absent; its exact NPU workflow is provided separately.

DeepGate fallback input is fully int8 TFLite. Its **host LiteRT**, not DeepGate-engine, accuracy is 99.414% and F1 0.994106. These figures are deliberately excluded from the engine table.
The dg 0.15.2 SDK rejects the unchanged Conv1D/BatchNorm graph with: `residual add input 0 is not a per-tensor dequant: bn1_running_var`. No dg.Flatten substitution, retraining, or silent baseline fallback was applied.

The dataset labels mean R present/absent, not arrhythmia types. Evaluation/calibration samples are disjoint, but training-checkpoint split provenance is unavailable; these are dataset-subset metrics, not patient-held-out or clinical accuracy.

Artifacts: `optimization/artifacts/results/*/report.json`, `measurements.json`, archived `firmware.elf`, and dataset/model manifests.
