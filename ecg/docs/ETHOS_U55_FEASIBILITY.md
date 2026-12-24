# Ethos-U55 feasibility — 19 November 2026

The existing 7,984-parameter classifier is compilable for the E84's U55-128.
The original width-4 max-pool leaves a CPU fallback. Replacing it with two
width-2 max-pools removes the fallback without changing the network function,
weights, window, RR inputs, or labels. Device profiling status is recorded below
and in `NEXT_VERSION_RESULTS.md`; compiler cycle estimates are not device timing.

## Official deployment path and local tools

[Infineon's E84 specification](https://www.infineon.com/products/microcontroller/32-bit-psoc-arm-cortex/32-bit-psoc-edge-arm/psoc-edge-e84)
identifies a 400 MHz M55 and Ethos-U55-128, plus a separate M33/NNLite domain.
The [KIT_PSE84_AI guide](https://documentation.infineon.com/psocedge/docs/cci1762693051052)
is the board reference. OpenOCD actually identified PSE846GPS2DBZC4A, revision
B0, KitProg3 2.82.1735, USB-UART COM3; both cores were accessible.

Training and calibration execute on the PC. Conversion freezes/folds batch
normalization, quantizes tensors, and invokes Vela for U55-128. Board inference
uses Infineon ML middleware, TFLM, and its Ethos-U custom operator/driver.
Unsupported operators remain M55 kernels. Normalization, RR construction,
quantization, QRS detection, UART and IPC also remain CPU work.
[Arm's Vela documentation](https://github.com/ARM-software/CMSIS-Ethos-U/blob/main/documentation/doxygen/vela/src/main.md)
describes quantized inputs/weights, CPU fallback, compiler reports and the
distinction between cost-model estimates and silicon measurements.

Installed: Studio/imc 5.14.5788.0; bundled `mtb/tools/ml-coretools` 3.3.0.9920,
TensorFlow 2.19.0, Vela 5.2.0; ModusToolbox 3.9; GCC Arm 14.2.1;
ML middleware 3.4.0.16998. The separate `dcmc` front end was not found in
the inspected installations. Studio does provide a usable conversion backend;
its standalone CPU `imc` output alone does not invoke U55.
The [Model Converter CLI guide](https://developer.imagimob.com/deepcraft-model-converter/model-converter-cli)
documents `dcmc`; this experiment uses the bundled backend's documented
`ml-coretools -c ... -m deploy` CLI and local Keras files.

The [official profiler example](https://github.com/Infineon/mtb-example-psoc-edge-ml-deepcraft-profiler)
supports KIT_PSE84_AI and GCC 14.2.1. Its INT8/INT16x8 and M55/U55 workflow
matches this integration. This experiment uses INT8 activations/weights and
integer biases; INT16x8 remains a separate, untested option. All conversion is
local; no model upload, credentials or cloud account was needed.

## Exact model contract and measured host parity

One physical MLII lead, 360→200 Hz using `resample_poly(5,9)`, 1024 counts/mV.
256 samples cover offsets −128…+127 from R. Population Z-score plus two
broadcast causal RR features give PyTorch `[1,3,256]`; Keras `[1,256,3]` or
equivalent NHWC `[1,1,256,3]`. Three Conv/BN/ReLU/MaxPool blocks use widths
8/12/16 and kernels 7/5/5; flattened channel order is explicitly reordered
before Dense(24)/ReLU/Dense(4). Outputs are logits N/S/V/B, not probabilities.
Mapping: N=`N,e,j`; S=`A,a,J,S`; V=`V,E`; experimental B=`L,R`.

Calibration: 930 windows, at most 24 per training record/class, seed 20261119.
Validation: 7,957 windows from 108/114/118/220. Historical test: 47,149 windows
from the unchanged 21-record split. No test windows enter calibration. The
historical test was used in prior development and is not an independent final
evaluation. All 201/202 recordings remain together in training.

| Export | Float parity on 256 validation probes | Vela placement |
|---|---|---|
| Conv1D | 256/256 classes; max logit error 6.68e-6 | 9 NPU, 1 CPU op |
| Singleton-height Conv2D | 256/256; 6.56e-6 | 8 NPU, 1 CPU op |
| Conv2D, pool4→pool2→pool2 | 256/256; 6.56e-6 | 9 NPU, 0 CPU ops |

The final compiled FlatBuffer contains one `ethos-u` custom operation. The
original 2D FlatBuffer contained U55 / CPU MAX_POOL_2D / U55. Keep default
per-operator cache maintenance during validation. Infineon's
[deployment API guide](https://developer.imagimob.com/deepcraft-model-converter/additional-resources/deployment-api)
describes SOCMEM placement and the optional outer-layer cache optimization;
the latter is not enabled here.

The final U55 binary is 11,520 bytes. Coretools' emulated allocation calculation
requests a 16,384-byte arena. Vela estimates 6.72 KiB NPU-visible SRAM, 9.91 KiB
constant storage, 18,499 NPU cycles and 48,380 total cost-model cycles (0.12 ms).
These exclude application RAM, runtime overhead, UART and the 635 ms post-R wait.

Full host integer CPU parity: validation agreement 7,874/7,957 (98.96%); historical
test 46,805/47,149 (99.27%). V float/INT8 test precision 88.823/88.767%, recall
94.125/93.844%, F1 91.397/91.235%. Quantization loses 9 correctly classified V
beats net. Validation V recall falls from 54/76 to 53/76; precision 29.83→26.63%.
The validation composition is difficult and small for V; test performance must
not be substituted for validation-based model selection. QAT is not triggered
by the 0.28 percentage-point historical recall change; revisit on a larger
independent validation cohort if this trade-off is unacceptable.

## Reproduction

From the `ecg/` folder, choose a new export directory. `python` needs the
research dependencies; `$tf` needs TensorFlow and `tf_keras`. Adjust the
paths if your tools are installed elsewhere:

```powershell
$tf='firmware/.model-converter/Scripts/python.exe'
$core="$env:LOCALAPPDATA/Programs/Imagimob Studio/mtb/tools/ml-coretools/ml-coretools.exe"
$out='results/next-v2-20261119/u55' # use a new directory for a new experiment
python research/beat_classifier/u55.py prepare --output $out
& $tf research/beat_classifier/u55.py keras --output $out
& $core -c "$out/config_2d_pool2.json" -o "$out/compiled_2d_pool2" -m deploy
& $tf research/beat_classifier/u55.py parity --output $out --tflite "$out/compiled_2d_pool2/model_gen_dir/ECGU_int8x8.tflite"
& $tf research/beat_classifier/u55.py inspect --output $out --tflite "$out/compiled_2d_pool2/model_gen_dir/ECGU_vela_int8x8.tflite"
python research/beat_classifier/u55.py install --output $out
```

For original layouts substitute `config_1d.json` or `config_2d.json`. Configs,
sample IDs, dataset/checkpoint hashes, raw compiler logs, allocation report and
host predictions are in `$out`. Failed attempts are retained there. Workarounds
are encoded in `u55.py`: fill backend-required defaults despite schema omissions,
put data keys at parser-expected level, use literal floating-point tolerances,
and remove tf_keras 2.21's unsupported InputLayer `optional` serialization field.
None alters weights. Limit host numerical-library threads on the 16 GB PC.

Fresh CPU hardware baseline: identical 256 balanced test windows, 8 warmups,
median/p95 inference 3,962/3,965.25 µs; preprocessing 137/138 µs;
RAM upper bound 22,740 bytes; CM55 load image 43,748 bytes; class agreement
256/256 across PC C, PyTorch and MCU. Timing uses the independent 8 MHz IMO
counter; RAM sums static allocations, heap break and painted-stack high water.
UART median 53,018.15 µs is reported separately. No energy measurement exists.
U55 runtime/PMU validation succeeded: original-model median/p95 inference is
87/87 µs, with nonzero PMU cycles on 256/256 windows and 256/256 host INT8 class
agreement. CPU INT8 measured 728/733.25 µs with zero NPU cycles. The same
16 KiB arena capacity was used for both. U55 RAM upper bound is 41,148 bytes;
CM55 Flash load is 318,068 bytes, including runtime support. CPU INT8 RAM upper
bound is 43,844 bytes and Flash load is 319,916 bytes. Model-only binary size is
not firmware image size. CPU and U55 use the same TFLM call boundaries; CPU
INT8 links the U55-capable runtime but executes no NPU operation.

Runtime weights are placed in SOCMEM, whereas the selected Vela Shared_Sram
cost model assumes constants on an off-chip Flash port. The compiler's 0.12 ms
estimate therefore describes a different memory-placement cost assumption;
use the measured target timings for the device budget. Per-operator cache
maintenance remains enabled.

Decision before architecture expansion: retain Conv/ReLU/Dense and width-2
pooling; use an equivalent 2D export for deployment. Explore 20–30K and 50–80K
parameter models only after this feasibility gate; do not assume larger models
improve beat detection or that compiler estimates establish a device budget.
