# ECG runtime integration

Work completed on 2026-10-22. Run all commands from the `ecg/firmware` folder.
See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) for actual target measurements
and `artifacts/runtime_comparison.json` for the structured report. Missing
vendor-engine measurements remain null rather than estimated.

## Audit and data contract

1. UART is signed int16 Little-Endian at 115200 8N1. The existing pyserial/
   asyncio transport, cancellation handling and CSV collection are unchanged.
2. CM33 initializes Pan-Tompkins once, processes individual samples at the
   algorithm's required 200 Hz, and emits raw RMSSD in samples. The original
   C/H detector files are unchanged. The existing constant ADC scaling is
   preserved; the CNN receives the original ADC samples.
3. Positive detector delays identify `R = sample_index - delay`. The existing
   queue assembles `[R-128, R+128)` and transfers ownership through IPC. No CNN
   runtime is allowed to overwrite an in-flight shared window.
4. The deployed checkpoint matches `model_artifacts/user_ecg_net.py`: three
   Conv1D/BatchNorm/ReLU/MaxPool blocks, two dense layers, one sigmoid output.
   The separate `train_model.py` (not in this repository) contains a different
   depthwise/pointwise architecture. It is not imported, modified or used to
   retrain this checkpoint.
5. Labels in `generate_dataset.py` mean R present/absent, not disease classes.
   The benchmark uses 256 positive and 256 negative windows. A Pan-Tompkins-
   triggered stream alone would bias evaluation toward positive windows.
6. Existing population Z-score, double accumulation, epsilon 1e-8 and final
   float32 conversion are shared by all backends. The normalized dataset is
   converted to pseudo-ADC int16 with gain 1024 and no clipping, then passed
   through that same wrapper on the MCU. Evaluation and calibration indexes
   are disjoint and recorded. The trained checkpoint has no split provenance;
   this is not a claim of patient-held-out accuracy.

## Runtime modules and switches

`proj_cm55/nn_inference.c` owns unchanged preprocessing and thresholding.
`proj_cm55/runtime/nn_backend.h` is the project interface for initialization,
prediction and workspace reporting. Each prediction consumes 256 normalized
floats and returns the original sigmoid probability. Exactly one backend is
compiled by `proj_cm55/ecg_nn.mk`:

| Make variable | Implementation | Current availability |
|---|---|---|
| `NN_RUNTIME=baseline` | Infineon MTB ML + float32 TFLM | built and measured |
| `NN_RUNTIME=deepcraft` | Studio-generated standalone CPU C | built and measured |
| `NN_RUNTIME=deepgate` | adapter to a compiler-generated Cortex-M55 artifact | build stops until actual artifact/binding is installed |

The default in `proj_cm55/ecg_nn.mk` is Studio native C (`deepcraft`) so the
VS Code Program button selects the tested native backend. `NN_RUNTIME=baseline`
still selects the original backend explicitly; `run_variant.ps1` keeps its
own explicit Runtime parameter. `ECG_BENCHMARK=0` keeps the normal QRS/HRV
pipeline; `ECG_BENCHMARK=1` sends each complete window directly to the CNN for
balanced evaluation. Both IPC peers receive the same benchmark flag. The
shared-frame version was advanced to prevent an old/new peer mismatch.

The benchmark profile uses an IMO-clocked 8 MHz free-running SysTick, including
NPU waits if a future backend uses them. It does not mistake USB round-trip
time for inference latency. The 24-bit timer's 2.097-second wrap exceeds the
existing two-second IPC failure bound. Heap-break instrumentation includes
allocator overhead; stack watermarks include model initialization and calls.
The application is bare-metal; this profiling setup owns CM55 SysTick in
benchmark builds only. No printf/retarget-io was added to the firmware.

## Conversion environment

`run_pipeline.ps1` creates `ecg/firmware/.model-converter` automatically. The other
conversion scripts look for it in the same place. To create it by hand:

```powershell
python -m pip install uv==0.12.23
python -m uv venv --python 3.12.15 .model-converter
python -m uv pip install --python .model-converter\Scripts\python.exe -r optimization\requirements-converter.txt
```

## DEEPCRAFT Studio workflow

The installed Studio compiler is `imc 5.14.5788.0`. It accepts standard Keras
H5 layers. The original ONNX-to-Keras conversion produced `TFOpLambda` or
SavedModel bridge layers that this compiler rejects. The integration therefore
serializes the existing PyTorch FX graph, then maps each existing operator to
its equivalent standard Keras operator. Conv kernels change OIK to KIO storage;
the first Dense kernel is serialized for NLC rather than NCL Flatten order.
This is a framework-layout conversion. It preserves the original class, layer
dimensions, mathematical function and checkpoint. No model is trained.

H5 predictions and actual generated C predictions were checked against PyTorch
on the same 512 windows, including exact classification agreement. The maximum
observed C-vs-PyTorch score difference was approximately 2.38e-7.
The original dataset drew its negative windows without a seed, so a regenerated
dataset has the same positive windows but different negative ones. The published
measurements used the original one.
`deepcraft_pipeline.json` records the external preprocessing and window contract;
it is project-owned configuration, not a fabricated Studio `.improj` file.

```powershell
python optimization\generate_dataset.py   # MIT-BIH -> data/r-peak-windows (about 230 MB, not in Git)
python optimization\prepare_data.py
python optimization\export_deepcraft.py
python optimization\verify_studio_native.py
.\optimization\run_variant.ps1 -Runtime deepcraft -Port COM3 -Benchmark
```

`export_deepcraft.py` runs the actual compiler and generates
`proj_cm55/generated/deepcraft/ecg_model.c/.h`, its planned-memory header, and
a generation manifest. PREBUILD rejects stale source/class/checkpoint hashes.
The common C adapter calls the **verified generated** `ECGDC_init()` and
`ECGDC_compute()` signatures. These are not guessed current Model Converter APIs.

### Separate Ethos-U55 workflow

Studio standalone C here runs on CM55 CPU and does **not** use the NPU. The
new DEEPCRAFT Model Converter (`dcmc`) is not installed. Its documented path
for an existing model is TFLite/H5 + representative calibration -> int8x8 ->
Vela-targeted TFLM/U55 artifacts. A generated native-looking wrapper does not
necessarily imply a separate runtime; current Model Converter APIs wrap the
underlying TFLM or ExecuTorch engine. Interpreterless TFLM is not supported for
the CM55/U55 target in the documented current flow.

After installing the Model Converter:

```powershell
python optimization\export_deepcraft.py --mode npu --dcmc path\to\dcmc.exe
```

The exact documented command is emitted to `artifacts/deepcraft_npu_command.json`:

```powershell
dcmc -m model_artifacts\converted\ecg_cnn.tflite -o proj_cm55\generated\deepcraft_npu -t PsocEdgeM55U55 --target-api imagimob --prefix ECGDC_ -n ecg_model --c-data optimization\artifacts\calibration_nhwc.npz --c-max-samples 1024 --quantize-type int8x8 --npu-system-config Pse8xSOCMEM200MHzQUADXIP
```

The NPU artifact is intentionally kept separate from the verified Studio 5.14
CPU binding. Inspect its generated API, tensor types, allocator placement and
compiler report before binding it. No NPU speedup or NPU quality result is
claimed without this conversion and an actual target run.
Primary references: [Model Converter CLI](https://developer.imagimob.com/deepcraft-model-converter/model-converter-cli),
[deployment API](https://developer.imagimob.com/deepcraft-model-converter/additional-resources/deployment-api),
[Studio PSOC code generation](https://developer.imagimob.com/deepcraft-studio/code-generation/code-gen-infineon-boards).

## DeepGate workflow and observed blocker

An isolated `.deepgate-sdk` environment contains actual `deepgate==0.15.2`,
torch 2.12.1+cpu and torchao 0.18.0+cpu. It does not replace the working global
PyTorch installation. The real SDK calls are:

```python
quantized = dg.post_training_quantize(model, calibration_dataset,
                                     num_samples=1024, batch_size=64)
schema = dg.export(quantized, input_boundary="float32",
                   output_boundary="float32")
```

```powershell
.deepgate-sdk\Scripts\python.exe optimization\export_deepgate.py
```

For the unchanged model this fails with
`AssertionError: residual add input 0 is not a per-tensor dequant: bn1_running_var`.
The complete traceback and status are saved. The SDK's layout rules also make
silently substituting `dg.Flatten` unsafe for an already trained dense head.
No such substitution or unrequested QAT was performed.

The documented alternative compiler input is a fully quantized int8 TFLite.
This was generated successfully with the disjoint calibration subset:

```powershell
.model-converter\Scripts\python.exe optimization\quantize_tflite.py
```

`artifacts/deepgate/ecg_cnn_full_int8.tflite` has int8 input/output and no float
tensors. Its host LiteRT metrics are recorded separately. These are not
DeepGate-engine measurements. The Python SDK is a model exporter, not the
separate DeepGate C compiler. Obtain a compiler-generated Cortex-M55 C package
through the DeepGate platform before enabling this backend. Target support
and hard-float ABI must be confirmed by that package; an Infineon logo on the
platform site does not establish this specific board's build compatibility.

Put generated sources and a binding in `proj_cm55/generated/deepgate/`.
The binding implements `optimization/deepgate_project_binding.h`. These
`ecg_dg_*` names are our interface, not claimed vendor functions. Use the actual
downloaded API for initialization, scratch planning and inference, including
input/output quantization from the generated metadata if needed. The makefile
deliberately rejects a missing binding instead of running TFLM under another name.
Compiler-generated archives, if supplied instead of C, must also be linked by
their actual path and Cortex-M55 ABI settings.

Primary references: [SDK install/PTQ](https://docs.deepgate.ai/0.15.0/getting-started/quickstart/),
[native schema export/layout](https://docs.deepgate.ai/0.15.0/user-guide/export/),
[fully int8 TFLite compiler frontend](https://docs.deepgate.ai/0.15.0/developer-notes/tflite-flow/).

## Reproduce target comparison and restore streaming mode

```powershell
.\optimization\run_variant.ps1 -Runtime baseline -Port COM3 -Benchmark
.\optimization\run_variant.ps1 -Runtime deepcraft -Port COM3 -Benchmark
python optimization\compare_runtimes.py
# Production streaming mode, including a fresh full HRV/CNN transport test:
.\optimization\run_variant.ps1 -Runtime deepcraft -Port COM3
```

Both measured variants use GCC ARM 14.2.1, Release, CM55 400 MHz, 8 warmups,
the same evaluation file and the same measurement harness. A different
dataset/clock/build is rejected by the report generator. The peak RAM metric
is explicitly a conservative highwater bound for CM55 only, not an unmeasured
whole-chip live-RAM claim. Flash counts CM55 image load bytes, not reserved
QSPI address space or compressed source size.

Measured shifts are explained by direct-C execution versus the TFLM interpreter
and its general operator infrastructure, and by the existing TFLM arena's
512 KiB allocation versus 34.8 KiB actually reported used. Studio's planned
workspace is 40 KiB: the large allocated-RAM reduction cannot be attributed
solely to a better planner. Quantized NPU/kernel performance depends on a
different, not yet measured, artifact. DeepGate marketing measurements on
other boards are not substituted for local results.

## Files and preservation

`nn_inference.c`: common preprocessing; `runtime/backend_*.c`: isolated runtime
adapters; `runtime/nn_profile.*`: benchmark instrumentation;
`ecg_nn.mk`: mutually exclusive builds and missing-artifact guards;
`shared/ecg_ipc.h`: versioned metrics handoff; `optimization/*.py`: real exports,
parity checks, target measurement and report generation.

`PanTompkins.c/.h`, original model class/checkpoint and
`pc_to_mcu_pipeline.py` remain unchanged, verified by SHA-256.
The archive is an overlay for the existing HRV_detection project; the original
BSP, secure boot configuration and SDK dependencies remain in that project.
